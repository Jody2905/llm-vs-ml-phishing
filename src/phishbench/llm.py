"""Local LLMs as phishing detectors: zero-shot (instructions only), few-shot (instructions plus
three labelled examples), and LLM embeddings fed to a classic classifier."""
from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from . import ollama
from .data import LABELS, Email

SYSTEM = """You are an email security analyst. Classify the email into exactly one category:

phishing: tries to deceive the reader into giving away credentials, money, personal or financial data, \
or into opening a malicious link or attachment, usually by impersonating a trusted person, company or service.
spam: unsolicited bulk email such as advertising, marketing or scams aimed at many people, without \
impersonating anyone to steal credentials or data.
valid: a legitimate email the recipient would expect, such as personal, work, transactional or \
newsletter mail they signed up for.

Look at the sender address, the links and attachments, and what the email asks the reader to do.
Reply with JSON only: the label and your confidence from 0 to 100."""

SCHEMA = {"type": "object",
          "properties": {"label": {"type": "string", "enum": LABELS},
                         "confidence": {"type": "integer", "minimum": 0, "maximum": 100}},
          "required": ["label", "confidence"]}


def examples(train: list[Email], seed: int = 0) -> list[Email]:
    """One short human-written training email per class, for the few-shot prompt."""
    rng = random.Random(seed)
    out = []
    for label in LABELS:
        pool = [e for e in train if e.label == label and e.written_by == "human" and 200 < len(e.body) < 700]
        out.append(rng.choice(pool or [e for e in train if e.label == label]))
    return out


def messages(email: Email, shots: list[Email] | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM}]
    for ex in shots or []:
        msgs += [{"role": "user", "content": ex.text()},
                 {"role": "assistant", "content": json.dumps({"label": ex.label, "confidence": 95})}]
    msgs.append({"role": "user", "content": email.text()})
    return msgs


def parse(content: str) -> tuple[str | None, float | None]:
    try:
        d = json.loads(content)
        label = str(d.get("label", "")).strip().lower()
        conf = float(d.get("confidence")) if d.get("confidence") is not None else None
        if label in LABELS:
            return label, conf
    except (json.JSONDecodeError, TypeError, ValueError, AttributeError):
        pass
    m = re.search(r"\b(phishing|spam|valid)\b", content.lower())     # fallback for malformed replies
    return (m.group(1), None) if m else (None, None)


def p_phishing(label: str | None, conf: float | None) -> float:
    """A rough phishing score from the stated label and confidence (LLMs give no probabilities)."""
    c = (conf if conf is not None else 80) / 100
    return c if label == "phishing" else (1 - c) / 2


def classify(model: str, mode: str, test: list[Email], train: list[Email], cache_dir: Path,
             log=print, every: int = 25) -> list[dict]:
    """Classify each test email, caching every answer so an interrupted run picks up where it stopped."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{model.replace(':', '_').replace('/', '_')}__{mode}.jsonl"
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            done[d["id"]] = d
    shots = examples(train) if mode == "few-shot" else None
    todo = [e for e in test if e.id not in done]
    if todo:
        log(f"  {model} {mode}: {len(done)} cached, {len(todo)} to go")
    t_start = time.perf_counter()
    with open(cache, "a", encoding="utf-8") as f:
        for i, e in enumerate(todo, 1):
            r = None
            for attempt, limit in enumerate((900, 1800)):          # one slow answer is retried once
                try:
                    r = ollama.chat(model, messages(e, shots), SCHEMA, timeout=limit)
                    break
                except ollama.OllamaTimeout:
                    log(f"    email {e.id}: no answer after {limit // 60} min"
                        f"{', retrying' if attempt == 0 else ', skipped (counted as unanswered)'}")
                except ollama.OllamaError as err:
                    if "context" in str(err).lower() or "HTTP 500" in str(err):
                        break
                    raise
            if r is None:
                r = {"message": {"content": ""}, "_wall_ms": 0}
            label, conf = parse(r.get("message", {}).get("content", ""))
            d = {"id": e.id, "pred": label, "confidence": conf, "ms": round(r.get("_wall_ms", 0), 1),
                 "prompt_tokens": r.get("prompt_eval_count"), "output_tokens": r.get("eval_count")}
            f.write(json.dumps(d) + "\n")
            f.flush()
            done[e.id] = d
            if i % every == 0 or i == len(todo):
                rate = i / (time.perf_counter() - t_start)
                log(f"    {i}/{len(todo)}  {rate:.2f} emails/s  about {(len(todo) - i) / rate / 60:.0f} min left")
    rows = []
    method = f"{model} ({mode})"
    for e in test:
        d = done[e.id]
        rows.append({"id": e.id, "method": method, "family": "llm", "pred": d["pred"] or "unparsed",
                     "p_phishing": p_phishing(d["pred"], d["confidence"]), "ms": d["ms"]})
    return rows


def embeddings(model: str, emails: list[Email], cache_dir: Path, batch: int = 16,
               log=print) -> tuple[np.ndarray, list[float]]:
    """Embedding vectors (cached), and the time each took to compute in ms."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"emb_{model.replace(':', '_').replace('/', '_')}.jsonl"
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            done[d["id"]] = {"v": d["v"], "ms": d.get("ms", 0.0)}
    todo = [e for e in emails if e.id not in done]
    t0 = time.perf_counter()
    with open(cache, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), batch):
            part = todo[i:i + batch]
            tb = time.perf_counter()
            vecs = ollama.embed(model, [e.text() for e in part])
            ms = (time.perf_counter() - tb) * 1000 / len(part)
            for e, v in zip(part, vecs):
                done[e.id] = {"v": [round(x, 5) for x in v], "ms": round(ms, 2)}
                f.write(json.dumps({"id": e.id, **done[e.id]}) + "\n")
            if (i // batch) % 20 == 0:
                n = i + len(part)
                rate = n / (time.perf_counter() - t0)
                log(f"    embedded {n}/{len(todo)}  {rate:.1f} emails/s")
    return (np.array([done[e.id]["v"] for e in emails], dtype=np.float32), [done[e.id]["ms"] for e in emails])


def embedding_classifier(model: str, train: list[Email], test: list[Email], cache_dir: Path, log=print) -> list[dict]:
    Xtr, _ = embeddings(model, train, cache_dir, log=log)
    Xte, ms_te = embeddings(model, test, cache_dir, log=log)
    norm = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)  # noqa: E731
    clf = LogisticRegression(max_iter=5000, C=10).fit(norm(Xtr), [e.label for e in train])
    proba = clf.predict_proba(norm(Xte))
    classes = list(clf.classes_)
    return [{"id": e.id, "method": f"{model} embeddings + logreg", "family": "llm-embedding",
             "pred": classes[int(np.argmax(p))], "p_phishing": float(p[classes.index("phishing")]), "ms": ms}
            for e, p, ms in zip(test, proba, ms_te)]
