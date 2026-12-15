"""Run the methods and save their predictions (results/predictions/*.csv), one file per method
group, so each part can be rerun on its own."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import classic, llm, ollama
from .data import Email, load, split, subset


def prepare(data_dir: Path, llm_templates: int):
    emails = load(data_dir)
    sp = split(emails, llm_templates=llm_templates)
    return emails, sp


def save(rows: list[dict], out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)


def run_classic(data_dir: Path, out: Path, llm_templates: int, log=print) -> None:
    emails, sp = prepare(data_dir, llm_templates)
    test = subset(emails, sp.test_templates)
    human, both = subset(emails, sp.train_templates, "human"), subset(emails, sp.train_templates)
    for key, regime, train, mask in [("human", "trained on human-written", human, False),
                                     ("masked", "human-written, years and http(s) masked", human, True),
                                     ("augmented", "trained on human + LLM rewrites", both, False)]:
        log(f"classic models, {regime} ({len(train)} training emails, {len(test)} test emails)")
        rows = classic.run(train, test, mask=mask, log=log)
        for r in rows:
            r["method"] = f"{r['method']} ({regime})"
        save(rows, out, f"classic_{key}")


def run_llm(data_dir: Path, out: Path, models: list[str], modes: list[str], llm_templates: int, log=print) -> None:
    emails, sp = prepare(data_dir, llm_templates)
    have = ollama.installed()
    test = subset(emails, sp.llm_templates)
    train = subset(emails, sp.train_templates, "human")
    log(f"LLM test set: {len(test)} emails ({len(sp.llm_templates)} templates x 7 versions)")
    for other in ollama.loaded():              # start with nothing else in memory
        ollama.unload(other)
    for m in models:
        if not ollama.has(m, have):
            log(f"  skip {m}: not installed (run: ollama pull {m})")
            continue
        for mode in modes:
            rows = llm.classify(m, mode, test, train, out.parent / "cache", log=log)
            save(rows, out, f"llm_{m.replace(':', '_').replace('/', '_')}_{mode}")
        ollama.unload(m)                       # free its memory before the next model loads


def run_embed(data_dir: Path, out: Path, model: str, llm_templates: int, log=print) -> None:
    emails, sp = prepare(data_dir, llm_templates)
    if not ollama.has(model, ollama.installed()):
        log(f"skip embeddings: {model} not installed (run: ollama pull {model})")
        return
    for other in ollama.loaded():
        ollama.unload(other)
    test = subset(emails, sp.llm_templates)
    # trained on human-written emails only: the fair comparison with zero/few-shot LLMs, and
    # embedding all 16k training rewrites would take hours on a laptop
    for train in [subset(emails, sp.train_templates, "human")]:
        log(f"embeddings with {model}: {len(train)} training + {len(test)} test emails")
        rows = llm.embedding_classifier(model, train, test, out.parent / "cache", log=log)
        for r in rows:
            r["method"] += " (trained on human-written)"
        save(rows, out, f"embed_{model.replace(':', '_').replace('/', '_')}")


def load_predictions(out: Path) -> list[dict]:
    rows = []
    for f in sorted(out.glob("*.csv")):
        rows += pd.read_csv(f).to_dict("records")
    return rows
