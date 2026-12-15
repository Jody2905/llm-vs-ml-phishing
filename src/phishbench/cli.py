"""phishbench: local LLMs vs. classic machine learning for phishing detection.

  phishbench download            get the PhishFuzzer dataset (~56 MB)
  phishbench check               is Ollama running, which models are installed
  phishbench classic             train and test the classic models (about a minute)
  phishbench llm                 run the local LLMs (long: resumable, Ctrl+C is safe)
  phishbench embed               LLM embeddings + logistic regression
  phishbench report              figures and results/summary.md
  phishbench all                 everything above, in order
  phishbench speed               time one model on a few emails, and estimate the full run
"""
from __future__ import annotations

import argparse
import platform
from pathlib import Path

from . import experiment, ollama, report
from .data import download, load, split, subset  # noqa: F401

DEFAULT_MODELS = ["qwen2.5:1.5b", "llama3.2:3b", "qwen2.5:7b"]
EMBED_MODEL = "nomic-embed-text"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="phishbench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["download", "check", "classic", "llm", "embed", "report", "all", "speed"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    ap.add_argument("--modes", nargs="*", default=["zero-shot", "few-shot"], choices=["zero-shot", "few-shot"])
    ap.add_argument("--embed-model", default=EMBED_MODEL)
    ap.add_argument("--templates", type=int, default=60,
                    help="test templates the LLMs are run on (each = 7 emails); 60 -> 420 emails per model and mode")
    ap.add_argument("--chars", type=int, default=1000, help="characters of each email every method sees")
    a = ap.parse_args(argv)
    from . import data as data_mod
    data_mod.MAX_CHARS = a.chars
    data, out = Path(a.data), Path(a.out)
    preds = out / "predictions"

    if a.command in ("download", "all"):
        download(data)
    if a.command == "check":
        print(f"python {platform.python_version()} on {platform.system()} {platform.release()}")
        try:
            have = ollama.installed()
            print(f"Ollama is running at {ollama.HOST}; installed models: {', '.join(have) or 'none'}")
            for m in a.models + [a.embed_model]:
                print(f"  {m:20s} {'ok' if ollama.has(m, have) else 'missing  ->  ollama pull ' + m}")
        except ollama.OllamaError as e:
            print(e)
        return
    if a.command == "speed":
        speed(data, a.models, a.modes, a.templates)
        return
    if a.command in ("classic", "all"):
        experiment.run_classic(data, preds, a.templates)
    if a.command in ("llm", "all"):
        experiment.run_llm(data, preds, a.models, a.modes, a.templates)
    if a.command in ("embed", "all"):
        experiment.run_embed(data, preds, a.embed_model, a.templates)
    if a.command in ("report", "all"):
        from .classic import top_terms
        emails = load(data)
        sp = split(emails, llm_templates=a.templates)
        rows = experiment.load_predictions(preds)
        if not rows:
            raise SystemExit("no predictions yet: run `phishbench classic` (and `phishbench llm`) first")
        human = subset(emails, sp.train_templates, "human")
        report.write(rows, emails, sp, out, top_terms(human), top_terms(human, mask=True))
        print((out / "summary.md").read_text(encoding="utf-8"))


def speed(data: Path, models: list[str], modes: list[str], templates: int, n: int = 5) -> None:
    """Classify a handful of emails with each model and extrapolate to the full LLM run."""
    import time

    from . import llm
    emails = load(data)
    sp = split(emails, llm_templates=templates)
    test = subset(emails, sp.llm_templates)
    train = subset(emails, sp.train_templates, "human")
    have = ollama.installed()
    total = 0.0
    for m in models:
        if not ollama.has(m, have):
            print(f"{m:16s} not installed  ->  ollama pull {m}")
            continue
        ollama.chat(m, llm.messages(test[0]), llm.SCHEMA)          # load the model first
        for mode in modes:
            shots = llm.examples(train) if mode == "few-shot" else None
            ollama.chat(m, llm.messages(test[1], shots), llm.SCHEMA)  # warm the prompt cache
            t0 = time.perf_counter()
            for e in test[2:2 + n]:
                ollama.chat(m, llm.messages(e, shots), llm.SCHEMA)
            per = (time.perf_counter() - t0) / n
            est = per * len(test) / 3600
            total += est
            print(f"{m:16s} {mode:10s} {per:6.1f} s per email  ->  about {est:4.1f} h for {len(test)} emails")
    print(f"all of the above: about {total:.1f} h")


if __name__ == "__main__":
    main()
