"""The PhishFuzzer dataset (Toth, Gruschka & Bisztray, CYBERSEC 2026), CC BY-NC 4.0.

3,300 real "seed" emails (phishing / spam / valid, written by people) and, for each one, six
versions rewritten by an LLM (Gemini) with different lengths and with real or made-up brand names.
That pairing is what makes the dataset useful here: a detector can be trained on what people wrote
and tested on the same kinds of emails reworded by an LLM, the way modern phishing increasingly is.

The data is downloaded from the authors' GitHub repository (pinned to one commit, so results are
reproducible) and not redistributed with this project.
"""
from __future__ import annotations

import json
import random
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

COMMIT = "2dd52fdc47589b15d8e2a35a1aa6e9e8bd68aae5"
BASE = f"https://raw.githubusercontent.com/DataPhish/PhishFuzzer/{COMMIT}"
FILES = {"seeds": "PhishFuzzer_emails_original_seed_v1.json",
         "variants": "PhishFuzzer_emails_entity_rephrased_v1.json"}
LABELS = ["phishing", "spam", "valid"]
MAX_CHARS = 1000          # every method sees the same text, cut to the same length (CPU-friendly for LLMs)


@dataclass
class Email:
    id: int
    template: int          # the seed email this one is (or was rewritten from)
    label: str             # phishing / spam / valid
    written_by: str        # human / llm
    entity: str            # seed / well_known / fabricated
    length: str            # seed / short / medium / long
    sender: str
    subject: str
    body: str
    urls: list[str]
    files: list[str]

    def text(self, max_chars: int | None = None, mask: bool = False) -> str:
        max_chars = max_chars or MAX_CHARS
        head = (f"From: {self.sender}\nSubject: {self.subject}\n"
                f"Links: {' '.join(self.urls) or '(none)'}\nAttachments: {', '.join(self.files) or '(none)'}\n\n")
        t = head + self.body[: max(0, max_chars - len(head))]
        return mask_artifacts(t) if mask else t


YEAR = re.compile(r"\b(19[89]\d|20[0-3]\d)\b")
SCHEME = re.compile(r"\bhttps?://", re.I)


def mask_artifacts(text: str) -> str:
    """Hide clues about *when and where an email was collected* rather than what it says: years,
    and http vs https (old corpora predate https everywhere). A model that leans on these is
    learning the dataset, not phishing."""
    return SCHEME.sub("url://", YEAR.sub("<year>", text))


def download(folder: str | Path = "data", log=print) -> Path:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES.values():
        f = out / name
        if f.exists() and f.stat().st_size > 1000:
            continue
        log(f"downloading {name} ...")
        req = urllib.request.Request(f"{BASE}/{name}", headers={"User-Agent": "phishbench"})
        with urllib.request.urlopen(req, timeout=300) as r, open(f.with_suffix(".part"), "wb") as w:
            while chunk := r.read(1 << 20):
                w.write(chunk)
        f.with_suffix(".part").replace(f)
    return out


def _as_list(v) -> list[str]:
    if not v:
        return []
    if isinstance(v, list):
        return [str(x) for x in v if x]
    return [str(v)]


def _email(x: dict, variant: bool) -> Email:
    return Email(
        id=int(x["No."]), template=int(x.get("Original_ID") or x["No."]),
        label=str(x["Type"]).strip().lower(),
        written_by="llm" if variant else "human",
        entity=(x.get("Entity_Type") or "seed") if variant else "seed",
        length=(x.get("Length_Type") or "seed") if variant else "seed",
        sender=str(x.get("Sender") or ""), subject=str(x.get("Subject") or ""), body=str(x.get("Body") or ""),
        urls=_as_list(x.get("URL")), files=_as_list(x.get("File")),
    )


def load(folder: str | Path = "data") -> list[Email]:
    folder = Path(folder)
    seeds = json.loads((folder / FILES["seeds"]).read_text(encoding="utf-8"))
    variants = json.loads((folder / FILES["variants"]).read_text(encoding="utf-8"))
    emails = [_email(x, False) for x in seeds] + [_email(x, True) for x in variants]
    return [e for e in emails if e.label in LABELS]


@dataclass
class Split:
    train_templates: set[int]
    test_templates: set[int]
    llm_templates: set[int]          # the smaller sample of test templates the LLMs are run on


def split(emails: list[Email], test_share: float = 0.3, llm_templates: int = 60, seed: int = 0) -> Split:
    """Split by *template*: an email and all its rewrites are always on the same side, so no test
    email has a near-copy in the training data. The LLM sample is stratified by label."""
    by_label: dict[str, list[int]] = {}
    for e in emails:
        if e.written_by == "human":
            by_label.setdefault(e.label, []).append(e.template)
    rng = random.Random(seed)
    train, test, llm = set(), set(), set()
    for label in LABELS:
        ts = sorted(set(by_label.get(label, [])))
        rng.shuffle(ts)
        n_test = round(len(ts) * test_share)
        test |= set(ts[:n_test])
        train |= set(ts[n_test:])
        llm |= set(ts[: round(llm_templates / len(LABELS))])
    return Split(train, test, llm)


def subset(emails: list[Email], templates: set[int], written_by: str | None = None) -> list[Email]:
    return [e for e in emails if e.template in templates and (written_by is None or e.written_by == written_by)]
