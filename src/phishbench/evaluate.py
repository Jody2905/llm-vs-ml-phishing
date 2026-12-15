"""Scoring every method the same way, on the same emails."""
from __future__ import annotations

import pandas as pd

from .data import Email


def frame(rows: list[dict], emails: list[Email]) -> pd.DataFrame:
    meta = pd.DataFrame([{"id": e.id, "template": e.template, "label": e.label, "written_by": e.written_by,
                          "entity": e.entity, "length": e.length} for e in emails]).set_index("id")
    df = pd.DataFrame(rows)
    return df.join(meta, on="id")


def scores(g: pd.DataFrame) -> dict:
    y, p = g["label"], g["pred"]
    phish, pred_phish = y == "phishing", p == "phishing"
    valid = y == "valid"

    def f1(cls):
        tp = ((y == cls) & (p == cls)).sum()
        prec = tp / max(1, (p == cls).sum())
        rec = tp / max(1, (y == cls).sum())
        return 2 * prec * rec / (prec + rec) if prec + rec else 0.0

    return {
        "emails": len(g),
        "accuracy": (y == p).mean(),
        "macro_f1": sum(f1(c) for c in ("phishing", "spam", "valid")) / 3,
        "phishing_recall": (pred_phish & phish).sum() / max(1, phish.sum()),
        "phishing_precision": (pred_phish & phish).sum() / max(1, pred_phish.sum()),
        "valid_flagged_as_phishing": (pred_phish & valid).sum() / max(1, valid.sum()),
        "unparsed": (p == "unparsed").mean(),
        "ms_per_email": g["ms"].median(),
    }


def table(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    return pd.DataFrame([{**dict(zip(by, k if isinstance(k, tuple) else (k,))), **scores(g)}
                         for k, g in df.groupby(by, sort=False)])


def consistency(df: pd.DataFrame) -> pd.DataFrame:
    """Per method: of the templates (an original email and its six rewrites), how many were judged
    right every time, and how many were wrong every time."""
    rows = []
    for method, g in df.groupby("method", sort=False):
        per = g.assign(ok=g["label"] == g["pred"]).groupby("template")["ok"].agg(["sum", "count"])
        per = per[per["count"] >= 2]
        rows.append({"method": method, "templates": len(per),
                     "all_versions_right": (per["sum"] == per["count"]).mean(),
                     "all_versions_wrong": (per["sum"] == 0).mean(),
                     "mixed": ((per["sum"] > 0) & (per["sum"] < per["count"])).mean()})
    return pd.DataFrame(rows)


def confusion(g: pd.DataFrame) -> pd.DataFrame:
    return pd.crosstab(g["label"], g["pred"]).reindex(index=["phishing", "spam", "valid"], fill_value=0)
