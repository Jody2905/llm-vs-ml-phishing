"""Classic machine learning: bag-of-words and character n-gram models. Fast, cheap, explainable,
and the baseline every LLM claim should be measured against."""
from __future__ import annotations

import time

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from .data import LABELS, Email


def models() -> dict:
    return {
        "naive-bayes": make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2)),
                                     ComplementNB(alpha=0.3)),
        "logreg-words": make_pipeline(TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2),
                                                      max_features=200_000),
                                      LogisticRegression(max_iter=3000, C=10)),
        "svm-chars": make_pipeline(TfidfVectorizer(sublinear_tf=True, analyzer="char_wb", ngram_range=(3, 5),
                                                   min_df=2, max_features=300_000),
                                   CalibratedClassifierCV(LinearSVC(C=1.0), cv=3)),
    }


def run(train: list[Email], test: list[Email], mask: bool = False, log=print) -> list[dict]:
    """Train each model on `train`, predict `test`. Returns one row per (model, email)."""
    rows = []
    X, y = [e.text(mask=mask) for e in train], [e.label for e in train]
    Xt = [e.text(mask=mask) for e in test]
    for name, model in models().items():
        t0 = time.perf_counter()
        model.fit(X, y)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        proba = model.predict_proba(Xt)
        per_email_ms = (time.perf_counter() - t0) / max(1, len(Xt)) * 1000
        classes = list(model.classes_)
        for e, p in zip(test, proba):
            scores = {c: float(p[classes.index(c)]) for c in LABELS if c in classes}
            rows.append({"id": e.id, "method": name, "family": "classic", "pred": max(scores, key=scores.get),
                         "p_phishing": scores.get("phishing", 0.0), "ms": per_email_ms})
        log(f"  {name:14s} trained in {fit_s:5.1f}s, {per_email_ms:.3f} ms per email")
    return rows


def top_terms(train: list[Email], n: int = 15, mask: bool = False) -> dict[str, list[str]]:
    """The words the logistic regression leans on most for each class (for the write-up)."""
    m = models()["logreg-words"]
    m.fit([e.text(mask=mask) for e in train], [e.label for e in train])
    vec, lr = m.steps[0][1], m.steps[1][1]
    vocab = np.array(vec.get_feature_names_out())
    return {c: vocab[np.argsort(lr.coef_[i])[::-1][:n]].tolist() for i, c in enumerate(lr.classes_)}
