"""Figures and a Markdown summary of all predictions."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import evaluate as E  # noqa: E402
from .data import Email  # noqa: E402

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # validated categorical order
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
FAMILY = {"classic": ("classic ML", SLOTS[0]), "llm": ("local LLM", SLOTS[1]),
          "llm-embedding": ("LLM embeddings + classic", SLOTS[2])}
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "figure.dpi": 150,
})
PCT = {"accuracy", "macro_f1", "phishing_recall", "phishing_precision", "valid_flagged_as_phishing", "unparsed",
       "human", "llm", "drop", "all_versions_right", "all_versions_wrong", "mixed", "well_known", "fabricated",
       "short", "medium", "long", "seed"}


def _md(t: pd.DataFrame) -> str:
    t = t.reset_index(drop=True)
    cols = [str(c) for c in t.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in t.itertuples(index=False):
        cells = []
        for c, v in zip(cols, row):
            if isinstance(v, float) and pd.isna(v):
                cells.append("")
            elif c in PCT and isinstance(v, (int, float)):
                cells.append(f"{v:+.1%}" if c == "drop" else f"{v:.1%}")
            elif isinstance(v, float):
                cells.append(f"{v:,.1f}" if v >= 10 else f"{v:.2f}")
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main_table(df: pd.DataFrame) -> pd.DataFrame:
    t = E.table(df, ["method", "family", "written_by"])
    w = t.pivot_table(index=["method", "family"], columns="written_by", values="accuracy").reset_index()
    allrows = E.table(df, ["method"]).set_index("method")
    w["drop"] = w["llm"] - w["human"]
    w["phishing_recall"] = w["method"].map(allrows["phishing_recall"])
    w["valid_flagged_as_phishing"] = w["method"].map(allrows["valid_flagged_as_phishing"])
    w["ms_per_email"] = w["method"].map(allrows["ms_per_email"])
    w["unparsed"] = w["method"].map(allrows["unparsed"])
    return w.sort_values("llm", ascending=False)


def fig_dumbbell(t: pd.DataFrame, path: Path) -> None:
    t = t.sort_values("llm")
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(t) + 1.6))
    y = range(len(t))
    ax.hlines(list(y), t["llm"], t["human"], color=GRID, lw=2.5, zorder=1)
    ax.scatter(t["human"], list(y), s=55, color=SLOTS[0], zorder=2, label="written by people", edgecolor="white", lw=1.5)
    ax.scatter(t["llm"], list(y), s=55, color=SLOTS[1], zorder=2, label="rewritten by an LLM", edgecolor="white", lw=1.5)
    ax.set_yticks(list(y), t["method"])
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("accuracy (phishing / spam / valid)")
    ax.set_title("Same emails, reworded by an LLM: who keeps up?")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.4, -0.02 - 3.0 / (len(t) + 4)), ncol=2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_cost(t: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for fam, (label, color) in FAMILY.items():
        s = t[t["family"] == fam]
        if len(s):
            ax.scatter(s["ms_per_email"].clip(lower=0.01), s["llm"], s=60, color=color, label=label,
                       edgecolor="white", lw=1.5, zorder=2)
    best = t.sort_values("llm", ascending=False).drop_duplicates("family")
    for r in best.itertuples():
        ax.annotate(r.method.split(" (trained")[0].split(" (human")[0], (max(r.ms_per_email, 0.01), r.llm),
                    xytext=(0, 8), textcoords="offset points", fontsize=8, color=INK, ha="center")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("time per email on this laptop (ms, log scale)")
    ax.set_ylabel("accuracy on LLM-rewritten emails")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Accuracy against cost")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
    ax.margins(x=0.15, y=0.12)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def write(rows: list[dict], emails: list[Email], sp, out: Path, top_terms: dict | None = None,
          top_terms_masked: dict | None = None) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    df = E.frame(rows, emails)
    sample = df[df["template"].isin(sp.llm_templates)]
    n_llm = (sample["family"] != "classic").any()
    t = main_table(sample)
    fig_dumbbell(t, figs / "rewritten.png")
    if n_llm:
        fig_cost(t, figs / "cost.png")

    lines = ["# Results", "",
             f"Split by template (an email and its six rewrites are always on the same side): "
             f"{len(sp.train_templates):,} training templates, {len(sp.test_templates):,} test templates. "
             f"Every method below is scored on the same {len(sp.llm_templates)} test templates "
             f"({sample['id'].nunique():,} emails: each original plus its six LLM rewrites).", "",
             "## Accuracy on emails written by people vs. rewritten by an LLM", "",
             "![](figures/rewritten.png)", "",
             _md(t[["method", "human", "llm", "drop", "phishing_recall", "valid_flagged_as_phishing",
                    "ms_per_email", "unparsed"]]), "",
             "*human / llm*: accuracy on the original emails and on their LLM rewrites. "
             "*valid_flagged_as_phishing*: share of legitimate emails wrongly called phishing.", ""]
    if n_llm:
        lines += ["## Accuracy against cost", "", "![](figures/cost.png)", ""]
    rw = sample[sample["written_by"] == "llm"]
    if len(rw):
        ent = E.table(rw, ["method", "entity"]).pivot_table(index="method", columns="entity", values="accuracy")
        ln = E.table(rw, ["method", "length"]).pivot_table(index="method", columns="length", values="accuracy")
        both = ent.join(ln).reset_index()
        cols = ["method"] + [c for c in ("well_known", "fabricated", "short", "medium", "long") if c in both]
        lines += ["## Rewrites: real vs. made-up brands, and length", "",
                  "Accuracy on LLM rewrites that name real companies vs. invented ones, and by length.", "",
                  _md(both[cols]), ""]
    cons = E.consistency(sample).sort_values("all_versions_right", ascending=False)
    lines += ["## Consistency across the seven versions of each email", "",
              "If a detector understands an email, rewording it shouldn't change the verdict.", "",
              _md(cons), ""]
    full = df[df["family"] == "classic"]
    if len(full):
        ft = main_table(full)
        lines += [f"## Classic models on the full test set ({full['id'].nunique():,} emails)", "",
                  _md(ft[["method", "human", "llm", "drop", "phishing_recall", "valid_flagged_as_phishing"]]), ""]
    best = {fam: t[t["family"] == fam].iloc[0]["method"] for fam in t["family"].unique()}
    lines += ["## Confusion matrices (rows: true label, columns: prediction)", ""]
    for fam, m in best.items():
        cm = E.confusion(sample[sample["method"] == m])
        lines += [f"**{m}**", "", _md(cm.reset_index().rename(columns={"label": "true"})), ""]
    if top_terms:
        lines += ["## What the word model leans on", "",
                  "Strongest words and word pairs per class in the logistic regression (human-written training data):", ""]
        lines += [f"- **{c}**: {', '.join(v)}" for c, v in top_terms.items()] + [""]
    if top_terms_masked:
        lines += ["With years and http(s) masked:", ""]
        lines += [f"- **{c}**: {', '.join(v)}" for c, v in top_terms_masked.items()] + [""]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    t.to_csv(out / "main_table.csv", index=False)
    return out
