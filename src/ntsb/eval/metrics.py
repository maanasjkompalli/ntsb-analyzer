"""Eval metrics over the eval rows (pandas, small data): every rate weighted, support counted (D-49).

For learning, the numbers and how to read them:
- accuracy: share of in-scope rows where prediction == label. An abstention (`unknown`, null)
  inside the scope counts as wrong.
- coverage: share of in-scope rows the model answered at all. accuracy_when_answered is accuracy
  over those rows only; the two together separate "wrong" from "didn't say".
- precision (per class): of the rows the model called X, the share that were X.
  recall (per class): of the rows that were X, the share the model called X.
  F1: their harmonic mean, high only when both are.
- micro vs macro: micro pools every decision (common classes dominate); macro averages the
  per-class scores (each class counts equally, so rare classes matter).
- weights: the sample over-represents rare phase x weather cells (D-46). Every rate here is
  weighted by `sample_weight`, an estimate for all eligible accidents; `support` is the raw
  number of rows behind it, so a rate resting on 6 rows is visibly thin.
- multi-label (categories): each aircraft has a *set* of categories. Per category, every
  in-scope aircraft is one yes/no decision: true positive if both sets contain it, false positive
  if only the prediction does, false negative if only the label does.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any

import pandas as pd

from ntsb.silver.findings import ROLLUPS

SLICES: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "all": lambda d: pd.Series(True, index=d.index),
    "no_leak_flag": lambda d: ~d["leak_flag"].astype(bool),  # D-40: how much leaks help
    "accp": lambda d: d["narr_source"] == "accp",            # D-38: by factual-text source
    "accf": lambda d: d["narr_source"] == "accf",
}
SINGLE_LABEL = ["phase", "weather", "engines"]
ABSTAIN = {"phase": "unknown", "weather": "unknown"}  # engines abstain with null
MULTI_LABEL = {  # field: (label column, prediction column, scope column)
    "categories": ("label_categories", "pred_categories", "categories_scope"),
    "causes": ("label_causes", "pred_causes", "role_scope"),
    "factors": ("label_factors", "pred_factors", "role_scope"),
}


def ratio(num: float, den: float) -> float | None:
    return None if den == 0 else num / den


def f1(precision: float | None, recall: float | None) -> float | None:
    """Harmonic mean of precision and recall: dragged down by the lower of the two (precision 1.0,
    recall 0.1 gives 0.18, where a plain average would say 0.55)."""
    if precision is None or recall is None:  # e.g. the class was never predicted: 0/0, undefined
        return None
    if precision + recall == 0:  # predicted, never right: F1 is 0 (the formula would divide by 0)
        return 0.0
    return 2 * precision * recall / (precision + recall)


def class_name(value: Any) -> str:
    """Engine counts arrive as floats when the column has nulls (pandas); name class 1 "1"."""
    return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)


def record(field: str, metric: str, value: float | None, support: int, cls: str | None = None) -> dict:
    return {"field": field, "class": cls, "metric": metric, "value": value, "support": int(support)}


def single_label(rows: pd.DataFrame, field: str) -> list[dict]:
    """Accuracy, coverage and per-class precision/recall/F1 for one single-label field."""
    d = rows[rows[f"{field}_scope"].astype(bool)]
    label, pred, w = d[f"label_{field}"], d[f"pred_{field}"], d["sample_weight"]
    answered = pred.notna() & (pred != ABSTAIN.get(field))
    correct = answered & (pred == label)
    out = [
        record(field, "accuracy", ratio(w[correct].sum(), w.sum()), len(d)),
        record(field, "accuracy_unweighted", ratio(correct.sum(), len(d)), len(d)),
        record(field, "coverage", ratio(w[answered].sum(), w.sum()), len(d)),
        record(field, "accuracy_when_answered", ratio(w[correct].sum(), w[answered].sum()), int(answered.sum())),
    ]
    f1s = []
    for cls in sorted(label.dropna().unique(), key=str):
        is_label, is_pred = label == cls, pred == cls
        p = ratio(w[is_label & is_pred].sum(), w[is_pred].sum())
        r = ratio(w[is_label & is_pred].sum(), w[is_label].sum())
        f1s.append(f1(p, r) or 0.0)
        out += [record(field, "precision", p, int(is_pred.sum()), class_name(cls)),
                record(field, "recall", r, int(is_label.sum()), class_name(cls)),
                record(field, "f1", f1(p, r), int(is_label.sum()), class_name(cls))]
    out.append(record(field, "macro_f1", ratio(sum(f1s), len(f1s)), len(d)))
    return out


def multi_label(rows: pd.DataFrame, field: str) -> list[dict]:
    """Per-category precision/recall/F1 plus micro and macro averages for a set-valued field."""
    label_col, pred_col, scope_col = MULTI_LABEL[field]
    d = rows[rows[scope_col].astype(bool)]
    w = d["sample_weight"]
    out, f1s = [], []
    tp_all = pred_all = label_all = 0.0
    for cat in ROLLUPS:
        in_label = d[label_col].apply(lambda s, c=cat: c in set(s))
        in_pred = d[pred_col].apply(lambda s, c=cat: c in set(s))
        tp, n_pred, n_label = w[in_label & in_pred].sum(), w[in_pred].sum(), w[in_label].sum()
        tp_all, pred_all, label_all = tp_all + tp, pred_all + n_pred, label_all + n_label
        p, r = ratio(tp, n_pred), ratio(tp, n_label)
        if in_label.any():
            f1s.append(f1(p, r) or 0.0)
        out += [record(field, "precision", p, int(in_pred.sum()), cat),
                record(field, "recall", r, int(in_label.sum()), cat),
                record(field, "f1", f1(p, r), int(in_label.sum()), cat)]
    micro_p, micro_r = ratio(tp_all, pred_all), ratio(tp_all, label_all)
    out += [record(field, "micro_precision", micro_p, len(d)),
            record(field, "micro_recall", micro_r, len(d)),
            record(field, "micro_f1", f1(micro_p, micro_r), len(d)),
            record(field, "macro_f1", ratio(sum(f1s), len(f1s)), len(d))]
    return out


def evidence(rows: pd.DataFrame) -> list[dict]:
    """How often quotes are verbatim, and category precision for verbatim vs other quotes."""
    facts = [(row["sample_weight"], f["category"], bool(f["verbatim"]), bool(row["categories_scope"]),
              f["category"] in set(row["label_categories"]))
             for _, row in rows.iterrows() for f in row["contributing_factors"]]
    # Explicit types: with no factors at all, an untyped empty column used as a filter is read by
    # pandas as a list of column names, not a row mask.
    df = pd.DataFrame(facts, columns=["w", "category", "verbatim", "scope", "correct"]).astype(
        {"w": float, "verbatim": bool, "scope": bool, "correct": bool})
    out = [record("evidence", "verbatim_share", ratio(df.loc[df.verbatim, "w"].sum(), df.w.sum()), len(df))]
    scoped = df[df.scope]
    for name, part in [("verbatim", scoped[scoped.verbatim]), ("not_verbatim", scoped[~scoped.verbatim])]:
        out.append(record("evidence", f"precision_{name}", ratio(part.loc[part.correct, "w"].sum(), part.w.sum()),
                          len(part)))
    return out


def all_metrics(rows: pd.DataFrame) -> pd.DataFrame:
    """Every metric for every slice, in one long table."""
    out = []
    for name, select in SLICES.items():
        part = rows[select(rows)]
        recs = [r for f in SINGLE_LABEL for r in single_label(part, f)]
        recs += [r for f in MULTI_LABEL for r in multi_label(part, f)]
        if len(part):
            recs += evidence(part)
        out += [{"slice": name, **r} for r in recs]
    return pd.DataFrame(out, columns=["slice", "field", "class", "metric", "value", "support"])


def confusion(rows: pd.DataFrame) -> pd.DataFrame:
    """Phase confusion matrix as a long table: NTSB phase x model phase, rows and weighted rows."""
    d = rows[rows["phase_scope"].astype(bool)]
    return (d.groupby(["label_phase", "pred_phase"], dropna=False)
            .agg(rows=("sample_weight", "size"), weighted=("sample_weight", "sum"))
            .reset_index().sort_values(["label_phase", "pred_phase"]))


def _stable_order(rows: pd.DataFrame, seed: int) -> pd.DataFrame:
    key = rows["ev_id"] + "|" + rows["Aircraft_Key"].astype(str) + f"|{seed}"
    return rows.assign(_h=key.map(lambda k: hashlib.sha256(k.encode()).hexdigest())).sort_values("_h").drop(columns="_h")


def disagreements(rows: pd.DataFrame, per_kind: dict[str, int] | None = None, seed: int = 16) -> pd.DataFrame:
    """Rows for the manual review (D-16): in-scope disagreements, a fixed number per kind, chosen
    in a stable hash order so the same rows come back on every run."""
    per_kind = per_kind or {"phase": 20, "weather": 10, "categories": 20}
    kinds = {
        "phase": rows["phase_scope"].astype(bool) & (rows["pred_phase"] != rows["label_phase"]),
        "weather": rows["weather_scope"].astype(bool) & (rows["pred_weather"] != rows["label_weather"]),
        "categories": rows["categories_scope"].astype(bool)
        & (rows["pred_categories"].map(lambda s: sorted(s)) != rows["label_categories"].map(lambda s: sorted(s))),
    }
    picked, seen = [], set()
    for kind, n in per_kind.items():
        candidates = _stable_order(rows[kinds[kind]], seed)
        # A typed boolean mask: an empty plain list would be read by pandas as "select no columns",
        # and concatenating that column-less frame turns the integer key into float.
        unseen = pd.Series([(e, k) not in seen for e, k in zip(candidates["ev_id"], candidates["Aircraft_Key"])],
                           index=candidates.index, dtype=bool)
        candidates = candidates[unseen].head(n)
        seen |= {(r.ev_id, r.Aircraft_Key) for r in candidates.itertuples()}
        picked.append(candidates.assign(kind=kind))
    return pd.concat(picked, ignore_index=True) if picked else rows.head(0).assign(kind=[])


def headline(metrics: pd.DataFrame) -> dict[str, Any]:
    """The few numbers to quote: `all` slice, overall metrics only."""
    top = metrics[(metrics["slice"] == "all") & metrics["class"].isna()]
    return {f"{r.field}.{r.metric}": (None if pd.isna(r.value) else round(r.value, 3)) for r in top.itertuples()}
