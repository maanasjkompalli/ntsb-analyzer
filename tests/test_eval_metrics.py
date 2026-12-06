"""Eval metric math on hand-built rows, with the expected numbers worked out by hand."""

import pandas as pd
import pytest

from ntsb.eval.metrics import all_metrics, confusion, disagreements, evidence, multi_label, single_label


def rows(*specs):
    """Eval rows from dicts; unspecified fields get neutral defaults."""
    base = {"ev_id": "e", "Aircraft_Key": 1, "sample_weight": 1.0, "leak_flag": False, "narr_source": "accp",
            "label_phase": "landing", "pred_phase": "landing", "phase_scope": True,
            "label_weather": "vmc", "pred_weather": "vmc", "weather_scope": True,
            "label_engines": 1.0, "pred_engines": 1.0, "engines_scope": True,
            "label_categories": [], "pred_categories": [], "categories_scope": True,
            "label_causes": [], "pred_causes": [], "label_factors": [], "pred_factors": [], "role_scope": False,
            "contributing_factors": []}
    return pd.DataFrame([{**base, "ev_id": f"e{i}", **s} for i, s in enumerate(specs)])


def value(recs, metric, cls=None):
    (match,) = [r for r in recs if r["metric"] == metric and r["class"] == cls]
    return match["value"]


def test_accuracy_counts_abstentions_as_wrong_and_coverage_separates_them():
    # 4 in scope: 2 right, 1 wrong, 1 "unknown"; 1 out of scope (ignored).
    d = rows({"pred_phase": "landing"}, {"pred_phase": "landing"}, {"pred_phase": "taxi"},
             {"pred_phase": "unknown"}, {"phase_scope": False, "pred_phase": "taxi"})
    recs = single_label(d, "phase")
    assert value(recs, "accuracy") == pytest.approx(2 / 4)
    assert value(recs, "coverage") == pytest.approx(3 / 4)
    assert value(recs, "accuracy_when_answered") == pytest.approx(2 / 3)


def test_rates_are_weighted_and_support_is_raw_rows():
    # A rare-cell row with weight 1 is wrong; a common-cell row with weight 9 is right.
    d = rows({"sample_weight": 9.0}, {"sample_weight": 1.0, "pred_phase": "taxi"})
    recs = single_label(d, "phase")
    assert value(recs, "accuracy") == pytest.approx(0.9)
    assert value(recs, "accuracy_unweighted") == pytest.approx(0.5)
    assert [r["support"] for r in recs if r["metric"] == "accuracy"] == [2]


def test_per_class_precision_and_recall():
    # landing: labels 3, predicted 2 (both right) -> precision 1, recall 2/3.
    # approach: label 1, predicted 2 (1 right)    -> precision 1/2, recall 1.
    d = rows({}, {}, {"pred_phase": "approach"},
             {"label_phase": "approach", "pred_phase": "approach"})
    recs = single_label(d, "phase")
    assert value(recs, "precision", "landing") == pytest.approx(1.0)
    assert value(recs, "recall", "landing") == pytest.approx(2 / 3)
    assert value(recs, "f1", "landing") == pytest.approx(0.8)
    assert value(recs, "precision", "approach") == pytest.approx(0.5)
    assert value(recs, "recall", "approach") == pytest.approx(1.0)
    assert value(recs, "macro_f1") == pytest.approx((0.8 + 2 / 3) / 2)


def test_engine_classes_are_named_as_integers():
    recs = single_label(rows({}, {"label_engines": 2.0, "pred_engines": None}), "engines")
    assert value(recs, "recall", "2") == 0.0
    assert value(recs, "coverage") == pytest.approx(0.5)


def test_multi_label_counts_each_category_per_aircraft():
    # weather: label in 2 rows, predicted in 3, both in 2 -> precision 2/3, recall 1.
    # personnel_decision: label in 1 row, never predicted -> precision none, recall 0.
    d = rows({"label_categories": ["weather"], "pred_categories": ["weather"]},
             {"label_categories": ["weather", "personnel_decision"], "pred_categories": ["weather"]},
             {"label_categories": ["maintenance"], "pred_categories": ["weather", "maintenance"]},
             {"categories_scope": False, "pred_categories": ["weather"]})
    recs = multi_label(d, "categories")
    assert value(recs, "precision", "weather") == pytest.approx(2 / 3)
    assert value(recs, "recall", "weather") == pytest.approx(1.0)
    assert value(recs, "precision", "personnel_decision") is None
    assert value(recs, "recall", "personnel_decision") == 0.0
    # micro: tp 3 (weather 2, maintenance 1), predicted 4, labeled 4.
    assert value(recs, "micro_precision") == pytest.approx(3 / 4)
    assert value(recs, "micro_recall") == pytest.approx(3 / 4)
    # macro over the 3 categories with labels: weather 0.8, personnel_decision 0, maintenance 1.
    assert value(recs, "macro_f1") == pytest.approx((0.8 + 0 + 1) / 3)


def test_causes_are_scored_only_where_a_role_was_recorded():
    d = rows({"role_scope": True, "label_causes": ["weather"], "pred_causes": ["weather"]},
             {"role_scope": False, "label_causes": [], "pred_causes": ["maintenance"]})
    recs = multi_label(d, "causes")
    assert value(recs, "micro_precision") == pytest.approx(1.0)


def test_evidence_verbatim_share_and_precision_by_kind():
    d = rows({"label_categories": ["weather"], "contributing_factors": [
                {"category": "weather", "verbatim": True}, {"category": "maintenance", "verbatim": False}]},
             {"label_categories": ["weather"], "contributing_factors": [{"category": "weather", "verbatim": False}]})
    recs = evidence(d)
    assert value(recs, "verbatim_share") == pytest.approx(1 / 3)
    assert value(recs, "precision_verbatim") == pytest.approx(1.0)
    assert value(recs, "precision_not_verbatim") == pytest.approx(1 / 2)


def test_slices_split_by_leak_flag_and_source():
    d = rows({}, {"leak_flag": True, "pred_phase": "taxi", "narr_source": "accf"})
    m = all_metrics(d)
    acc = m[(m.field == "phase") & (m.metric == "accuracy")].set_index("slice")["value"]
    assert acc["all"] == pytest.approx(0.5)
    assert acc["no_leak_flag"] == pytest.approx(1.0)
    assert acc["accp"] == pytest.approx(1.0) and acc["accf"] == pytest.approx(0.0)


def test_confusion_matrix_cells():
    d = rows({}, {}, {"pred_phase": "approach"}, {"phase_scope": False, "pred_phase": "taxi"})
    cells = {(r.label_phase, r.pred_phase): r.rows for r in confusion(d).itertuples()}
    assert cells == {("landing", "approach"): 1, ("landing", "landing"): 2}


def test_disagreements_are_stable_and_unique():
    d = rows(*[{"pred_phase": "taxi", "pred_weather": "imc"} for _ in range(6)])
    picked = disagreements(d, {"phase": 3, "weather": 5})
    assert list(picked.kind) == ["phase"] * 3 + ["weather"] * 3  # no row picked twice
    again = disagreements(d, {"phase": 3, "weather": 5})
    assert list(picked.ev_id) == list(again.ev_id)


def test_a_kind_without_disagreements_keeps_integer_keys():
    picked = disagreements(rows({"pred_phase": "taxi"}, {}))  # no weather or category disagreements
    assert list(picked.kind) == ["phase"]
    assert picked["Aircraft_Key"].dtype == "int64"
