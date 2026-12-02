"""eval_rows: predictions meet labels by key, with the right scope for each field."""

import pytest

from ntsb.eval.rows import eval_rows

KEYS = "ev_id string, Aircraft_Key long"
FACTORS = "array<struct<category:string,role:string,evidence:string>>"


@pytest.fixture
def tables(spark):
    """e1: two findings (cause + factor), labels complete. e2: no findings, phase unknown,
    weather 'unknown', engines null. e3: sampled but never answered."""
    sample = spark.createDataFrame([("e1", 1, 2.0), ("e2", 1, 5.0), ("e3", 1, 1.0)], f"{KEYS}, sample_weight double")
    predictions = spark.createDataFrame(
        [("e1", 1, "landing", "vmc", 1, "high",
          [("weather", "factor", "gusting winds"), ("personnel_task_performance", "cause", "not quoted")]),
         ("e2", 1, "taxi", "unknown", None, "low", [])],
        f"{KEYS}, phase_of_flight string, weather_condition string, engine_count long, confidence string, "
        f"contributing_factors {FACTORS}")
    narratives = spark.createDataFrame(
        [("e1", 1, "accp", False, "The pilot reported gusting winds."), ("e2", 1, "accf", True, "Text."),
         ("e3", 1, "accp", False, "Text.")],
        f"{KEYS}, narr_source string, leak_flag boolean, narr_factual string")
    phase = spark.createDataFrame([("e1", 1, "landing"), ("e2", 1, "unknown")], f"{KEYS}, phase string")
    events = spark.createDataFrame([("e1", 2015, "vmc"), ("e2", 2022, "unknown")], "ev_id string, ev_year long, weather string")
    aircraft = spark.createDataFrame([("e1", 1, 1), ("e2", 1, None)], f"{KEYS}, num_eng long")
    findings = spark.createDataFrame(
        [("e1", 1, 1, "personnel_task_performance", "cause"), ("e1", 1, 2, "weather", "factor")],
        f"{KEYS}, finding_no long, rollup string, role string")
    return predictions, sample, narratives, phase, events, aircraft, findings


def test_one_row_per_answered_sampled_aircraft(tables):
    rows = eval_rows(*tables)
    assert sorted(r.ev_id for r in rows.collect()) == ["e1", "e2"]  # e3 has no answer
    assert "narr_factual" not in rows.columns


def test_labels_and_predictions_side_by_side(tables):
    r = eval_rows(*tables).where("ev_id = 'e1'").first()
    assert (r.label_phase, r.pred_phase, r.label_weather, r.pred_weather, r.label_engines, r.pred_engines) == \
        ("landing", "landing", "vmc", "vmc", 1, 1)
    assert r.label_categories == ["personnel_task_performance", "weather"] == r.pred_categories
    assert (r.label_causes, r.label_factors) == (["personnel_task_performance"], ["weather"])
    assert (r.pred_causes, r.pred_factors) == (["personnel_task_performance"], ["weather"])
    assert r.sample_weight == 2.0 and r.narr_source == "accp" and r.ev_year == 2015


def test_scopes_follow_where_labels_exist(tables):
    e1, e2 = (eval_rows(*tables).where(f"ev_id = '{e}'").first() for e in ("e1", "e2"))
    assert e1.phase_scope and e1.weather_scope and e1.engines_scope and e1.categories_scope and e1.role_scope
    assert not (e2.phase_scope or e2.weather_scope or e2.engines_scope or e2.categories_scope or e2.role_scope)
    assert e2.label_categories == [] and e2.has_findings is False


def test_evidence_is_marked_verbatim_or_not(tables):
    r = eval_rows(*tables).where("ev_id = 'e1'").first()
    assert {f.category: f.verbatim for f in r.contributing_factors} == \
        {"weather": True, "personnel_task_performance": False}
