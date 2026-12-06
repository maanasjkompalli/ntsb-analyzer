"""The eval job end to end on local Delta tables: every gold table is written and readable."""

from datetime import datetime, timezone

import pytest

from ntsb.eval.run import run_eval
from ntsb.llm.extract import SCHEMA

KEYS = "ev_id string, Aircraft_Key long"


@pytest.fixture
def config(spark, tmp_path):
    """Two sampled aircraft: e1 answered right, e2 answered with the wrong phase."""
    config = {"env": "local", "storage_root": str(tmp_path), "catalog": "ntsb",
              "schemas": {"silver": "silver", "gold": "gold"}}
    at = datetime(2026, 12, 2, tzinfo=timezone.utc)

    def answer(ev, phase):
        return (ev, 1, "claude-haiku-5-5", "v1", "h", phase, "vmc", 1, [("weather", "factor", "gusts")], "high",
                None, "end_turn", "claude-haiku-5-5", 1, 0, 1, 1, "r", at)

    tables = {
        "extractions": spark.createDataFrame([answer("e1", "landing"), answer("e2", "taxi")], SCHEMA),
        "extraction_sample": spark.createDataFrame([("e1", 1, 3.0), ("e2", 1, 1.0)], f"{KEYS}, sample_weight double"),
        "narratives": spark.createDataFrame([("e1", 1, "accp", False, "Strong gusts."), ("e2", 1, "accp", True, "Gusts.")],
                                            f"{KEYS}, narr_source string, leak_flag boolean, narr_factual string"),
        "flight_phase": spark.createDataFrame([("e1", 1, "landing"), ("e2", 1, "landing")], f"{KEYS}, phase string"),
        "events": spark.createDataFrame([("e1", 2015, "vmc"), ("e2", 2016, "vmc")],
                                        "ev_id string, ev_year long, weather string"),
        "aircraft": spark.createDataFrame([("e1", 1, 1), ("e2", 1, 1)], f"{KEYS}, num_eng long"),
        "findings_normalized": spark.createDataFrame(
            [("e1", 1, 1, "weather", "factor"), ("e2", 1, 1, "weather", "cause")],
            f"{KEYS}, finding_no long, rollup string, role string"),
    }
    for name, df in tables.items():
        df.write.format("delta").save(str(tmp_path / "ntsb" / "silver" / name))
    return config


def gold(spark, config, name):
    return spark.read.format("delta").load(f"{config['storage_root']}/ntsb/gold/{name}")


def test_eval_writes_every_gold_table_with_the_run(spark, config):
    summary = run_eval(spark, config)
    assert summary["rows"] == 2
    # Weighted: e1 (weight 3) right, e2 (weight 1) wrong.
    assert summary["headline"]["phase.accuracy"] == pytest.approx(0.75)
    assert summary["headline"]["phase.accuracy_unweighted"] == pytest.approx(0.5)
    for name in ("eval_rows", "eval_metrics", "eval_confusion_phase", "eval_disagreements"):
        df = gold(spark, config, name)
        assert df.count() > 0
        assert {r.model for r in df.select("model").distinct().collect()} == {"claude-haiku-5-5"}


def test_missing_metrics_are_null_not_nan(spark, config):
    run_eval(spark, config)
    m = gold(spark, config, "eval_metrics")
    # personnel_decision is never predicted: its precision is undefined, stored as null.
    row = m.where("slice = 'all' AND field = 'categories' AND class = 'personnel_decision' "
                  "AND metric = 'precision'").first()
    assert row.value is None
    assert m.where("isnan(value)").count() == 0


def test_disagreements_carry_the_narrative(spark, config):
    run_eval(spark, config)
    (row,) = gold(spark, config, "eval_disagreements").collect()
    assert (row.ev_id, row.kind, row.label_phase, row.pred_phase) == ("e2", "phase", "landing", "taxi")
    assert row.narr_factual == "Gusts."


def test_nothing_to_grade_raises(spark, config):
    with pytest.raises(ValueError, match="no extractions to grade"):
        run_eval(spark, config, prompt_version="v9")
