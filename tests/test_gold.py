"""Gold accident_facts and cause_stats (D-51)."""

import pytest

from ntsb.gold.facts import REPORT_PDF, accident_facts, cause_stats
from ntsb.gold.silver_to_gold import silver_to_gold

KEYS = "ev_id string, Aircraft_Key long"


def test_report_url_only_for_all_digit_event_ids(spark):
    from ntsb.gold.facts import report_url
    df = spark.createDataFrame([("20250102199500",), ("20080117X00068",)], "ev_id string")
    urls = {r.ev_id: r.url for r in df.select("ev_id", report_url().alias("url")).collect()}
    assert urls["20250102199500"] == REPORT_PDF.format(case="199500")
    assert urls["20080117X00068"] is None


@pytest.fixture
def silver(spark):
    """New-format accident: single-engine, landing, fatal, three findings (weather as cause and as
    factor, personnel_decision as cause). Old-format accident: twin, no phase, no findings."""
    from datetime import date
    events = spark.createDataFrame(
        [("20250102199500", "ERA25LA088", date(2025, 1, 1), 2025, "Naples", "FL", "USA", "FATL", 1, "NITE", "vmc"),
         ("20080117X00068", "SEA08LA058", date(2008, 1, 10), 2008, "Perris", "CA", "USA", "NONE", 0, "DAYL", None)],
        "ev_id string, ntsb_no string, ev_date date, ev_year long, ev_city string, ev_state string, "
        "ev_country string, ev_highest_injury string, inj_tot_f long, light_cond string, weather string")
    aircraft = spark.createDataFrame(
        [("20250102199500", 1, "BEECH", "A36", "AIR", 1, "SUBS", "091"),
         ("20080117X00068", 1, "PIPER", "PA-34", "AIR", 2, "SUBS", "091")],
        f"{KEYS}, acft_make string, acft_model string, acft_category string, num_eng long, damage string, "
        "far_part string")
    phase = spark.createDataFrame([("20250102199500", 1, "landing")], f"{KEYS}, phase string")
    findings = spark.createDataFrame(
        [("20250102199500", 1, 1, "weather", "cause"), ("20250102199500", 1, 2, "weather", "factor"),
         ("20250102199500", 1, 3, "personnel_decision", "cause")],
        f"{KEYS}, finding_no long, rollup string, role string")
    narratives = spark.createDataFrame([("20250102199500", 1, "The pilot's decision...")], f"{KEYS}, narr_cause string")
    return events, aircraft, phase, findings, narratives


def test_one_fact_row_per_aircraft_with_labels_and_link(silver):
    facts = {r.ev_id: r for r in accident_facts(*silver, predictions=None).collect()}
    assert len(facts) == 2
    new, old = facts["20250102199500"], facts["20080117X00068"]
    assert new.categories == ["personnel_decision", "weather"] and new.causes == ["personnel_decision", "weather"]
    assert new.factors == ["weather"] and new.engines == "1" and new.report_url.endswith("/199500/pdf")
    assert old.categories == [] and old.has_findings is False and old.report_url is None and old.engines == "2"
    assert new.pred_phase is None and new.has_prediction is False  # no extraction yet


def test_predictions_are_carried_for_display(spark, silver):
    predictions = spark.createDataFrame(
        [("20250102199500", 1, "approach", "imc", 1, [("weather", "cause", "fog")], "claude-haiku-5-5", "v1")],
        f"{KEYS}, phase_of_flight string, weather_condition string, engine_count long, "
        "contributing_factors array<struct<category:string,role:string,evidence:string>>, "
        "model string, prompt_version string")
    new = accident_facts(*silver, predictions=predictions).where("ev_id = '20250102199500'").first()
    assert (new.pred_phase, new.pred_weather, new.pred_categories, new.has_prediction) == \
        ("approach", "imc", ["weather"], True)


def test_cause_stats_count_aircraft_not_findings(silver):
    stats = {(r.basis, r.category): (r.aircraft, r.fatal_aircraft, r.phase, r.weather)
             for r in cause_stats(accident_facts(*silver, predictions=None)).collect()}
    # Two weather findings on one aircraft count once under "any".
    assert stats[("any", "weather")] == (1, 1, "landing", "vmc")
    assert stats[("cause", "weather")][0] == 1 and stats[("factor", "weather")][0] == 1
    assert ("factor", "personnel_decision") not in stats
    assert all(k[1] != "" for k in stats)  # the aircraft without findings adds no rows


def test_silver_to_gold_writes_both_tables(spark, tmp_path, silver):
    config = {"env": "local", "storage_root": str(tmp_path), "catalog": "ntsb",
              "schemas": {"silver": "silver", "gold": "gold"}}
    names = ["events", "aircraft", "flight_phase", "findings_normalized", "narratives"]
    for name, df in zip(names, silver):
        df.write.format("delta").save(str(tmp_path / "ntsb" / "silver" / name))
    summary = silver_to_gold(spark, config)  # no extractions table yet: pred_* are null
    assert summary["accident_facts"] == {"aircraft": 2, "with_report_url": 1, "with_findings": 1,
                                         "with_prediction": 0}
    # any: weather, personnel_decision; cause: the same two; factor: weather.
    assert summary["cause_stats_rows"] == 5
