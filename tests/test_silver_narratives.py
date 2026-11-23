"""silver_narratives and the D-38 rule: narr_accf is used only when narr_accp is empty."""

from datetime import datetime

import pytest
from pyspark.sql import functions as F
from pyspark.testing import assertDataFrameEqual

from conftest import load_avall_fixture
from ntsb.bronze.write import to_bronze_df
from ntsb.silver.narratives import COLUMNS, check_factual_source, silver_narratives

TS = datetime(2026, 11, 20, 16, 0, 0)


@pytest.fixture
def fixture_bronze(spark):
    return to_bronze_df(spark, "narratives", load_avall_fixture("narratives"), "avall.zip", TS)


def rows_df(spark, rows):
    """Bronze-shaped narratives from (ev_id, narr_accp, narr_accf, narr_cause) tuples."""
    return spark.createDataFrame(
        [(ev, 1, accp, accf, cause) for ev, accp, accf, cause in rows],
        "ev_id string, Aircraft_Key long, narr_accp string, narr_accf string, narr_cause string",
    )


def test_accp_wins_whenever_it_has_text(spark):
    df = silver_narratives(rows_df(spark, [("e1", "Factual.", "Analysis.", "Cause.")]))
    assert [(r.narr_factual, r.narr_source) for r in df.collect()] == [("Factual.", "accp")]


@pytest.mark.parametrize("empty_accp", [None, "", "   \n\t"])
def test_accf_is_used_only_when_accp_is_empty(spark, empty_accp):
    df = silver_narratives(rows_df(spark, [("e1", empty_accp, "Summary.", "Cause.")]))
    assert [(r.narr_factual, r.narr_source) for r in df.collect()] == [("Summary.", "accf")]


def test_no_text_gives_null_factual_and_source(spark):
    df = silver_narratives(rows_df(spark, [("e1", None, " ", "Cause.")]))
    assert [(r.narr_factual, r.narr_source) for r in df.collect()] == [(None, None)]


def test_narr_cause_never_becomes_factual(spark):
    df = silver_narratives(rows_df(spark, [("e1", None, None, "Cause."), ("e2", "", "", "Cause.")]))
    assert df.where(F.col("narr_factual") == "Cause.").count() == 0


def test_no_row_uses_accf_while_accp_has_text(spark, fixture_bronze):
    """The D-38 guard on real rows: five have both texts (there narr_accf is the analysis section,
    close to the answer key) and one, 20210104102483, has only narr_accf."""
    df = silver_narratives(fixture_bronze)
    accf_rows = df.where(F.col("narr_source") == "accf")
    assert accf_rows.where(F.col("narr_accp").rlike(r"\S")).count() == 0
    assert [r.ev_id for r in accf_rows.collect()] == ["20210104102483"]
    assert df.where(F.col("narr_source") == "accp").count() == 5


def test_fixture_rows_match_expected(spark, fixture_bronze):
    raw = load_avall_fixture("narratives")
    expected = []
    for i, ev in enumerate(raw["ev_id"]):
        accp, accf = raw["narr_accp"][i], raw["narr_accf"][i]
        source = "accp" if (accp or "").strip() else "accf"
        expected.append((ev, raw["Aircraft_Key"][i], accp if source == "accp" else accf, source,
                         accp, accf, raw["narr_cause"][i]))
    d38_columns = ["ev_id", "Aircraft_Key", "narr_factual", "narr_source", "narr_accp", "narr_accf", "narr_cause"]
    actual = silver_narratives(fixture_bronze).select(d38_columns)
    assertDataFrameEqual(actual, spark.createDataFrame(expected, actual.schema))
    assert silver_narratives(fixture_bronze).columns == COLUMNS


@pytest.mark.parametrize("source, factual", [
    ("accf", "Analysis."),   # accf picked while accp has text: the case D-38 forbids
    ("accp", "Analysis."),   # labelled accp but holds accf's text
    (None, "Factual."),      # text with no source
])
def test_check_rejects_rows_that_break_the_rule(spark, source, factual):
    bad = spark.createDataFrame(
        [("e1", 1, factual, source, "Factual.", "Analysis.", "Cause.")],
        "ev_id string, Aircraft_Key long, narr_factual string, narr_source string, "
        "narr_accp string, narr_accf string, narr_cause string",
    )
    with pytest.raises(ValueError, match="D-38"):
        check_factual_source(bad)


# --- leak_flag (D-11, D-40) -----------------------------------------------------------------

@pytest.mark.parametrize("text, phrase", [
    # Sentences from real narratives (ev_id in the comment).
    ("The NTSB determined the probable cause to be a partial loss of engine power.", "ntsb_determined"),  # 20131209X91951
    ("The National Transportation Safety Board determines that the \nprobable cause of this accident was",
     "probable_cause"),  # 20110216X44712, with the line break the source has
    ("He stated that he believed that the cause of the accident was his failure to maintain altitude.",
     "cause_of_accident"),  # 20080717X01062
    ("He affirmed that three combined factors caused the accident.", "caused_accident"),  # 20200814X75909
    ("Contributing to the accident was the pilot's improper advancement of the fuel control lever.",
     "contributed_to_accident"),  # 20080421X00524
    ("The circumstances are consistent with the pilot's failure to maintain control.",
     "consistent_with_failure"),  # 20200128X95048
    ("The accident is consistent with the pilot’s loss of control during landing.",
     "consistent_with_failure"),  # 20200508X55730, curly apostrophe
])
def test_leak_language_is_flagged_with_its_pattern_name(spark, text, phrase):
    row = silver_narratives(rows_df(spark, [("e1", text, None, None)])).first()
    assert row.leak_flag is True and phrase in row.leak_phrases


@pytest.mark.parametrize("text", [
    "Failure to comply with the provisions of this publication could result in engine failure.",
    "Further examination revealed the torque plate was improperly installed.",
    "The autopsy findings were unremarkable.",
    "The ground speed began to decrease consistent with the pilot's decision to reject the takeoff.",
    "The pilot reported an engine failure to air traffic control.",
])
def test_factual_wording_is_not_flagged(spark, text):
    row = silver_narratives(rows_df(spark, [("e1", text, None, None)])).first()
    assert (row.leak_flag, row.leak_phrases) == (False, [])


def test_no_text_is_not_flagged(spark):
    row = silver_narratives(rows_df(spark, [("e1", None, None, "The probable cause was...")])).first()
    assert (row.leak_flag, row.leak_phrases) == (False, [])


def test_leak_flag_reads_only_the_factual_text(spark):
    """narr_accf (the analysis) and narr_cause are never scanned when narr_accp has text."""
    row = silver_narratives(rows_df(spark, [
        ("e1", "The airplane landed hard.", "The probable cause was...", "The probable cause was...")])).first()
    assert (row.leak_flag, row.leak_phrases) == (False, [])


def test_fixture_leak_row_is_flagged(spark, fixture_bronze):
    flagged = {r.ev_id: r.leak_phrases for r in silver_narratives(fixture_bronze).where("leak_flag").collect()}
    assert flagged == {"20080421X00524": ["probable_cause", "ntsb_determined", "cause_of_accident",
                                          "contributed_to_accident"]}
