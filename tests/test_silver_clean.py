"""clean_strings, parse_datetimes and check_unique."""

from datetime import date, datetime

import pytest
from pyspark.testing import assertDataFrameEqual

from ntsb.silver.clean import check_unique, clean_strings, parse_datetimes


def test_clean_strings_trims_all_whitespace_and_blanks_become_null(spark):
    df = spark.createDataFrame(
        [("O69 ", " \n\t", None, 7), ("\tSGJ\n", "", "a b", 8)],
        "apt string, empty string, missing string, n long",
    )
    expected = spark.createDataFrame(
        [("O69", None, None, 7), ("SGJ", None, "a b", 8)],
        "apt string, empty string, missing string, n long",
    )
    assertDataFrameEqual(clean_strings(df), expected)


def test_parse_datetimes_to_date_and_timestamp(spark):
    df = spark.createDataFrame(
        [("2008-01-01 00:00:00", "2020-09-25 18:05:31"), (None, None)], "d string, ts string")
    expected = spark.createDataFrame(
        [(date(2008, 1, 1), datetime(2020, 9, 25, 18, 5, 31)), (None, None)], "d date, ts timestamp_ntz")
    assertDataFrameEqual(parse_datetimes(df, "t", dates=["d"], timestamps=["ts"]), expected)


@pytest.mark.parametrize("bad", ["01/01/2008", "2008-01-01", "2008-13-01 00:00:00"])
def test_parse_datetimes_raises_on_malformed_text(spark, bad):
    df = spark.createDataFrame([("2008-01-01 00:00:00",), (bad,)], "d string")
    with pytest.raises(ValueError, match=r"t: unparseable dates .*'d': 1"):
        parse_datetimes(df, "t", dates=["d"])


def test_check_unique_passes_on_unique_keys(spark):
    check_unique(spark.createDataFrame([("e1", 1), ("e1", 2), ("e2", 1)], "ev_id string, k long"),
                 "t", ["ev_id", "k"])


def test_check_unique_raises_on_duplicates(spark):
    df = spark.createDataFrame([("e1", 1), ("e1", 1)], "ev_id string, k long")
    with pytest.raises(ValueError, match=r"duplicate keys .*\('e1', 1\)"):
        check_unique(df, "t", ["ev_id", "k"])


def test_check_unique_raises_on_null_keys(spark):
    df = spark.createDataFrame([("e1", None)], "ev_id string, k long")
    with pytest.raises(ValueError, match="null key"):
        check_unique(df, "t", ["ev_id", "k"])
