"""write_bronze against real avall.mdb rows (tests/fixtures/avall, D-29)."""

from datetime import datetime

import pytest
from pyspark.sql import types as T
from pyspark.testing import assertDataFrameEqual

from conftest import load_avall_fixture
from ntsb.bronze.write import bronze_schema, spark_type, to_bronze_df, write_bronze

TS = datetime(2026, 11, 20, 16, 0, 0)
SRC = "/Volumes/ntsb/bronze/raw/avall_2026-11-20.zip"


def bronze(spark, table, columns=None):
    return to_bronze_df(spark, table, columns or load_avall_fixture(table), SRC, TS)


# --- schema ---------------------------------------------------------------------------------

def test_types_follow_the_values(spark):
    types = {f.name: f.dataType for f in bronze(spark, "events").schema.fields}
    assert types["ev_id"] == T.StringType()
    assert types["ev_date"] == T.StringType()  # dates arrive as text; silver parses them
    assert types["ev_time"] == T.LongType()
    assert types["apt_dist"] == T.DoubleType()


def test_all_null_column_becomes_string(spark):
    types = {f.name: f.dataType for f in bronze(spark, "narratives").schema.fields}
    assert types["narr_inc"] == T.StringType()


def test_empty_table_keeps_its_columns(spark):
    df = bronze(spark, "Occurrences")
    assert df.count() == 0
    assert "ev_id" in df.columns and df.columns[-2:] == ["_ingest_ts", "_source_file"]


def test_bool_is_not_treated_as_int():
    assert spark_type("t", "c", [True, None, False]) == T.BooleanType()


def test_int_and_float_widen_to_double():
    assert spark_type("t", "c", [1, 2.5, None]) == T.DoubleType()


def test_other_mixed_types_raise():
    with pytest.raises(TypeError, match="t.c"):
        spark_type("t", "c", ["1", 2])


def test_invalid_column_names_are_renamed_and_original_kept():
    schema = bronze_schema("eADMSPUB_DataDictionary", {"Category of Data": ["x"], "Column": ["y"]})
    assert schema["Category_of_Data"].metadata == {"source_name": "Category of Data"}
    assert schema["Column"].metadata == {}


def test_rename_collision_raises():
    with pytest.raises(ValueError, match="'a b' and 'a_b' both map to 'a_b'"):
        bronze_schema("t", {"a b": [1], "a_b": [2]})


def test_metadata_column_collision_raises(spark):
    with pytest.raises(ValueError, match="_source_file"):
        to_bronze_df(spark, "t", {"_source_file": ["x"]}, SRC, TS)


# --- values -------------------------------------------------------------------------------

def test_values_unchanged(spark):
    source = load_avall_fixture("narratives")
    expected = spark.createDataFrame(
        list(zip(source["ev_id"], source["Aircraft_Key"], source["narr_accp"], source["narr_cause"])),
        "ev_id string, Aircraft_Key long, narr_accp string, narr_cause string",
    )
    actual = bronze(spark, "narratives", source).select("ev_id", "Aircraft_Key", "narr_accp", "narr_cause")
    assertDataFrameEqual(actual, expected)


def test_probable_cause_is_kept_in_bronze(spark):
    # The leakage rule (D-10) limits what reaches the model, not what bronze stores:
    # narr_cause must come through intact for the Q&A app.
    source = load_avall_fixture("narratives")
    i = source["ev_id"].index("20080421X00524")
    actual = bronze(spark, "narratives").where("ev_id = '20080421X00524'").select("narr_cause")
    assertDataFrameEqual(actual, spark.createDataFrame([(source["narr_cause"][i],)], "narr_cause string"))


def test_multi_aircraft_event_keeps_both_aircraft(spark):
    actual = bronze(spark, "aircraft").where("ev_id = '20080107X00026'").select("ev_id", "Aircraft_Key")
    expected = spark.createDataFrame([("20080107X00026", 1), ("20080107X00026", 2)], "ev_id string, Aircraft_Key long")
    assertDataFrameEqual(actual, expected)


def test_ingest_metadata_on_every_row(spark):
    actual = bronze(spark, "Findings").select("_ingest_ts", "_source_file")
    n = len(load_avall_fixture("Findings")["ev_id"])
    expected = spark.createDataFrame([(TS, SRC)] * n, actual.schema)
    assertDataFrameEqual(actual, expected)


# --- writing ------------------------------------------------------------------------------

def test_write_to_path_reads_back_identically(spark, tmp_path):
    target = str(tmp_path / "bronze" / "events")
    df = bronze(spark, "events")
    write_bronze(df, target)
    assertDataFrameEqual(spark.read.format("delta").load(target), df)


def test_write_to_table_name_uses_the_catalog(spark):
    # On Databricks the target is a Unity Catalog name; locally the session catalog stands in.
    spark.sql("CREATE DATABASE IF NOT EXISTS bronze")
    df = bronze(spark, "Events_Sequence")
    write_bronze(df, "bronze.events_sequence")
    assertDataFrameEqual(spark.table("bronze.events_sequence"), df)


def test_rewrite_is_idempotent(spark, tmp_path):
    target = str(tmp_path / "bronze" / "aircraft")
    write_bronze(bronze(spark, "aircraft"), target)
    write_bronze(bronze(spark, "aircraft"), target)
    assertDataFrameEqual(spark.read.format("delta").load(target), bronze(spark, "aircraft"))


def test_new_snapshot_replaces_rows_and_schema(spark, tmp_path):
    target = str(tmp_path / "bronze" / "t")
    write_bronze(to_bronze_df(spark, "t", {"a": [1, 2, 3]}, "old.zip", TS), target)
    new = to_bronze_df(spark, "t", {"a": [1], "b": ["new column"]}, "new.zip", TS)
    write_bronze(new, target)
    assertDataFrameEqual(spark.read.format("delta").load(target), new)


def test_renamed_column_metadata_survives_delta(spark, tmp_path):
    target = str(tmp_path / "bronze" / "dict")
    write_bronze(to_bronze_df(spark, "d", {"Code meaning": ["x"]}, SRC, TS), target)
    field = spark.read.format("delta").load(target).schema["Code_meaning"]
    assert field.metadata == {"source_name": "Code meaning"}
