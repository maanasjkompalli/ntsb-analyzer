"""bronze_to_silver end to end on the fixtures: bronze Delta tables in, silver Delta tables out."""

from datetime import datetime

import pytest
from pyspark.sql import functions as F

from conftest import load_avall_fixture
from ntsb.bronze.write import to_bronze_df, write_bronze
from ntsb.config import table_target
from ntsb.silver import bronze_to_silver as b2s
from ntsb.tables import read_table

TS = datetime(2026, 11, 20, 16, 0, 0)
FIXTURES = {"events": "events", "aircraft": "aircraft", "narratives": "narratives", "findings": "Findings",
            "events_sequence": "Events_Sequence", "eadmspub_datadictionary": "eadmspub_datadictionary"}


def local_config(tmp_path, min_year=2008):
    return {"env": "local", "storage_root": str(tmp_path / "data"), "catalog": "ntsb",
            "schemas": {"bronze": "bronze", "silver": "silver", "gold": "gold"},
            "source": {"min_year": min_year}}


@pytest.fixture
def bronze_written(spark, tmp_path):
    config = local_config(tmp_path)
    for table, fixture in FIXTURES.items():
        df = to_bronze_df(spark, fixture, load_avall_fixture(fixture), "avall.zip", TS)
        write_bronze(df, table_target(config, "bronze", table))
    return config


def silver(spark, config, table):
    return read_table(spark, table_target(config, "silver", table))


def test_writes_every_silver_table_reconciled_with_bronze(spark, bronze_written):
    summary = b2s.bronze_to_silver(spark, bronze_written)
    assert summary["tables"] == {
        "events": {"bronze": 5, "silver": 5, "dropped_by_year": 0},
        "aircraft": {"bronze": 6, "silver": 6, "dropped_by_year": 0},
        "narratives": {"bronze": 6, "silver": 6, "dropped_by_year": 0},
        "findings_normalized": {"bronze": 16, "silver": 16, "dropped_by_year": 0},
        "flight_phase": {"bronze": 6, "silver": 6, "dropped_by_year": 0},
    }
    for table, counts in summary["tables"].items():
        assert silver(spark, bronze_written, table).count() == counts["silver"]


def test_summary_counts_come_from_the_written_tables(spark, bronze_written):
    counts = b2s.bronze_to_silver(spark, bronze_written)["counts"]
    assert counts["narr_source"] == {"accf": 1, "accp": 5}
    assert counts["leak_flag"] == {"False": 5, "True": 1}
    assert counts["leak_phrases"] == {"cause_of_accident": 1, "contributed_to_accident": 1,
                                      "ntsb_determined": 1, "probable_cause": 1}
    assert counts["decode_source"] == {"dictionary": 16}
    assert counts["phase_source"] == {"defining_event": 6}
    assert counts["weather"] == {"vmc": 5}


def test_year_filter_is_reconciled_as_dropped_rows(spark, bronze_written):
    config = {**bronze_written, "source": {"min_year": 2015}}
    tables = b2s.bronze_to_silver(spark, config)["tables"]
    assert tables["events"] == {"bronze": 5, "silver": 2, "dropped_by_year": 3}
    assert tables["findings_normalized"]["dropped_by_year"] == 11


def test_rerun_overwrites_instead_of_appending(spark, bronze_written):
    b2s.bronze_to_silver(spark, bronze_written)
    b2s.bronze_to_silver(spark, bronze_written)
    assert silver(spark, bronze_written, "findings_normalized").count() == 16


def test_reconcile_fails_when_a_join_loses_or_duplicates_rows(spark, bronze_written):
    bronze_findings = read_table(spark, table_target(bronze_written, "bronze", "findings"))
    kept = bronze_findings.select("ev_id").distinct()
    with pytest.raises(ValueError, match=r"silver.findings_normalized: 32 rows, expected 16"):
        b2s.reconcile("findings_normalized", bronze_findings, bronze_findings.unionByName(bronze_findings), kept)
    with pytest.raises(ValueError, match=r"silver.findings_normalized: 15 rows, expected 16"):
        b2s.reconcile("findings_normalized", bronze_findings, bronze_findings.where(F.col("finding_no") != 6), kept)
