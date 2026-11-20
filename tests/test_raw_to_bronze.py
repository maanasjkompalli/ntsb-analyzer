"""raw_to_bronze and run, with read_mdb serving the real-row fixtures (D-29) and land_raw
replaced, so no network and no real avall.mdb are needed."""

import io
import zipfile
from datetime import datetime
from pathlib import Path

import pytest
from pyspark.testing import assertDataFrameEqual

from conftest import load_avall_fixture
from ntsb.bronze import raw_to_bronze as r2b
from ntsb.bronze.raw import RawFile
from ntsb.bronze.write import to_bronze_df
from ntsb.config import table_target

FIXTURE_TABLES = ["events", "aircraft", "narratives", "Findings", "Events_Sequence", "Occurrences"]
TS = datetime(2026, 11, 20, 16, 0, 0)


@pytest.fixture
def raw_zip(tmp_path):
    """A landed zip; its avall.mdb content is a placeholder since read_mdb is replaced."""
    path = tmp_path / "raw" / "avall_2026-11-20.zip"
    path.parent.mkdir()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("avall.mdb", b"placeholder")
    path.write_bytes(buf.getvalue())
    return str(path)


@pytest.fixture
def mdb_reads(monkeypatch):
    """Replace read_mdb with one serving the fixtures; records the paths it was given."""
    seen = []

    def fake_read_mdb(path, tables=None):
        assert Path(path).name == "avall.mdb" and Path(path).read_bytes() == b"placeholder"
        seen.append(path)
        for name in FIXTURE_TABLES:
            yield name, load_avall_fixture(name)

    monkeypatch.setattr(r2b, "read_mdb", fake_read_mdb)
    return seen


def local_config(tmp_path):
    return {"env": "local", "storage_root": str(tmp_path / "data"), "catalog": "ntsb",
            "schemas": {"bronze": "bronze", "silver": "silver", "gold": "gold"},
            "source": {"avall_url": "https://example/avall.zip", "landing_dir": str(tmp_path / "raw")}}


def read(spark, target):
    return spark.read.format("delta").load(target)


# --- raw_to_bronze --------------------------------------------------------------------------

def test_writes_every_table_lowercased_with_row_counts(spark, tmp_path, raw_zip, mdb_reads):
    counts = r2b.raw_to_bronze(spark, raw_zip, lambda t: str(tmp_path / "bronze" / t), TS)
    assert counts == {"events": 5, "aircraft": 6, "narratives": 6, "findings": 16,
                      "events_sequence": 8, "occurrences": 0}
    assert sorted(p.name for p in (tmp_path / "bronze").iterdir()) == sorted(counts)


def test_tables_match_write_bronze_output(spark, tmp_path, raw_zip, mdb_reads):
    r2b.raw_to_bronze(spark, raw_zip, lambda t: str(tmp_path / "bronze" / t), TS)
    expected = to_bronze_df(spark, "Events_Sequence", load_avall_fixture("Events_Sequence"), raw_zip, TS)
    assertDataFrameEqual(read(spark, str(tmp_path / "bronze" / "events_sequence")), expected)


def test_extracted_mdb_is_removed_afterwards(spark, tmp_path, raw_zip, mdb_reads):
    r2b.raw_to_bronze(spark, raw_zip, lambda t: str(tmp_path / "bronze" / t), TS)
    assert len(mdb_reads) == 1 and not Path(mdb_reads[0]).exists()


# --- config ----------------------------------------------------------------------------------

def test_table_target_is_a_path_locally_and_a_name_on_databricks(tmp_path):
    config = local_config(tmp_path)
    assert table_target(config, "bronze", "events") == f"{tmp_path}/data/ntsb/bronze/events"
    assert table_target({**config, "env": "databricks"}, "bronze", "events") == "ntsb.bronze.events"


# --- run -------------------------------------------------------------------------------------

@pytest.fixture
def landed(monkeypatch, raw_zip):
    """Replace land_raw so run 'lands' raw_zip without a download."""
    def fake_land_raw(url, landing_dir):
        return RawFile(raw_zip, "abc123", is_new=True)
    monkeypatch.setattr(r2b, "land_raw", fake_land_raw)


def test_run_ingests_and_logs(spark, tmp_path, raw_zip, mdb_reads, landed):
    config = local_config(tmp_path)
    result = r2b.run(spark, config)
    assert result["skipped"] is False and result["row_counts"]["findings"] == 16
    log = read(spark, table_target(config, "bronze", "_ingest_log")).collect()
    assert [(r.source_file, r.sha256, r.row_counts["events"]) for r in log] == [(raw_zip, "abc123", 5)]


def test_run_skips_a_file_already_in_the_log(spark, tmp_path, raw_zip, mdb_reads, landed):
    config = local_config(tmp_path)
    r2b.run(spark, config)
    result = r2b.run(spark, config)
    assert result["skipped"] is True
    assert len(mdb_reads) == 1  # bronze was not rewritten


def test_force_reingests_and_logs_again(spark, tmp_path, raw_zip, mdb_reads, landed):
    config = local_config(tmp_path)
    r2b.run(spark, config)
    assert r2b.run(spark, config, force=True)["skipped"] is False
    assert read(spark, table_target(config, "bronze", "_ingest_log")).count() == 2


def test_failed_run_is_not_logged_so_the_next_run_retries(spark, tmp_path, raw_zip, landed, monkeypatch):
    def failing_read_mdb(path, tables=None):
        yield "events", load_avall_fixture("events")
        raise OSError("disk full")
    monkeypatch.setattr(r2b, "read_mdb", failing_read_mdb)
    config = local_config(tmp_path)
    with pytest.raises(OSError):
        r2b.run(spark, config)
    assert not r2b.is_ingested(spark, table_target(config, "bronze", "_ingest_log"), raw_zip)
