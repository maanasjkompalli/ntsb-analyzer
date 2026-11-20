"""Raw -> bronze: every table of a landed avall.zip written to bronze Delta (D-06, D-33, D-36).

    land_raw()  ->  raw_to_bronze()
    source -> raw   raw -> bronze

`run` chains the two and is what the Databricks job calls (through `main`). A run whose landed
file is already recorded in the ingest log is skipped, unless forced.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import zipfile
from collections.abc import Callable
from datetime import datetime, timezone

from pyspark.errors import AnalysisException
from pyspark.sql import SparkSession
from pyspark.sql import types as T

from ntsb.bronze.mdb import read_mdb
from ntsb.bronze.raw import MDB_NAME, land_raw
from ntsb.bronze.write import to_bronze_df, write_bronze
from ntsb.config import Config, load_config, table_target
from ntsb.spark import get_spark

INGEST_LOG = "_ingest_log"
_LOG_SCHEMA = T.StructType([
    T.StructField("source_file", T.StringType(), False),
    T.StructField("sha256", T.StringType(), False),
    T.StructField("ingest_ts", T.TimestampType(), False),
    T.StructField("row_counts", T.MapType(T.StringType(), T.LongType()), False),
])


def bronze_table_name(access_name: str) -> str:
    """Bronze tables are lowercased (`Events_Sequence` -> `events_sequence`): Unity Catalog
    lowercases names anyway, so local paths and Databricks tables match."""
    return access_name.lower()


def raw_to_bronze(
    spark: SparkSession,
    raw_zip: str,
    target_for: Callable[[str], str],
    ingest_ts: datetime | None = None,
) -> dict[str, int]:
    """Write every table in `raw_zip` to `target_for(bronze_table_name)`; return row counts.

    avall.mdb is extracted to a temp dir for access-parser and removed afterwards. All tables
    share one `_ingest_ts`, and `_source_file` is the landed zip.
    """
    ingest_ts = ingest_ts or datetime.now(timezone.utc)
    counts: dict[str, int] = {}
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(raw_zip) as z:
            mdb_path = z.extract(MDB_NAME, tmp)
        for access_name, columns in read_mdb(mdb_path):
            name = bronze_table_name(access_name)
            write_bronze(to_bronze_df(spark, access_name, columns, raw_zip, ingest_ts), target_for(name))
            counts[name] = len(next(iter(columns.values()), []))
    return counts


def is_ingested(spark: SparkSession, log_target: str, source_file: str) -> bool:
    """True if the ingest log records `source_file`. A log row is written only after every table
    of that file is written, so a run that failed partway is not mistaken for done."""
    try:
        log = spark.read.format("delta").load(log_target) if "/" in log_target else spark.read.table(log_target)
        return log.where(log.source_file == source_file).limit(1).count() > 0
    except AnalysisException:  # no log yet: nothing has been ingested
        return False


def record_ingest(spark: SparkSession, log_target: str, source_file: str, sha256: str,
                  ingest_ts: datetime, counts: dict[str, int]) -> None:
    row = spark.createDataFrame([(source_file, sha256, ingest_ts, counts)], _LOG_SCHEMA)
    writer = row.write.format("delta").mode("append")
    writer.save(log_target) if "/" in log_target else writer.saveAsTable(log_target)


def run(spark: SparkSession, config: Config, force: bool = False) -> dict:
    """Land the latest NTSB file, then write it to bronze unless the log says it's done."""
    raw = land_raw(config["source"]["avall_url"], config["source"]["landing_dir"])
    log_target = table_target(config, "bronze", INGEST_LOG)
    if not force and is_ingested(spark, log_target, raw.path):
        return {"source_file": raw.path, "new_download": raw.is_new, "skipped": True}
    ingest_ts = datetime.now(timezone.utc)
    counts = raw_to_bronze(spark, raw.path, lambda t: table_target(config, "bronze", t), ingest_ts)
    record_ingest(spark, log_target, raw.path, raw.sha256, ingest_ts, counts)
    return {"source_file": raw.path, "new_download": raw.is_new, "skipped": False, "row_counts": counts}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Land the NTSB avall.zip and write bronze tables.")
    parser.add_argument("--conf", required=True, help="conf/local.yaml or conf/databricks.yaml")
    parser.add_argument("--force", action="store_true", help="re-ingest even if already logged")
    args = parser.parse_args(argv)
    config = load_config(args.conf)
    print(json.dumps(run(get_spark(config["env"]), config, force=args.force), indent=1))


if __name__ == "__main__":
    main()
