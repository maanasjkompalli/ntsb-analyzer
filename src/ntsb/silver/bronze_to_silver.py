"""Bronze -> silver: build every silver table from the current bronze snapshot (D-43).

    bronze.events, aircraft, narratives, findings, events_sequence, eadmspub_datadictionary
        -> silver.events, aircraft, narratives, findings_normalized, flight_phase

Every run rebuilds silver whole from bronze (overwrite), like bronze from the landed file: the
inputs are a full snapshot and the tables are small, so a rebuild is simpler than tracking
changes and always consistent. Before writing, each table is reconciled against bronze by row
count (see `reconcile`), and the run returns a summary of the counts the decision log quotes.
"""

from __future__ import annotations

import argparse
import json

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from ntsb.config import Config, load_config, table_target
from ntsb.silver.events import silver_aircraft, silver_events
from ntsb.silver.findings import silver_findings
from ntsb.silver.narratives import silver_narratives
from ntsb.silver.phase import silver_flight_phase
from ntsb.spark import get_spark

BRONZE_INPUTS = ["events", "aircraft", "narratives", "findings", "events_sequence", "eadmspub_datadictionary"]


def read_table(spark: SparkSession, target: str) -> DataFrame:
    """A Delta path (local runs, contains "/") or a Unity Catalog table name."""
    return spark.read.format("delta").load(target) if "/" in target else spark.read.table(target)


def overwrite_table(df: DataFrame, target: str) -> None:
    writer = df.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
    writer.save(target) if "/" in target else writer.saveAsTable(target)


def reconcile(table: str, bronze: DataFrame, silver: DataFrame, kept_events: DataFrame) -> dict:
    """Check `silver` has exactly one row per `bronze` row whose event is in silver.

    For learning: reconciliation compares row counts across a layer boundary along an
    independent path. Silver tables reach their rows through joins (aircraft -> event, findings
    -> aircraft); the expected count here goes straight from bronze to the kept events by
    `ev_id`. A join that drops rows (an orphan, a key mismatch) or duplicates them (fan-out)
    makes the two counts differ, and the run fails before anything is written.
    """
    expected = bronze.join(kept_events, "ev_id", "left_semi").count()
    actual = silver.count()
    bronze_rows = bronze.count()
    if actual != expected:
        raise ValueError(f"silver.{table}: {actual} rows, expected {expected} "
                         f"(bronze rows {bronze_rows} for events in silver)")
    return {"bronze": bronze_rows, "silver": actual, "dropped_by_year": bronze_rows - expected}


def value_counts(df: DataFrame, col: str) -> dict:
    """{value: count}, with null shown as "null", for the run summary."""
    return {("null" if r[0] is None else str(r[0])): r[1]
            for r in df.groupBy(col).count().orderBy(col).collect()}


def bronze_to_silver(spark: SparkSession, config: Config) -> dict:
    """Build, reconcile and write every silver table; return the run summary."""
    if config["env"] == "databricks":
        spark.sql(f"CREATE SCHEMA IF NOT EXISTS {config['catalog']}.{config['schemas']['silver']}")
    bronze = {t: read_table(spark, table_target(config, "bronze", t)) for t in BRONZE_INPUTS}

    events = silver_events(bronze["events"], config["source"]["min_year"])
    aircraft = silver_aircraft(bronze["aircraft"], events)
    keys = aircraft.select("ev_id", "Aircraft_Key")
    tables = {
        "events": events,
        "aircraft": aircraft,
        # Narratives of silver aircraft only, so the year filter applies to every table.
        "narratives": silver_narratives(bronze["narratives"]).join(keys, ["ev_id", "Aircraft_Key"], "left_semi"),
        "findings_normalized": silver_findings(bronze["findings"], bronze["eadmspub_datadictionary"], aircraft),
        "flight_phase": silver_flight_phase(bronze["events_sequence"], bronze["eadmspub_datadictionary"], aircraft),
    }

    kept_events = events.select("ev_id")
    sources = {"events": "events", "aircraft": "aircraft", "narratives": "narratives",
               "findings_normalized": "findings", "flight_phase": "aircraft"}
    summary: dict = {"tables": {t: reconcile(t, bronze[sources[t]], df, kept_events) for t, df in tables.items()}}

    for name, df in tables.items():
        overwrite_table(df, table_target(config, "silver", name))

    # Counts the decision log quotes (D-38, D-40, D-41, D-42), read back from what was written.
    written = {name: read_table(spark, table_target(config, "silver", name)) for name in tables}
    narr = written["narratives"]
    summary["counts"] = {
        "narr_source": value_counts(narr, "narr_source"),
        "leak_flag": value_counts(narr, "leak_flag"),
        "leak_phrases": {r[0]: r[1] for r in narr.select(F.explode("leak_phrases").alias("p"))
                         .groupBy("p").count().orderBy("p").collect()},
        "accf_median_chars": narr.where(F.col("narr_source") == "accf")
                                 .agg(F.percentile_approx(F.length("narr_factual"), 0.5)).first()[0],
        "decode_source": value_counts(written["findings_normalized"], "decode_source"),
        "role": value_counts(written["findings_normalized"], "role"),
        "rollup": value_counts(written["findings_normalized"], "rollup"),
        "phase_source": value_counts(written["flight_phase"], "phase_source"),
        "phase": value_counts(written["flight_phase"], "phase"),
        "weather": value_counts(written["events"], "weather"),
    }
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the silver tables from bronze.")
    parser.add_argument("--conf", required=True, help="conf/local.yaml or conf/databricks.yaml")
    args = parser.parse_args(argv)
    config = load_config(args.conf)
    print(json.dumps(bronze_to_silver(get_spark(config["env"]), config), indent=1))


if __name__ == "__main__":
    main()
