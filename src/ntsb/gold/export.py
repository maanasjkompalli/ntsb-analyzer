"""Export the gold tables the app reads as Parquet files (D-20, D-52).

The Streamlit app reads gold with pandas, no Spark and no Databricks connection, so it starts
instantly and works offline. This task writes each table as Parquet: on Databricks to the
`ntsb.gold.exports` Volume, from which it is downloaded once with
    databricks fs cp -r dbfs:/Volumes/ntsb/gold/exports ./data/app --overwrite -p maanasjkompalli
and locally straight into `./data/app`. Tables that don't exist yet (the eval tables before the
first extraction) are skipped.
"""

from __future__ import annotations

import argparse
import json

from pyspark.errors import AnalysisException
from pyspark.sql import SparkSession

from ntsb.config import Config, load_config, table_target
from ntsb.spark import get_spark
from ntsb.tables import read_table

APP_TABLES = ["accident_facts", "cause_stats", "eval_metrics", "eval_confusion_phase", "eval_disagreements"]
VOLUME = "exports"


def export_dir(config: Config) -> str:
    if config["env"] == "databricks":
        return f"/Volumes/{config['catalog']}/{config['schemas']['gold']}/{VOLUME}"
    return f"{config['storage_root']}/app"


def export_gold(spark: SparkSession, config: Config) -> dict:
    if config["env"] == "databricks":
        spark.sql(f"CREATE VOLUME IF NOT EXISTS {config['catalog']}.{config['schemas']['gold']}.{VOLUME}")
    out, exported = export_dir(config), {}
    for name in APP_TABLES:
        try:
            df = read_table(spark, table_target(config, "gold", name))
            df.schema  # resolve now: Spark Connect would fail only at the write (D-48)
        except AnalysisException:
            continue
        # One file per table: the tables are small (accident_facts is ~32k rows), and one file
        # is simplest to download and load.
        df.coalesce(1).write.mode("overwrite").parquet(f"{out}/{name}")
        exported[name] = df.count()
    return {"dir": out, "tables": exported}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export gold tables as Parquet for the app.")
    parser.add_argument("--conf", required=True, help="conf/local.yaml or conf/databricks.yaml")
    args = parser.parse_args(argv)
    config = load_config(args.conf)
    print(json.dumps(export_gold(get_spark(config["env"]), config), indent=1))


if __name__ == "__main__":
    main()
