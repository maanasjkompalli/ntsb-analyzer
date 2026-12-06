"""Silver -> gold: rebuild gold.accident_facts and gold.cause_stats each run (D-51).

Runs after silver in the monthly pipeline. Like silver it rebuilds whole (overwrite): the inputs
are small and fully rebuilt upstream. Extraction is a separate, paid job; gold carries whatever
answers exist for the current model and prompt version, and null `pred_*` columns before the
first extraction.
"""

from __future__ import annotations

import argparse
import json

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from ntsb.config import Config, load_config, table_target
from ntsb.gold.facts import accident_facts, cause_stats, read_predictions
from ntsb.llm.providers.anthropic import MODEL
from ntsb.llm.prompts.v1 import PROMPT_VERSION
from ntsb.spark import get_spark
from ntsb.tables import overwrite_table, read_table

SILVER_INPUTS = ["events", "aircraft", "flight_phase", "findings_normalized", "narratives"]


def silver_to_gold(spark: SparkSession, config: Config) -> dict:
    if config["env"] == "databricks":
        spark.sql(f"CREATE SCHEMA IF NOT EXISTS {config['catalog']}.{config['schemas']['gold']}")
    s = {t: read_table(spark, table_target(config, "silver", t)) for t in SILVER_INPUTS}
    predictions = read_predictions(spark, table_target(config, "silver", "extractions"), MODEL, PROMPT_VERSION)
    facts = accident_facts(s["events"], s["aircraft"], s["flight_phase"], s["findings_normalized"],
                           s["narratives"], predictions)

    # Grain check before writing: exactly one fact row per silver aircraft (a lookup join that
    # fans out, or an inner join that drops, would change the count).
    expected, actual = s["aircraft"].count(), facts.count()
    if actual != expected:
        raise ValueError(f"gold.accident_facts: {actual} rows, expected {expected} (one per silver aircraft)")

    overwrite_table(facts, table_target(config, "gold", "accident_facts"))
    written = read_table(spark, table_target(config, "gold", "accident_facts"))
    overwrite_table(cause_stats(written), table_target(config, "gold", "cause_stats"))
    stats = read_table(spark, table_target(config, "gold", "cause_stats"))

    counts = written.agg(F.count("*").alias("aircraft"), F.count("report_url").alias("with_report_url"),
                         F.count_if("has_findings").alias("with_findings"),
                         F.count_if("has_prediction").alias("with_prediction")).first().asDict()
    return {"accident_facts": counts, "cause_stats_rows": stats.count()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the gold tables from silver.")
    parser.add_argument("--conf", required=True, help="conf/local.yaml or conf/databricks.yaml")
    args = parser.parse_args(argv)
    config = load_config(args.conf)
    print(json.dumps(silver_to_gold(get_spark(config["env"]), config), indent=1))


if __name__ == "__main__":
    main()
