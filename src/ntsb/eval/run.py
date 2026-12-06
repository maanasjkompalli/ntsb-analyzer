"""Eval job: grade the latest extractions against the NTSB labels; write gold.eval_* (D-49, D-50).

    silver.extractions (latest answer per row)  +  silver labels  ->  gold.eval_rows
                                                                       gold.eval_metrics
                                                                       gold.eval_confusion_phase
                                                                       gold.eval_disagreements

No API calls: grading is joins and arithmetic, so it is free and rebuilt whole on every run
(overwrite), like silver. The tables carry `model` and `prompt_version`, the run they grade.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from ntsb.config import Config, load_config, table_target
from ntsb.eval.metrics import all_metrics, confusion, disagreements, headline
from ntsb.eval.rows import eval_rows
from ntsb.llm.extract import latest_answers
from ntsb.llm.inputs import KEYS
from ntsb.llm.providers.anthropic import MODEL
from ntsb.llm.prompts.v1 import PROMPT_VERSION
from ntsb.spark import get_spark
from ntsb.tables import overwrite_table, read_table

SILVER_INPUTS = ["extractions", "extraction_sample", "narratives", "flight_phase", "events", "aircraft",
                 "findings_normalized"]


def to_spark(spark: SparkSession, df: pd.DataFrame, schema: str) -> DataFrame:
    """A small pandas table as a Spark DataFrame, with missing values as null (not NaN)."""
    records = df.astype(object).where(df.notna(), None).itertuples(index=False, name=None)
    return spark.createDataFrame(list(records), schema)


def run_eval(spark: SparkSession, config: Config, model: str = MODEL, prompt_version: str = PROMPT_VERSION) -> dict:
    """Build every eval table for one model and prompt version; return the headline numbers."""
    if config["env"] == "databricks":
        spark.sql(f"CREATE SCHEMA IF NOT EXISTS {config['catalog']}.{config['schemas']['gold']}")
    s = {t: read_table(spark, table_target(config, "silver", t)) for t in SILVER_INPUTS}
    predictions = latest_answers(s["extractions"], model, prompt_version)
    def tag(df: DataFrame) -> DataFrame:  # which run these numbers grade
        return df.withColumn("model", F.lit(model)).withColumn("prompt_version", F.lit(prompt_version))

    # Write the eval rows once and read them back, then use the stored table for everything else.
    # For learning: a DataFrame is a lazy plan, recomputed on every use. This one is 7 joins plus
    # array transforms; used three times (pandas, the write, the disagreements join) it was
    # computed three times, and nesting it in another join made the optimizer stall in the local
    # test session. Reading the written table back gives a plan of one scan.
    rows_target = table_target(config, "gold", "eval_rows")
    overwrite_table(tag(eval_rows(predictions, s["extraction_sample"], s["narratives"], s["flight_phase"],
                                  s["events"], s["aircraft"], s["findings_normalized"])), rows_target)
    rows = read_table(spark, rows_target)
    pdf = rows.toPandas()
    if pdf.empty:
        raise ValueError(f"no extractions to grade for {model} / {prompt_version}")

    metrics = all_metrics(pdf)
    cells = confusion(pdf)
    picked = disagreements(pdf)[[*KEYS, "kind"]]

    gold = {
        "eval_metrics": tag(to_spark(spark, metrics, "slice string, field string, class string, metric string, "
                                                     "value double, support long")),
        "eval_confusion_phase": tag(to_spark(spark, cells, "label_phase string, pred_phase string, rows long, "
                                                           "weighted double")),
        # With the narrative, so the review (D-16) can read the text behind each disagreement.
        "eval_disagreements": (to_spark(spark, picked, "ev_id string, Aircraft_Key long, kind string")
                               .join(rows, KEYS)  # already tagged with model and prompt_version
                               .join(s["narratives"].select(*KEYS, "narr_factual"), KEYS)),
    }
    for name, df in gold.items():
        overwrite_table(df, table_target(config, "gold", name))
    return {"model": model, "prompt_version": prompt_version, "rows": len(pdf),
            "disagreements": len(picked), "headline": headline(metrics)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Grade extractions against the NTSB labels.")
    parser.add_argument("--conf", required=True, help="conf/local.yaml or conf/databricks.yaml")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--prompt-version", default=PROMPT_VERSION)
    args = parser.parse_args(argv)
    config = load_config(args.conf)
    print(json.dumps(run_eval(get_spark(config["env"]), config, args.model, args.prompt_version), indent=1))


if __name__ == "__main__":
    main()
