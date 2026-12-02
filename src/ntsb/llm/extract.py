"""Extraction job: sampled narratives -> Claude -> silver.extractions (D-09, D-48).

    silver.extraction_sample (keys)  +  silver.narratives (via extraction_input)
        -> one Claude call per pending row  ->  silver.extractions (appended)

For learning, why the job is shaped this way:
- Idempotent re-runs. Each input row gets `input_hash`, a SHA-256 of the narrative text. A row
  is skipped when `silver.extractions` already holds a successful answer for the same model,
  prompt version and hash. Re-running a finished job calls nothing; a failed row is retried; a
  narrative the NTSB edits gets a new hash and is extracted again. This is what keeps re-runs
  free (each call costs money).
- Append, not overwrite. Every attempt is kept, failures included, so the table is also the run
  history; the eval reads the latest successful answer per row (`latest_answers`).
- Checkpoints. Results are written every `CHUNK` rows, so a crash loses at most one chunk of
  paid work. A setup failure (bad key, unknown model) writes what finished and stops.
- Concurrency on the driver. The sample is small (1,500 rows), so rows are collected to the
  driver and sent from a thread pool: API calls spend their time waiting on the network, which
  threads overlap well. A pandas UDF on the executors is the alternative for the full run, but
  the Message Batches API is the plan there (D-12).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any

from pyspark.errors import AnalysisException
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

from ntsb.config import Config, load_config, table_target
from ntsb.llm.inputs import KEYS, extraction_input
from ntsb.llm.providers.anthropic import ClaudeExtractor, Extraction
from ntsb.spark import get_spark
from ntsb.tables import append_table, read_table

WORKERS = 8  # calls in flight at once; the SDK backs off on 429s
CHUNK = 100  # rows per checkpoint write

# $ per million tokens: input, cache write (5-minute TTL, 1.25x), cache read (0.1x), output.
PRICES = {"claude-haiku-5-5": (0.10, 0.125, 0.01, 0.50)}

FACTOR = T.StructType([T.StructField("category", T.StringType()), T.StructField("role", T.StringType()),
                       T.StructField("evidence", T.StringType())])
SCHEMA = T.StructType([
    T.StructField("ev_id", T.StringType(), False),
    T.StructField("Aircraft_Key", T.LongType(), False),
    T.StructField("model", T.StringType(), False),
    T.StructField("prompt_version", T.StringType(), False),
    T.StructField("input_hash", T.StringType(), False),
    # The answer (llm/schema.py); null when `error` is set.
    T.StructField("phase_of_flight", T.StringType()),
    T.StructField("weather_condition", T.StringType()),
    T.StructField("engine_count", T.LongType()),
    T.StructField("contributing_factors", T.ArrayType(FACTOR)),
    T.StructField("confidence", T.StringType()),
    # Why there is no answer, and what the call cost.
    T.StructField("error", T.StringType()),
    T.StructField("stop_reason", T.StringType()),
    T.StructField("served_model", T.StringType()),
    T.StructField("input_tokens", T.LongType()),
    T.StructField("cache_write_tokens", T.LongType()),
    T.StructField("cache_read_tokens", T.LongType()),
    T.StructField("output_tokens", T.LongType()),
    T.StructField("request_id", T.StringType()),
    T.StructField("extracted_at", T.TimestampType(), False),  # a real instant (UTC), not wall-clock
])
COL = {name: i for i, name in enumerate(SCHEMA.fieldNames())}  # position of each column in a row tuple
TOKENS = ["input_tokens", "cache_write_tokens", "cache_read_tokens", "output_tokens"]


def pending_rows(inputs: DataFrame, sample: DataFrame, done: DataFrame | None,
                 model: str, prompt_version: str) -> DataFrame:
    """Sampled inputs with `input_hash`, minus rows already answered by this model and prompt."""
    rows = (inputs.join(sample.select(*KEYS), KEYS, "left_semi")
            .withColumn("input_hash", F.sha2("narr_factual", 256)))
    if done is not None:
        answered = (done.where(F.col("error").isNull() & (F.col("model") == model)
                               & (F.col("prompt_version") == prompt_version))
                    .select(*KEYS, "input_hash"))
        rows = rows.join(answered, [*KEYS, "input_hash"], "left_anti")
    return rows.orderBy(*KEYS)


def to_row(key: dict[str, Any], model: str, prompt_version: str, result: Extraction,
           at: datetime) -> tuple:
    a = result.answer or {}
    factors = [(f["category"], f["role"], f["evidence"]) for f in a.get("contributing_factors", [])]
    return (key["ev_id"], key["Aircraft_Key"], model, prompt_version, key["input_hash"],
            a.get("phase_of_flight"), a.get("weather_condition"), a.get("engine_count"),
            factors if result.answer is not None else None, a.get("confidence"),
            result.error, result.stop_reason, result.served_model, result.input_tokens,
            result.cache_write_tokens, result.cache_read_tokens, result.output_tokens,
            result.request_id, at)


def estimated_cost(model: str, rows: list[tuple]) -> float | None:
    """Dollars for the calls in `rows`, from their token counts and `PRICES`."""
    if model not in PRICES:
        return None
    totals = [sum(r[COL[c]] or 0 for r in rows) for c in TOKENS]
    return sum(t * p for t, p in zip(totals, PRICES[model])) / 1e6


def run_extraction(spark: SparkSession, config: Config, extractor: Any, limit: int | None = None,
                   workers: int = WORKERS, chunk: int = CHUNK) -> dict:
    """Extract every pending sampled row (at most `limit`); append results; return a summary."""
    target = table_target(config, "silver", "extractions")
    try:
        done = read_table(spark, target)
        # Spark Connect (Databricks) resolves a table only when something needs it, so a missing
        # table would fail later, at collect(). Asking for the schema resolves it here, inside
        # the try. (Classic Spark, used locally, already fails on the read.)
        done.schema
    except AnalysisException:  # first run: nothing answered yet
        done = None
    inputs = extraction_input(read_table(spark, table_target(config, "silver", "narratives")))
    sample = read_table(spark, table_target(config, "silver", "extraction_sample"))
    pending = pending_rows(inputs, sample, done, extractor.model, extractor.prompt_version)
    if limit is not None:
        pending = pending.limit(limit)
    todo = [r.asDict() for r in pending.collect()]

    start = time.monotonic()
    written: list[tuple] = []
    buffer: list[tuple] = []

    def flush() -> None:
        if buffer:
            append_table(spark.createDataFrame(buffer, SCHEMA), target)
            written.extend(buffer)
            buffer.clear()

    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = {pool.submit(extractor.extract, row["narr_factual"]): row for row in todo}
        for future in as_completed(futures):
            result = future.result()  # a setup failure (FATAL) raises here and stops the run
            buffer.append(to_row(futures[future], extractor.model, extractor.prompt_version, result,
                                 datetime.now(timezone.utc)))
            if len(buffer) >= chunk:
                flush()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        flush()  # keep what finished, even when stopping on an error

    errors: dict[str, int] = {}
    for r in written:
        if (error := r[COL["error"]]) is not None:
            kind = error.split(":")[0]
            errors[kind] = errors.get(kind, 0) + 1
    return {
        "model": extractor.model,
        "prompt_version": extractor.prompt_version,
        "pending_before": len(todo),
        "written": len(written),
        "answered": sum(1 for r in written if r[COL["error"]] is None),
        "errors": errors,
        "tokens": {c: sum(r[COL[c]] or 0 for r in written) for c in TOKENS},
        "estimated_cost_usd": round(estimated_cost(extractor.model, written) or 0, 4),
        "seconds": round(time.monotonic() - start, 1),
    }


def latest_answers(extractions: DataFrame, model: str, prompt_version: str) -> DataFrame:
    """The newest successful answer per row for one model and prompt version (what the eval reads)."""
    newest = Window.partitionBy(*KEYS).orderBy(F.col("extracted_at").desc())
    return (extractions.where(F.col("error").isNull() & (F.col("model") == model)
                              & (F.col("prompt_version") == prompt_version))
            .withColumn("_n", F.row_number().over(newest)).where("_n = 1").drop("_n"))


def api_key(config: Config) -> str | None:
    """On Databricks, the key from the secret scope in the config; locally None, so the SDK reads
    ANTHROPIC_API_KEY. The key is never printed or stored."""
    if config["env"] != "databricks":
        return None
    from databricks.sdk.runtime import dbutils  # available inside Databricks jobs only
    return dbutils.secrets.get(config["llm"]["secret_scope"], config["llm"]["secret_key"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Extract the sampled narratives with Claude.")
    parser.add_argument("--conf", required=True, help="conf/local.yaml or conf/databricks.yaml")
    parser.add_argument("--limit", type=lambda v: None if v == "all" else int(v), default=None,
                        help="at most this many rows this run (a paid trial), or 'all'")
    args = parser.parse_args(argv)
    config = load_config(args.conf)
    extractor = ClaudeExtractor(api_key=api_key(config))
    print(json.dumps(run_extraction(get_spark(config["env"]), config, extractor, limit=args.limit), indent=1))


if __name__ == "__main__":
    main()
