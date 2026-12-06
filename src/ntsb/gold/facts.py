"""Gold tables for the app: one fact row per aircraft, and pre-counted causes (D-18, D-20, D-51).

    silver.events, aircraft, flight_phase, findings_normalized, narratives (+ extractions)
        -> gold.accident_facts   one row per aircraft: what happened, NTSB causes, model answers
        -> gold.cause_stats      aircraft counts by phase x engines x category x weather x cause

For learning, what makes these gold rather than silver:
- Shaped for one consumer. Silver mirrors the source (one table per NTSB table, every column);
  gold is shaped for the app's questions: one wide row per aircraft with only the columns it
  shows, and counts already grouped by the filters it offers.
- Grain stated and kept. `accident_facts` is one row per aircraft (D-07), the same count as
  `silver.aircraft`, checked before writing. `cause_stats` counts aircraft, not findings: an
  aircraft with three weather findings counts once under weather.
- Labels only, for the numbers. Rankings come from the NTSB's coding (D-41). The model's answers
  are carried for the sampled aircraft (`pred_*`) for display, never counted.
"""

from __future__ import annotations

from pyspark.errors import AnalysisException
from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F

from ntsb.eval.rows import label_sets
from ntsb.llm.extract import latest_answers
from ntsb.llm.inputs import KEYS
from ntsb.tables import read_table

# The NTSB's CAROL report for a case, verified 2026-12-02 on ERA25LA088 (ev_id 20250102199500,
# case 199500). Case numbers appear only in all-digit ev_ids (Oct 2016 on: YYYYMMDD + 6-digit
# case); older ev_ids ("20080117X00068") carry none, and neither the legacy brief page nor the
# docket search resolves them, so their report_url is null (D-51).
REPORT_PDF = "https://data.ntsb.gov/carol-repgen/api/Aviation/ReportMain/GenerateNewestReport/{case}/pdf"
CAROL_SEARCH = "https://data.ntsb.gov/carol-main-public/basic-search"
NONE = "none"  # group value for a missing label, so pandas group-bys keep the rows
PRED_COLUMNS = {"pred_phase": "string", "pred_weather": "string", "pred_engines": "long",
                "pred_categories": "array<string>", "pred_model": "string", "pred_prompt_version": "string"}


def report_url(ev_id: str = "ev_id") -> Column:
    prefix, suffix = REPORT_PDF.split("{case}")
    return F.when(F.col(ev_id).rlike(r"^\d{14}$"),
                  F.concat(F.lit(prefix), F.substring(ev_id, 9, 6), F.lit(suffix)))


def engine_group(num_eng: str = "num_eng") -> Column:
    """Engine count as a filter value: 0, 1, 2, 3+ or unknown."""
    n = F.col(num_eng)
    return (F.when(n.isNull(), F.lit("unknown")).when(n >= 3, F.lit("3+")).otherwise(n.cast("string")))


def accident_facts(events: DataFrame, aircraft: DataFrame, flight_phase: DataFrame, findings: DataFrame,
                   narratives: DataFrame, predictions: DataFrame | None) -> DataFrame:
    """One row per silver aircraft."""
    e = events.select("ev_id", "ntsb_no", "ev_date", "ev_year", "ev_city", "ev_state", "ev_country",
                      "ev_highest_injury", "inj_tot_f", "light_cond", "weather")
    a = aircraft.select(*KEYS, "acft_make", "acft_model", "acft_category", "num_eng", "damage", "far_part",
                        engine_group().alias("engines"))
    empty = F.array().cast("array<string>")
    facts = (a.join(e, "ev_id", "left")
             .join(flight_phase.select(*KEYS, "phase"), KEYS, "left")
             .join(label_sets(findings), KEYS, "left")
             # Probable cause: shown in the app as context for a cited report, never sent to the
             # model (D-10).
             .join(narratives.select(*KEYS, "narr_cause"), KEYS, "left")
             .withColumn("has_findings", F.col("label_categories").isNotNull())
             .withColumn("categories", F.coalesce("label_categories", empty))
             .withColumn("causes", F.coalesce("label_causes", empty))
             .withColumn("factors", F.coalesce("label_factors", empty))
             .withColumn("has_role", F.coalesce("has_role", F.lit(False)))
             .drop("label_categories", "label_causes", "label_factors")
             .withColumn("report_url", report_url()))
    if predictions is not None:
        p = predictions.select(
            *KEYS, F.col("phase_of_flight").alias("pred_phase"), F.col("weather_condition").alias("pred_weather"),
            F.col("engine_count").alias("pred_engines"),
            F.array_sort(F.array_distinct(F.transform("contributing_factors", lambda f: f["category"])))
            .alias("pred_categories"),
            F.col("model").alias("pred_model"), F.col("prompt_version").alias("pred_prompt_version"))
        facts = facts.join(p, KEYS, "left")
    else:  # before the first extraction: same columns, all null, so the app's schema never changes
        for name, kind in PRED_COLUMNS.items():
            facts = facts.withColumn(name, F.lit(None).cast(kind))
    return facts.withColumn("has_prediction", F.col("pred_phase").isNotNull())


def cause_stats(facts: DataFrame) -> DataFrame:
    """Aircraft counts per group and cause category, for each way of counting a cause.

    `basis`: `any` counts every NTSB finding (all years); `cause` and `factor` count findings by
    their recorded role, which exists only for 2008-2020 (D-41). `aircraft` is the number of
    distinct aircraft with that category; `fatal_aircraft` those with at least one fatality.
    """
    groups = [F.coalesce(F.col("phase"), F.lit(NONE)).alias("phase"), F.col("engines"),
              F.coalesce(F.col("acft_category"), F.lit(NONE)).alias("acft_category"),
              F.coalesce(F.col("weather"), F.lit(NONE)).alias("weather")]
    parts = []
    for basis, col in [("any", "categories"), ("cause", "causes"), ("factor", "factors")]:
        parts.append(facts.select(*KEYS, *groups, (F.coalesce("inj_tot_f", F.lit(0)) > 0).alias("fatal"),
                                  F.lit(basis).alias("basis"), F.explode(col).alias("category")))
    exploded = parts[0].unionByName(parts[1]).unionByName(parts[2])
    return (exploded.groupBy("basis", "phase", "engines", "acft_category", "weather", "category")
            .agg(F.count("*").alias("aircraft"), F.count_if("fatal").alias("fatal_aircraft")))


def read_predictions(spark: SparkSession, target: str, model: str, prompt_version: str) -> DataFrame | None:
    """Latest answers if extraction has run; None before the first extraction."""
    try:
        extractions = read_table(spark, target)
        extractions.schema  # resolve now: Spark Connect would fail only at the first action (D-48)
    except AnalysisException:
        return None
    return latest_answers(extractions, model, prompt_version)
