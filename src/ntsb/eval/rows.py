"""Eval rows: one row per sampled aircraft with its prediction next to its label (D-14, D-15, D-49).

    silver.extractions (latest answer)  ->  predictions  \
    silver.flight_phase, events, aircraft, findings_normalized  ->  labels   >  eval rows
    silver.extraction_sample, narratives  ->  weight and slices          /

For learning: a prediction and a label meet only through the keys `(ev_id, Aircraft_Key)`
(event-level weather through `ev_id`, D-07). Nothing here goes to the model; this is grading
after the fact. Each field has a *scope*, the rows where a label exists to grade against:
- phase: the NTSB phase is known (not null, not `unknown`);
- weather: the NTSB recorded `vmc` or `imc` (`unknown` and null are not an answer key, D-42);
- engine count: `num_eng` is recorded;
- categories: the aircraft has at least one NTSB finding (an aircraft with none has no answer
  key; it is excluded, not counted as a miss);
- cause vs factor: the aircraft has at least one finding with a recorded role (2008-2020, D-41).
A model answer of `unknown` or null inside a scope counts as an abstention: wrong for accuracy,
and reported separately as lower coverage.
"""

from __future__ import annotations

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from ntsb.llm.inputs import KEYS


def _sorted_set(col: Column) -> Column:
    return F.array_sort(F.array_distinct(col))


def label_sets(findings: DataFrame) -> DataFrame:
    """Per aircraft: the NTSB rollup categories, and those coded as cause / as factor."""
    return findings.groupBy(*KEYS).agg(
        _sorted_set(F.collect_list("rollup")).alias("label_categories"),
        _sorted_set(F.collect_list(F.when(F.col("role") == "cause", F.col("rollup")))).alias("label_causes"),
        _sorted_set(F.collect_list(F.when(F.col("role") == "factor", F.col("rollup")))).alias("label_factors"),
        (F.count("role") > 0).alias("has_role"),
    )


def eval_rows(predictions: DataFrame, sample: DataFrame, narratives: DataFrame, flight_phase: DataFrame,
              events: DataFrame, aircraft: DataFrame, findings: DataFrame) -> DataFrame:
    """One row per sampled aircraft with a prediction: labels, predictions, scopes, slices."""
    p = predictions.select(
        *KEYS,
        F.col("phase_of_flight").alias("pred_phase"),
        F.col("weather_condition").alias("pred_weather"),
        F.col("engine_count").alias("pred_engines"),
        F.col("confidence"),
        _sorted_set(F.transform("contributing_factors", lambda f: f["category"])).alias("pred_categories"),
        _sorted_set(F.transform(F.filter("contributing_factors", lambda f: f["role"] == "cause"),
                                lambda f: f["category"])).alias("pred_causes"),
        _sorted_set(F.transform(F.filter("contributing_factors", lambda f: f["role"] == "factor"),
                                lambda f: f["category"])).alias("pred_factors"),
        F.col("contributing_factors"),
    )
    n = narratives.select(*KEYS, "narr_source", "leak_flag", "narr_factual")
    rows = (sample.select(*KEYS, "sample_weight")
            .join(p, KEYS)  # sampled aircraft that have an answer
            .join(n, KEYS)
            .join(flight_phase.select(*KEYS, F.col("phase").alias("label_phase")), KEYS, "left")
            .join(events.select("ev_id", "ev_year", F.col("weather").alias("label_weather")), "ev_id", "left")
            .join(aircraft.select(*KEYS, F.col("num_eng").alias("label_engines")), KEYS, "left")
            .join(label_sets(findings), KEYS, "left"))
    empty = F.array().cast("array<string>")
    rows = (rows
            .withColumn("has_role", F.coalesce("has_role", F.lit(False)))
            .withColumn("has_findings", F.col("label_categories").isNotNull())
            .withColumn("label_categories", F.coalesce("label_categories", empty))
            .withColumn("label_causes", F.coalesce("label_causes", empty))
            .withColumn("label_factors", F.coalesce("label_factors", empty))
            # Evidence check: is each quoted piece of evidence word-for-word in the narrative?
            # Written in SQL because the Python F.instr takes only a fixed string to search for;
            # the SQL instr takes a column, here each factor's own quote.
            .withColumn("contributing_factors", F.expr(
                "transform(contributing_factors, f -> named_struct('category', f.category, 'role', f.role, "
                "'evidence', f.evidence, 'verbatim', instr(narr_factual, f.evidence) > 0))"))
            .withColumn("phase_scope", F.col("label_phase").isNotNull() & (F.col("label_phase") != "unknown"))
            .withColumn("weather_scope", F.col("label_weather").isin("vmc", "imc"))
            .withColumn("engines_scope", F.col("label_engines").isNotNull())
            .withColumn("categories_scope", F.col("has_findings"))
            .withColumn("role_scope", F.col("has_role")))
    return rows.drop("narr_factual")
