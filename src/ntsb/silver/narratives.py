"""Silver narratives: one factual text per aircraft for extraction (D-10, D-38).

`narr_factual` is `narr_accp` (the factual narrative). Only when `narr_accp` is empty does it fall
back to `narr_accf`: in those rows `narr_accf` is a short factual summary, but when `narr_accp` has
text, `narr_accf` is the NTSB's analysis section, which is close to the answer key. `narr_cause`
is kept for the Q&A app and never becomes `narr_factual`.
"""

from __future__ import annotations

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

ACCP, ACCF = "accp", "accf"
COLUMNS = ["ev_id", "Aircraft_Key", "narr_factual", "narr_source", "narr_accp", "narr_accf", "narr_cause"]


def has_text(col: str) -> Column:
    """Non-null with at least one non-whitespace character. (Spark's `trim` strips only spaces,
    so a newline-only value would pass a `trim(c) != ''` test.)"""
    return F.coalesce(F.col(col).rlike(r"\S"), F.lit(False))


def silver_narratives(bronze: DataFrame) -> DataFrame:
    """Pick the factual text for each row and check the D-38 rule before returning."""
    source = F.when(has_text("narr_accp"), F.lit(ACCP)).when(has_text("narr_accf"), F.lit(ACCF))
    factual = F.when(source == ACCP, F.col("narr_accp")).when(source == ACCF, F.col("narr_accf"))
    df = bronze.withColumn("narr_source", source).withColumn("narr_factual", factual).select(COLUMNS)
    check_factual_source(df)
    return df


def check_factual_source(df: DataFrame) -> None:
    """Raise if any row breaks D-38: `narr_accf` used while `narr_accp` has text, or
    `narr_factual` not equal to the column `narr_source` names."""
    bad = df.where(
        ((F.col("narr_source") == ACCF) & has_text("narr_accp"))
        | ((F.col("narr_source") == ACCP) & ~F.col("narr_factual").eqNullSafe(F.col("narr_accp")))
        | ((F.col("narr_source") == ACCF) & ~F.col("narr_factual").eqNullSafe(F.col("narr_accf")))
        | (F.col("narr_source").isNull() & F.col("narr_factual").isNotNull())
    )
    rows = bad.select("ev_id", "Aircraft_Key", "narr_source").limit(5).collect()
    if rows:
        raise ValueError(f"narr_factual breaks D-38 (accf only when accp is empty): {rows}")
