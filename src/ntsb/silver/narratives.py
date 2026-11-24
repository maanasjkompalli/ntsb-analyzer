"""Silver narratives: one factual text per aircraft for extraction (D-10, D-38).

`narr_factual` is `narr_accp` (the factual narrative). Only when `narr_accp` is empty does it fall
back to `narr_accf`: in those rows `narr_accf` is a short factual summary, but when `narr_accp` has
text, `narr_accf` is the NTSB's analysis section, which is close to the answer key. `narr_cause`
is kept for the Q&A app and never becomes `narr_factual`.

`leak_phrases` lists which `LEAK_PATTERNS` match `narr_factual`, and `leak_flag` is true when any
does (D-11, D-40).

Why the eval needs both views (with and without flagged rows): some factual narratives quote the
answer ("The NTSB determined the probable cause was..."). On those rows the model can copy the
conclusion instead of inferring it, which pushes scores up. Scoring all rows shows performance on
the data as it is; scoring only `leak_flag = false` rows shows how well the model ACTUALLY reads
raw facts. If the two numbers are close, leakage isn't driving the result; if the all-rows score
is clearly higher, the excluded-rows score is the honest one to report.
"""

from __future__ import annotations

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from ntsb.silver.clean import EXAMPLES

ACCP, ACCF = "accp", "accf"
COLUMNS = ["ev_id", "Aircraft_Key", "narr_factual", "narr_source", "leak_flag", "leak_phrases",
           "narr_accp", "narr_accf", "narr_cause"]

# Probable-cause or findings language inside the factual text (D-40). Chosen by reading matches
# on the full data; recall over precision, since a missed leak inflates eval scores while a false
# flag only drops a row from the "flagged excluded" variant. Generic words ("failure to",
# "improper", "inadequate", "findings") are left out: in factual text they mostly describe facts
# ("improperly installed", "failure to comply with the bulletin", "autopsy findings").
LEAK_PATTERNS = {
    # "The NTSB determined the probable cause...", often of an earlier accident, sometimes this one.
    "probable_cause": r"(?i)probable\s+cause",
    "ntsb_determined": r"(?i)(ntsb|national\s+transportation\s+safety\s+board|safety\s+board)\s+determine[sd]",
    # Often a pilot's own opinion ("he believed the cause of the accident was...").
    "cause_of_accident": r"(?i)cause\s+of\s+(the|this)\s+(accident|incident)",
    "caused_accident": r"(?i)caused\s+(the|this)\s+(accident|incident)",
    # Mostly boilerplate ("no mechanical failures ... that contributed to the accident"); kept for
    # recall and named separately so the eval can slice it out.
    "contributed_to_accident": r"(?i)contribut(ed|ing)\s+to\s+(the|this)\s+(accident|incident)|contributing\s+factors?",
    # NTSB analysis wording: "The circumstances are consistent with the pilot's failure to...".
    "consistent_with_failure": (r"(?i)consistent\s+with\s+(the\s+)?(pilot|crew|mechanic|flight\s+instructor)\S*"
                                r"\s+(failure|inadequate|improper|loss\s+of\s+control)"),
}


def leak_phrases(col: str) -> Column:
    """Names of the `LEAK_PATTERNS` that match `col`, in pattern order; [] for null text."""
    matches = F.array(*[F.when(F.col(col).rlike(rx), F.lit(name)) for name, rx in LEAK_PATTERNS.items()])
    return F.filter(matches, lambda m: m.isNotNull())


def has_text(col: str) -> Column:
    """Non-null with at least one non-whitespace character. (Spark's `trim` strips only spaces,
    so a newline-only value would pass a `trim(c) != ''` test.)"""
    return F.coalesce(F.col(col).rlike(r"\S"), F.lit(False))


def silver_narratives(bronze: DataFrame) -> DataFrame:
    """Pick the factual text for each row, flag leak language in it, and check the D-38 rule
    before returning."""
    source = F.when(has_text("narr_accp"), F.lit(ACCP)).when(has_text("narr_accf"), F.lit(ACCF))
    factual = F.when(source == ACCP, F.col("narr_accp")).when(source == ACCF, F.col("narr_accf"))
    df = (bronze.withColumn("narr_source", source).withColumn("narr_factual", factual)
          .withColumn("leak_phrases", leak_phrases("narr_factual"))
          .withColumn("leak_flag", F.size("leak_phrases") > 0)
          .select(COLUMNS))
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
    rows = bad.select("ev_id", "Aircraft_Key", "narr_source").limit(EXAMPLES).collect()
    if rows:
        raise ValueError(f"narr_factual breaks D-38 (accf only when accp is empty): {rows}")
