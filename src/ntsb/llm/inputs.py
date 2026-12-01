"""What extraction may read: a fixed column list over `silver.narratives` (D-10, D-38).

For learning: this is the leakage guard. `silver.narratives` also carries `narr_accf` (the NTSB's
analysis when `narr_accp` has text) and `narr_cause` (the probable cause), and other silver
tables hold the NTSB's coded findings, phase and weather: the labels the eval grades against.
The extraction job starts from `extraction_input`, which keeps only the keys and `narr_factual`,
so nothing else exists in the DataFrame the job turns into prompts. The keys are needed to store
each answer against its row and are never put in the prompt (`prompts.v1.user_message` takes the
narrative text only).
"""

from __future__ import annotations

from pyspark.sql import DataFrame

from ntsb.silver.narratives import has_text

KEYS = ["ev_id", "Aircraft_Key"]
INPUT_COLUMNS = [*KEYS, "narr_factual"]


def extraction_input(narratives: DataFrame) -> DataFrame:
    """The rows extraction reads: `INPUT_COLUMNS` only, and only rows with factual text (the 6
    narratives with neither `narr_accp` nor `narr_accf` have nothing to read)."""
    return narratives.select(*INPUT_COLUMNS).where(has_text("narr_factual"))
