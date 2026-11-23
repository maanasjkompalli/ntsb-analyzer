"""Silver events and aircraft: bronze rows, cleaned and typed, one row per key (D-07, D-39).

    silver.events    one row per ev_id, ev_year >= min_year
    silver.aircraft  one row per (ev_id, Aircraft_Key), only for events in silver.events

Columns stay as in bronze (codes are decoded later, in their own steps); text is trimmed with
blanks as null, and Access date text becomes dates and timestamps.
"""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from ntsb.silver.clean import check_unique, clean_strings, parse_datetimes

EVENT_KEY = ["ev_id"]
AIRCRAFT_KEY = ["ev_id", "Aircraft_Key"]


def silver_events(bronze: DataFrame, min_year: int) -> DataFrame:
    """`ev_date` (always midnight in the source) becomes a date, `lchg_date` a timestamp.
    `ntsb_notf_date` is parsed too, though it is null in every row today."""
    df = clean_strings(bronze).where(F.col("ev_year") >= min_year)
    df = parse_datetimes(df, "events", dates=["ev_date", "ntsb_notf_date"], timestamps=["lchg_date"])
    check_unique(df, "events", EVENT_KEY)
    return df


def silver_aircraft(bronze: DataFrame, events: DataFrame) -> DataFrame:
    """Keeps only aircraft whose event is in `events` (silver), so the year filter applies."""
    df = clean_strings(bronze).join(events.select(*EVENT_KEY), EVENT_KEY, "left_semi")
    df = parse_datetimes(df, "aircraft", dates=["date_last_insp"], timestamps=["lchg_date"])
    check_unique(df, "aircraft", AIRCRAFT_KEY)
    return df
