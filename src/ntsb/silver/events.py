"""Silver events and aircraft: bronze rows, cleaned and typed, one row per key (D-07, D-39).

    silver.events    one row per ev_id, ev_year >= min_year
    silver.aircraft  one row per (ev_id, Aircraft_Key), only for events in silver.events

Columns stay as in bronze (codes are decoded later, in their own steps); text is trimmed with
blanks as null, and Access date text becomes dates and timestamps. Events also get `weather`,
the label the extraction model chooses from (D-42).
"""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from ntsb.silver.clean import EXAMPLES, check_unique, clean_strings, parse_datetimes

EVENT_KEY = ["ev_id"]
AIRCRAFT_KEY = ["ev_id", "Aircraft_Key"]

# Basic weather condition (`wx_cond_basic`) -> label (D-42). For learning, two kinds of "don't
# know" are kept apart:
#   'Unk' -> "unknown"  the investigator recorded that conditions were unknown (a real label;
#                       320 events, 10-40 a year)
#   null  -> null       nothing was recorded (a missing label; 5,397 events, rising from 98 in
#                       2008 to about 460 a year now)
# The eval scores weather only where the NTSB says vmc or imc; neither kind of unknown is ground
# truth to grade the model against.
WEATHER = {"VMC": "vmc", "IMC": "imc", "Unk": "unknown"}


def weather_label(col: str) -> F.Column:
    """`WEATHER` label for `col`; null for null or for a value outside `WEATHER`."""
    expr = None
    for source, label in WEATHER.items():
        cond = F.col(col) == source
        expr = F.when(cond, F.lit(label)) if expr is None else expr.when(cond, F.lit(label))
    return expr


def silver_events(bronze: DataFrame, min_year: int) -> DataFrame:
    """`ev_date` (always midnight in the source) becomes a date, `lchg_date` a timestamp.
    `ntsb_notf_date` is parsed too, though it is null in every row today. Raises on a
    `wx_cond_basic` value outside `WEATHER`, a small closed set."""
    df = clean_strings(bronze).where(F.col("ev_year") >= min_year)
    df = parse_datetimes(df, "events", dates=["ev_date", "ntsb_notf_date"], timestamps=["lchg_date"])
    df = df.withColumn("weather", weather_label("wx_cond_basic"))
    bad = [r[0] for r in df.where(F.col("wx_cond_basic").isNotNull() & F.col("weather").isNull())
           .select("wx_cond_basic").distinct().limit(EXAMPLES).collect()]
    if bad:
        raise ValueError(f"events: wx_cond_basic outside {sorted(WEATHER)}: {bad}")
    check_unique(df, "events", EVENT_KEY)
    return df


def silver_aircraft(bronze: DataFrame, events: DataFrame) -> DataFrame:
    """Keeps only aircraft whose event is in `events` (silver), so the year filter applies."""
    df = clean_strings(bronze).join(events.select(*EVENT_KEY), EVENT_KEY, "left_semi")
    df = parse_datetimes(df, "aircraft", dates=["date_last_insp"], timestamps=["lchg_date"])
    check_unique(df, "aircraft", AIRCRAFT_KEY)
    return df
