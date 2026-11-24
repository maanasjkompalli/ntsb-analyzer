"""Cleaning steps shared by silver tables (D-39): trim text, parse dates, check keys.

Each check raises instead of silently fixing data: a malformed date or a duplicate key in a new
NTSB snapshot means something changed upstream, and failing the job keeps it out of gold.
"""

from __future__ import annotations

import operator
from collections.abc import Sequence
from functools import reduce

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T

ACCESS_DATETIME = "yyyy-MM-dd HH:mm:ss"  # how access-parser renders Access dates (D-33)

# How many example values a failed check puts in its error message. Detecting a problem needs
# only one bad row; the examples are evidence for whoever reads the error. `collect()` brings
# rows from the executors into the driver's memory, so the examples are capped: a broken
# snapshot could otherwise ship thousands of values to the driver and into one unreadable
# message. With `distinct()` Spark still scans every row (it must, to know values are
# distinct), so the cap bounds what reaches the driver; without it, `limit` can also let Spark
# stop early. Five is enough to see the pattern.
EXAMPLES = 5


def clean_strings(df: DataFrame) -> DataFrame:
    """Trim leading/trailing whitespace from every string column and turn blanks into null.
    `\\s` rather than `trim`, which strips only spaces (D-38)."""
    def clean(name: str):
        trimmed = F.regexp_replace(F.col(name), r"^\s+|\s+$", "")
        return F.when(trimmed != "", trimmed).alias(name)

    return df.select([
        clean(f.name) if isinstance(f.dataType, T.StringType) else F.col(f.name)
        for f in df.schema.fields
    ])


def parse_datetimes(df: DataFrame, table: str, dates: Sequence[str] = (),
                    timestamps: Sequence[str] = ()) -> DataFrame:
    """Parse Access date text into DateType (`dates`) or TimestampNTZType (`timestamps`).
    Raises if any non-null value doesn't match `ACCESS_DATETIME`, rather than nulling it.

    Timestamps are TimestampNTZ ("no time zone"): Access stores wall-clock times with no zone.
    A plain TimestampType is an instant, so Spark would attach the session zone when parsing and
    readers in another zone would see shifted times (18:05:31 read back as 14:05:31 in EDT).
    Parsing and then casting to timestamp_ntz in the same session keeps the wall clock as written,
    whatever the session zone is."""
    parsed = {c: F.try_to_timestamp(F.col(c), F.lit(ACCESS_DATETIME)) for c in [*dates, *timestamps]}
    if not parsed:
        return df
    failures = df.agg(*[
        F.sum((F.col(c).isNotNull() & p.isNull()).cast("long")).alias(c) for c, p in parsed.items()
    ]).first().asDict()
    bad = {c: n for c, n in failures.items() if n}
    if bad:
        examples = {c: [r[0] for r in df.where(F.col(c).isNotNull() & parsed[c].isNull())
                        .select(c).distinct().limit(EXAMPLES).collect()] for c in bad}
        raise ValueError(f"{table}: unparseable dates (expected {ACCESS_DATETIME}): {bad}, e.g. {examples}")
    return df.withColumns({
        c: F.to_date(parsed[c]) if c in dates else parsed[c].cast("timestamp_ntz") for c in parsed
    })


def check_unique(df: DataFrame, table: str, keys: Sequence[str]) -> None:
    """Raise if any key column is null or any key appears more than once (D-07 join grain)."""
    # "Any key column is null" for any number of keys: reduce(operator.or_, [a, b, c]) folds the
    # list pairwise into a | b | c (Spark OR); a single key needs no special case.
    null_keys = df.where(reduce(operator.or_, [F.col(k).isNull() for k in keys])).count()
    if null_keys:
        raise ValueError(f"{table}: {null_keys} rows with a null key in {list(keys)}")
    dups = df.groupBy(*keys).count().where(F.col("count") > 1)
    examples = dups.limit(EXAMPLES).collect()
    if examples:
        raise ValueError(f"{table}: duplicate keys {list(keys)}, e.g. {[tuple(r)[:-1] for r in examples]}")
