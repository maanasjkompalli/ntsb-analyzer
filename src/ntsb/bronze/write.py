"""Write one Access table to bronze Delta, unchanged plus ingest metadata (D-06, D-33).

Input is the `{column: [values]}` shape `read_mdb` yields. access-parser decodes every NTSB
column to str, int, float or bool (dates arrive as text such as "2008-01-10 00:00:00"; silver
parses them), so bronze builds an explicit schema from the values instead of letting Spark
infer it: inference fails on all-null columns and empty tables.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import types as T

INGEST_TS = "_ingest_ts"
SOURCE_FILE = "_source_file"

_SPARK_TYPES: dict[type, T.DataType] = {
    str: T.StringType(),
    int: T.LongType(),
    float: T.DoubleType(),
    bool: T.BooleanType(),
}
# Characters Delta rejects in column names without column mapping.
_INVALID_NAME_CHARS = re.compile(r"[ ,;{}()\n\t=]")


def bronze_column_name(name: str) -> str:
    """Access column name made Delta-safe: invalid characters (only spaces occur in avall.mdb,
    in the data dictionary table) become underscores. Other names pass through unchanged."""
    return _INVALID_NAME_CHARS.sub("_", name)


def spark_type(table: str, column: str, values: list[Any]) -> T.DataType:
    """Spark type for one column from its non-null Python values.

    All-null (or empty) -> string. int mixed with float -> double. Any other mix raises, since
    access-parser decodes each Access column to a single type.
    """
    kinds = {type(v) for v in values if v is not None}  # exact types: bool is not int here
    if not kinds:
        return T.StringType()
    if kinds == {int, float}:
        return T.DoubleType()
    unknown = kinds - _SPARK_TYPES.keys()
    if len(kinds) > 1 or unknown:
        names = sorted(k.__name__ for k in kinds)
        raise TypeError(f"{table}.{column}: unsupported or mixed value types {names}")
    return _SPARK_TYPES[kinds.pop()]


def bronze_schema(table: str, columns: dict[str, list[Any]]) -> T.StructType:
    """Schema for the source columns. A renamed column keeps its Access name in metadata.

    Renaming can collide ("a b" and "a_b" both become "a_b"), which would give Spark two
    columns with one name; that raises here, naming both source columns.
    """
    fields = []
    source_by_delta_name: dict[str, str] = {}
    for name, values in columns.items():
        delta_name = bronze_column_name(name)
        if delta_name in source_by_delta_name:
            other = source_by_delta_name[delta_name]
            raise ValueError(f"{table}: columns {other!r} and {name!r} both map to {delta_name!r}")
        source_by_delta_name[delta_name] = name
        metadata = {"source_name": name} if delta_name != name else {}
        fields.append(T.StructField(delta_name, spark_type(table, name, values), True, metadata))
    return T.StructType(fields)


def to_bronze_df(
    spark: SparkSession,
    table: str,
    columns: dict[str, list[Any]],
    source_file: str,
    ingest_ts: datetime,
) -> DataFrame:
    """The table as a DataFrame with its values unchanged, plus `_ingest_ts` (one value per run,
    so every table from one ingest shares it) and `_source_file` (the landed zip, D-31)."""
    for reserved in (INGEST_TS, SOURCE_FILE):
        if reserved in columns:
            raise ValueError(f"{table}: source column {reserved!r} collides with bronze metadata")
    schema = bronze_schema(table, columns)
    schema = schema.add(INGEST_TS, T.TimestampType(), False).add(SOURCE_FILE, T.StringType(), False)
    rows = [(*values, ingest_ts, source_file) for values in zip(*columns.values())]
    return spark.createDataFrame(rows, schema)


def write_bronze(df: DataFrame, target: str) -> None:
    """Overwrite the bronze table with this snapshot.

    avall.zip is a full snapshot each month, not a set of changes, so each table is replaced
    whole; re-running on the same file gives the same table. History is kept by the landed zips
    (D-31) and Delta's version history. The schema is replaced too, so a column the NTSB adds or
    drops goes through. `target` is a filesystem path (contains "/", local runs) or a table
    name (Unity Catalog on Databricks, e.g. `ntsb.bronze.events`).
    """
    writer = df.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
    if "/" in target:
        writer.save(target)
    else:
        writer.saveAsTable(target)
