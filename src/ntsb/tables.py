"""Read and write Delta tables by target, the one place that knows the two kinds of target.

`config.table_target` gives each table a target:
- locally, a filesystem path such as `./data/ntsb/silver/events` (it contains "/"), read and
  written with `load` / `save`;
- on Databricks, a Unity Catalog name such as `ntsb.silver.events` (no "/"), read and written
  with `table` / `saveAsTable`, so the table is registered in the catalog.
Every layer goes through these functions, so code above them never checks which kind it has.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession


def is_path(target: str) -> bool:
    """A filesystem path (local runs) rather than a catalog table name."""
    return "/" in target


def read_table(spark: SparkSession, target: str) -> DataFrame:
    return spark.read.format("delta").load(target) if is_path(target) else spark.read.table(target)


def overwrite_table(df: DataFrame, target: str) -> None:
    """Replace the table's rows and schema (a full snapshot or a rebuild)."""
    _save(df.write.format("delta").mode("overwrite").option("overwriteSchema", "true"), target)


def append_table(df: DataFrame, target: str) -> None:
    """Add rows to the table, creating it on first write (logs)."""
    _save(df.write.format("delta").mode("append"), target)


def _save(writer, target: str) -> None:
    writer.save(target) if is_path(target) else writer.saveAsTable(target)
