"""The Spark session for an environment."""

from __future__ import annotations

from pyspark.sql import SparkSession


def get_spark(env: str) -> SparkSession:
    """On Databricks, the session serverless provides (Delta is built in, D-27). Locally, a
    session with the Delta extensions, whose jars configure_spark_with_delta_pip fetches."""
    if env == "databricks":
        return SparkSession.builder.getOrCreate()
    from delta import configure_spark_with_delta_pip

    builder = (
        SparkSession.builder.master("local[*]")
        .appName("ntsb")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.sql.session.timeZone", "UTC")
    )
    return configure_spark_with_delta_pip(builder).getOrCreate()
