import json
import os
from pathlib import Path

import pytest

# pyspark.testing imports pandas-on-Spark, which warns unless this is set before Spark starts.
os.environ.setdefault("PYARROW_IGNORE_TIMEZONE", "1")

FIXTURES = Path(__file__).parent / "fixtures"


def load_avall_fixture(table: str) -> dict[str, list]:
    """Real avall.mdb rows for the events in fixtures/avall/_picks.json, in read_mdb's shape."""
    return json.loads((FIXTURES / "avall" / f"{table}.json").read_text())


@pytest.fixture(scope="session")
def spark(tmp_path_factory):
    """Local SparkSession with Delta, shared by the whole test run."""
    from delta import configure_spark_with_delta_pip
    from pyspark.sql import SparkSession

    builder = (
        SparkSession.builder.master("local[1]")
        .appName("ntsb-tests")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        # Default is 200 shuffle tasks; on fixture-sized data that is pure overhead.
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.sql.session.timeZone", "UTC")
        # Tables written by name (saveAsTable) go here, not into ./spark-warehouse in the repo.
        .config("spark.sql.warehouse.dir", str(tmp_path_factory.mktemp("warehouse")))
        .config("spark.ui.enabled", "false")
        # One session serves the whole run, and Delta keeps every table's log metadata it has
        # seen. At the default 1 GB heap the suite (219 tests by Dec 2026) ran out partway
        # through: the JVM spent its time in garbage collection, a test stalled for hours, then
        # the JVM died and every later test failed with "Connection refused".
        .config("spark.driver.memory", "4g")
    )
    session = configure_spark_with_delta_pip(builder).getOrCreate()
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()
