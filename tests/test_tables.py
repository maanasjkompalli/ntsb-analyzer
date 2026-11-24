"""read_table / overwrite_table / append_table, for both kinds of target."""

import uuid

import pytest
from pyspark.testing import assertDataFrameEqual

from ntsb.tables import append_table, is_path, overwrite_table, read_table


def test_is_path():
    assert is_path("./data/ntsb/silver/events") and is_path("/tmp/x")
    assert not is_path("ntsb.silver.events")


@pytest.fixture(params=["path", "name"])
def target(request, tmp_path):
    """A Delta path, or a table name in the test session's warehouse (D-29 conftest)."""
    return str(tmp_path / "t") if request.param == "path" else f"default.t_{uuid.uuid4().hex[:8]}"


def test_overwrite_replaces_rows_and_schema(spark, target):
    overwrite_table(spark.createDataFrame([(1, "a")], "id long, v string"), target)
    new = spark.createDataFrame([(2, 3.5)], "id long, w double")
    overwrite_table(new, target)
    assertDataFrameEqual(read_table(spark, target), new)


def test_append_creates_then_adds(spark, target):
    append_table(spark.createDataFrame([(1,)], "id long"), target)
    append_table(spark.createDataFrame([(2,)], "id long"), target)
    assert sorted(r.id for r in read_table(spark, target).collect()) == [1, 2]
