"""The stratified extraction sample (D-46)."""

import pytest
from pyspark.sql import functions as F

from ntsb.llm.sample import NONE, allocate, build_sample, eligible_rows, stratified_sample

# Shaped like the real cells: one huge, several mid-sized, some smaller than the floor.
SIZES = {("landing", "vmc"): 7916, ("enroute", "vmc"): 3751, ("approach", "imc"): 273,
         ("takeoff", "imc"): 46, ("other", "vmc"): 45, ("uncontrolled_descent", "imc"): 6,
         ("emergency_descent", "imc"): 1}


def test_allocation_sums_exactly_to_the_sample_size():
    assert sum(allocate(SIZES, 1500, 10).values()) == 1500


def test_every_stratum_gets_the_floor_or_all_its_rows():
    alloc = allocate(SIZES, 1500, 10)
    assert alloc[("uncontrolled_descent", "imc")] == 6
    assert alloc[("emergency_descent", "imc")] == 1
    assert all(alloc[s] >= min(10, n) for s, n in SIZES.items())


def test_no_stratum_gets_more_rows_than_it_has():
    alloc = allocate(SIZES, 12000, 10)  # close to the total: proportional shares hit the caps
    assert all(alloc[s] <= n for s, n in SIZES.items())
    assert sum(alloc.values()) == 12000


def test_beyond_the_floor_rows_follow_stratum_size():
    alloc = allocate(SIZES, 1500, 10)
    assert alloc[("landing", "vmc")] > alloc[("enroute", "vmc")] > alloc[("approach", "imc")]


def test_a_sample_larger_than_the_data_takes_everything():
    assert allocate(SIZES, 10**6, 10) == SIZES


def test_floors_that_exceed_the_size_raise():
    with pytest.raises(ValueError, match="exceeds the sample size"):
        allocate(SIZES, 20, 10)


@pytest.fixture
def silver(spark):
    """Four events: e1 single aircraft; e2 two aircraft with their own texts; e3 two aircraft
    sharing one text; e4 no factual text."""
    narratives = spark.createDataFrame(
        [("e1", 1, "Text one."), ("e2", 1, "Text A."), ("e2", 2, "Text B."),
         ("e3", 1, "Shared."), ("e3", 2, "Shared."), ("e4", 1, None)],
        "ev_id string, Aircraft_Key long, narr_factual string")
    phase = spark.createDataFrame(
        [("e1", 1, "landing"), ("e2", 1, "approach"), ("e2", 2, None), ("e3", 1, "landing"), ("e3", 2, "taxi")],
        "ev_id string, Aircraft_Key long, phase string")
    events = spark.createDataFrame([("e1", "vmc"), ("e2", None), ("e3", "imc"), ("e4", "vmc")],
                                   "ev_id string, weather string")
    return narratives, phase, events


def test_eligible_rows_drop_shared_and_empty_narratives(silver):
    rows = {(r.ev_id, r.Aircraft_Key): (r.phase, r.weather) for r in eligible_rows(*silver).collect()}
    assert rows == {("e1", 1): ("landing", "vmc"), ("e2", 1): ("approach", NONE), ("e2", 2): (NONE, NONE)}


def test_eligible_rows_carry_no_narrative_text(silver):
    assert eligible_rows(*silver).columns == ["ev_id", "Aircraft_Key", "phase", "weather"]


@pytest.fixture
def population(spark):
    """300 rows: 270 landing/vmc, 25 approach/imc, 5 taxi/imc."""
    cells = [("landing", "vmc", 270), ("approach", "imc", 25), ("taxi", "imc", 5)]
    return spark.createDataFrame(
        [(f"e{p}{i}", 1, p, w) for p, w, n in cells for i in range(n)],
        "ev_id string, Aircraft_Key long, phase string, weather string")


def test_sample_matches_the_allocation_with_weights(population):
    sample = stratified_sample(population, size=40, floor=10)
    got = {(r.phase, r.weather): (r.n, r.w) for r in sample.groupBy("phase", "weather")
           .agg(F.count("*").alias("n"), F.first("sample_weight").alias("w")).collect()}
    alloc = allocate({("landing", "vmc"): 270, ("approach", "imc"): 25, ("taxi", "imc"): 5}, 40, 10)
    assert {s: n for s, (n, _) in got.items()} == alloc
    assert got[("taxi", "imc")][1] == 1.0  # every taxi row taken: each stands for itself
    # Weighted, the sample stands for the whole population.
    assert sample.agg(F.sum("sample_weight")).first()[0] == pytest.approx(300)


def test_sample_is_reproducible_and_depends_on_the_seed(population):
    def keys(df):
        return sorted((r.ev_id, r.Aircraft_Key) for r in df.collect())
    a = stratified_sample(population, size=40, floor=10, seed=1)
    assert keys(a) == keys(stratified_sample(population.repartition(7), size=40, floor=10, seed=1))
    assert keys(a) != keys(stratified_sample(population, size=40, floor=10, seed=2))


def test_build_sample_is_frozen_once_written(spark, tmp_path, silver):
    narratives, phase, events = silver
    config = {"env": "local", "storage_root": str(tmp_path), "catalog": "ntsb",
              "schemas": {"silver": "silver"}}
    root = tmp_path / "ntsb" / "silver"
    for name, df in [("narratives", narratives), ("flight_phase", phase), ("events", events)]:
        df.write.format("delta").save(str(root / name))
    first = build_sample(spark, config)
    assert first["built"] and first["rows"] == 3
    assert build_sample(spark, config) == {"built": False, "rows": 3}
    assert build_sample(spark, config, force=True)["built"]
