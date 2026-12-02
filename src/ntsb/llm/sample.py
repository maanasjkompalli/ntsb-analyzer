"""The extraction sample: 1,500 aircraft, stratified by NTSB phase x weather (D-12, D-46).

    silver.narratives, flight_phase, events  ->  silver.extraction_sample
    (keys, stratum, stratum_rows, sampled_rows, sample_weight)

For learning, why stratify and why weights:
- A simple random sample mirrors the data, and the data is lopsided: `landing x vmc` has 7,916
  aircraft, `uncontrolled_descent` 32 in total, IMC about 1,400 of 27,700. A random 1,500 would
  hold about 2 uncontrolled descents, too few to score. Stratifying splits the rows into cells
  (here NTSB phase x weather) and decides how many to draw from each: every cell first gets a
  floor (`MIN_PER_STRATUM`, or all its rows if fewer), and the rest is shared in proportion to
  cell size.
- The price is that rare cells are over-represented, so a plain average over the sample would
  overweight them. Each row carries `sample_weight` = cell rows / rows drawn from that cell: the
  number of population rows it stands for. Per-class metrics (recall for imc, the confusion
  matrix) are computed within a class and need no weights; an overall figure ("accuracy on all
  accidents") is a weighted average.
- The stratum uses the NTSB labels. That is sample design, not model input: this table holds
  keys and strata only, and the extraction job reads the narrative through `extraction_input`.

The sample is a frozen evaluation set: built once and left alone on later runs (unless forced),
so a monthly refresh never swaps out rows that already have extractions.
"""

from __future__ import annotations

import argparse
import json

from pyspark.errors import AnalysisException
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from ntsb.config import Config, load_config, table_target
from ntsb.llm.inputs import KEYS, extraction_input
from ntsb.silver.clean import check_unique
from ntsb.spark import get_spark
from ntsb.tables import overwrite_table, read_table

SAMPLE_SIZE = 1500
MIN_PER_STRATUM = 10
SEED = 2026
STRATA = ["phase", "weather"]
NONE = "none"  # stratum value for a null label (no NTSB phase / no weather recorded)


def allocate(sizes: dict[tuple, int], total: int, floor: int) -> dict[tuple, int]:
    """Rows to draw per stratum: a floor each, the rest in proportion to size, summing to `total`.

    The proportional share is fractional; rounding each one down and giving the leftover rows to
    the largest fractions (largest-remainder method) makes the counts sum exactly to `total`.
    No stratum gets more rows than it has.
    """
    if total >= sum(sizes.values()):
        return dict(sizes)
    alloc = {s: min(n, floor) for s, n in sizes.items()}
    left = total - sum(alloc.values())
    if left < 0:
        raise ValueError(f"floor {floor} x {len(sizes)} strata exceeds the sample size {total}")
    while left > 0:
        room = {s: sizes[s] - alloc[s] for s in sizes if sizes[s] > alloc[s]}
        weight = sum(room.values())
        shares = {s: left * r / weight for s, r in room.items()}
        extra = {s: min(int(share), room[s]) for s, share in shares.items()}
        given = sum(extra.values())
        by_remainder = sorted(room, key=lambda s: (shares[s] - int(shares[s]), s), reverse=True)
        for s in by_remainder[: left - given]:
            if extra[s] < room[s]:
                extra[s] += 1
        for s, k in extra.items():
            alloc[s] += k
        left = total - sum(alloc.values())  # > 0 only if capped strata left rows unplaced
    return alloc


def eligible_rows(narratives: DataFrame, flight_phase: DataFrame, events: DataFrame) -> DataFrame:
    """Aircraft that can be extracted and graded, with their stratum.

    Excludes aircraft whose narrative text is shared with another aircraft of the same event
    (353 events, 711 rows in the full data): one text describing several aircraft gives the
    model no way to know which one to answer for, while phase and engine count are labeled per
    aircraft. Events where each aircraft has its own narrative are kept.
    """
    rows = extraction_input(narratives)
    shared = (rows.groupBy("ev_id", "narr_factual").count().where(F.col("count") > 1)
              .select("ev_id", "narr_factual"))
    rows = rows.join(shared, ["ev_id", "narr_factual"], "left_anti")
    phase = flight_phase.select(*KEYS, "phase")
    weather = events.select("ev_id", "weather")
    return (rows.select(*KEYS).join(phase, KEYS, "left").join(weather, "ev_id", "left")
            .fillna(NONE, subset=STRATA))


def stratified_sample(rows: DataFrame, size: int = SAMPLE_SIZE, floor: int = MIN_PER_STRATUM,
                      seed: int = SEED) -> DataFrame:
    """`size` rows of `rows` (keys + `STRATA`), drawn per `allocate`, with sample weights.

    Within a stratum, rows are ordered by a hash of (seed, keys) and the first k are taken. A
    hash depends only on the row, so the same rows are chosen however Spark partitions the data;
    `rand(seed)` is reproducible only for the same partitioning.
    """
    sizes = {tuple(r[c] for c in STRATA): r["count"] for r in rows.groupBy(*STRATA).count().collect()}
    alloc = allocate(sizes, size, floor)
    plan = rows.sparkSession.createDataFrame(
        [(*s, sizes[s], k) for s, k in alloc.items()],
        "phase string, weather string, stratum_rows long, sampled_rows long",
    )
    order = Window.partitionBy(*STRATA).orderBy(F.xxhash64(F.lit(seed), *KEYS), *KEYS)
    sample = (rows.join(plan, STRATA)
              .withColumn("_rank", F.row_number().over(order))
              .where(F.col("_rank") <= F.col("sampled_rows"))
              .drop("_rank")
              .withColumn("sample_weight", F.col("stratum_rows") / F.col("sampled_rows"))
              .withColumn("sample_seed", F.lit(seed)))
    check_unique(sample, "extraction sample", KEYS)
    return sample.select(*KEYS, *STRATA, "stratum_rows", "sampled_rows", "sample_weight", "sample_seed")


def build_sample(spark: SparkSession, config: Config, force: bool = False) -> dict:
    """Write `silver.extraction_sample` unless it already exists (frozen); return its summary."""
    target = table_target(config, "silver", "extraction_sample")
    if not force:
        try:
            return {"built": False, "rows": read_table(spark, target).count()}
        except AnalysisException:  # no sample yet: build it
            pass
    silver = {t: read_table(spark, table_target(config, "silver", t)) for t in ("narratives", "flight_phase", "events")}
    sample = stratified_sample(eligible_rows(silver["narratives"], silver["flight_phase"], silver["events"]))
    overwrite_table(sample, target)
    written = read_table(spark, target)
    return {"built": True, "rows": written.count(),
            "by_phase": {r[0]: r[1] for r in written.groupBy("phase").count().orderBy("phase").collect()},
            "by_weather": {r[0]: r[1] for r in written.groupBy("weather").count().orderBy("weather").collect()}}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the frozen extraction sample from silver.")
    parser.add_argument("--conf", required=True, help="conf/local.yaml or conf/databricks.yaml")
    parser.add_argument("--force", action="store_true", help="rebuild even if the sample exists")
    args = parser.parse_args(argv)
    config = load_config(args.conf)
    print(json.dumps(build_sample(get_spark(config["env"]), config, force=args.force), indent=1))


if __name__ == "__main__":
    main()
