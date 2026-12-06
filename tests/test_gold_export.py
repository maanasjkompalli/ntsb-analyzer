"""Gold export: existing tables become Parquet the app can read with pandas; missing ones are skipped."""

import pandas as pd

from ntsb.gold.export import export_gold


def test_exports_existing_tables_and_skips_missing(spark, tmp_path):
    config = {"env": "local", "storage_root": str(tmp_path), "catalog": "ntsb", "schemas": {"gold": "gold"}}
    facts = spark.createDataFrame([("e1", 1, ["weather"]), ("e2", 1, [])],
                                  "ev_id string, Aircraft_Key long, categories array<string>")
    facts.write.format("delta").save(str(tmp_path / "ntsb" / "gold" / "accident_facts"))

    summary = export_gold(spark, config)
    assert summary["tables"] == {"accident_facts": 2}  # cause_stats and eval_* don't exist yet

    loaded = pd.read_parquet(tmp_path / "app" / "accident_facts").sort_values("ev_id")
    assert list(loaded.ev_id) == ["e1", "e2"]
    assert list(loaded.categories.iloc[0]) == ["weather"]
