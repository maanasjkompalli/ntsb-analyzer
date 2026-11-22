# Databricks notebook source
# MAGIC %md
# MAGIC # narr_accf spot check (D-38)
# MAGIC
# MAGIC Validates `silver.narratives` on the full data:
# MAGIC 1. No row uses `narr_accf` while `narr_accp` has text (where `narr_accf` is the NTSB analysis).
# MAGIC 2. Row counts by `narr_source`, to confirm D-38's numbers (4,211 empty `narr_accp`, 4,205 recovered).
# MAGIC 3. A repeatable random sample of 30 `accf` rows, written to `notes/accf_spot_check.md` for reading.
# MAGIC
# MAGIC Run after the silver task has written `ntsb.silver.narratives`.

# COMMAND ----------

from pyspark.sql import functions as F

TABLE = "ntsb.silver.narratives"  # locally: spark.read.format("delta").load("./data/ntsb/silver/narratives")
narratives = spark.table(TABLE)

# COMMAND ----------

# 1. The D-38 rule: accf only when accp has no non-whitespace text.
breaks = narratives.filter((F.col("narr_source") == "accf") & F.col("narr_accp").rlike(r"\S"))
assert breaks.count() == 0, f"D-38 broken: {breaks.select('ev_id', 'Aircraft_Key').limit(5).collect()}"

# 2. Counts by source (null = neither text present).
display(narratives.groupBy("narr_source").count().orderBy("narr_source"))
display(
    narratives.filter(F.col("narr_source") == "accf")
    .agg(F.percentile_approx(F.length("narr_factual"), 0.5).alias("median_accf_chars"))
)

# COMMAND ----------

# 3. Repeatable sample for reading.
import os

sample = (
    narratives
    .filter(F.col("narr_source") == "accf")
    .orderBy(F.rand(seed=42))                 # fixed seed so the sample is repeatable
    .limit(30)
    .select("ev_id", "narr_factual")
    .toPandas()
)

os.makedirs("notes", exist_ok=True)
with open("notes/accf_spot_check.md", "w") as f:
    for _, row in sample.iterrows():
        f.write(f"## {row.ev_id}\n\n{row.narr_factual}\n\n---\n\n")
print(f"wrote {len(sample)} narratives to {os.path.abspath('notes/accf_spot_check.md')}")
