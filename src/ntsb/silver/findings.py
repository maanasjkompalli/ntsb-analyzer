"""Silver findings: every NTSB finding decoded, rolled up, with its cause/factor role (D-08, D-41).

A finding code is 10 digits, five 2-digit levels, each narrowing the one before:

    02  04  15  10  44
    │   │   │   │   └ modifier     "Pilot"   (meaning depends on the category, see MODIFIER_RANGES)
    │   │   │   └ subsection       "Identification/recognition"
    │   │   └ section              "Info processing/decision"
    │   └ subcategory              "Action/decision"
    └ category                     "Personnel issues"

Steps, one output row per input finding:
1. Decode: join the first 8 digits and the last 2 to the NTSB data dictionary for readable text
   at each level. Codes are joined, never the `finding_description` text, which drifts over time
   (one code has up to 10 wordings: truncated, reworded, with " - C" appended). The few codes
   missing from the dictionary fall back to parsing the description (`decode_source`).
2. Roll up: map ~4,200 leaf codes, most seen only once or twice, onto 16 categories (`rollup`)
   with enough findings each to count and compare. The rollup is also the label set the
   extraction model chooses from, so both sides of the eval share one vocabulary.
3. Role: `role` is "cause" (C), "factor" (F) or null, exactly as recorded in `Cause_Factor`. The
   NTSB recorded it only for 2008-2020; every finding from 2021 on is null, so causes vs factors
   can be compared only for 2008-2020 (D-41). (Named `role`, not `cause_factor`: Spark column
   names are case-insensitive by default, so `cause_factor` would collide with `Cause_Factor`.)
"""

from __future__ import annotations

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from ntsb.silver.clean import check_unique, clean_strings, parse_datetimes

FINDING_KEY = ["ev_id", "Aircraft_Key", "finding_no"]
LEVELS = ["category_text", "subcategory_text", "section_text", "subsection_text"]

# Top-level group, from the first two digits. Our own stable names rather than dictionary text.
CATEGORIES = {"01": "aircraft", "02": "personnel", "03": "environmental",
              "04": "organizational", "05": "undetermined"}

# For learning: what the 2-digit modifier means depends on the category (NTSB dictionary,
# modifier_no Question_Def). 00 and 99 can go with any category.
MODIFIER_RANGES = {
    "aircraft": "01-30: what happened to the part (Failure, Fatigue/wear/corrosion, ...)",
    "personnel": "31-60: who (Pilot, Copilot, Maintenance personnel, ...)",
    "organizational": "61-80: which organization (Operator, FAA/Regulator, ...)",
    "environmental": "81-98: the effect (Effect on operation, Effect on personnel, ...)",
}
MAINTENANCE_PERSONNEL = "41"

# Rollup rules, checked in order; the first match wins. Each rule is
# (rollup, code prefix, modifier or None). Order matters where prefixes nest: fuel (010710)
# before the rest of 0107, and maintenance before the personnel subcategories, so a
# maintenance person's decision (02-04, modifier 41) counts as maintenance.
ROLLUP_RULES: list[tuple[str, str, str | None]] = [
    ("maintenance", "0101", None),                     # aircraft handling/service, maint/inspections
    ("maintenance", "020620", None),                   # personnel task performance: maintenance
    ("maintenance", "02", MAINTENANCE_PERSONNEL),      # any personnel finding about maintenance staff
    ("fuel_fluids", "010710", None),                   # fuel exhaustion/starvation/contamination, oil
    ("aircraft_systems", "0102", None),
    ("aircraft_systems", "0107", None),                # remaining fluids/misc hardware: misc hardware
    ("aircraft_structure", "0103", None),
    ("aircraft_powerplant", "0104", None),             # propeller/rotor
    ("aircraft_powerplant", "0105", None),             # engine
    ("aircraft_control_performance", "0106", None),    # airspeed, altitude, directional control...
    ("personnel_physical", "0201", None),              # impairment, fatigue, health
    ("personnel_attention_perception", "0202", None),
    ("personnel_experience_knowledge", "0203", None),
    ("personnel_decision", "0204", None),
    ("personnel_task_performance", "0206", None),      # aircraft control, planning, use of equipment
    ("terrain_obstacles_surface", "0302", None),
    ("weather", "0303", None),
    ("organizational", "04", None),
    ("undetermined", "05", None),
]
OTHER = "other"  # 03-01 operating environment, 03-04 task environment, 02-05 misc, (general) codes
ROLLUPS = sorted({r for r, _, _ in ROLLUP_RULES} | {OTHER})

# For learning, the most common pair: the NTSB usually codes a loss of control as two findings,
# the what (01-06 "Directional control - Not attained/maintained" -> aircraft_control_performance)
# and the who/why (02-06 "Aircraft control - Pilot" -> personnel_task_performance). They answer
# different questions, so they stay separate categories.


def rollup(code: Column, modifier: Column) -> Column:
    """The first `ROLLUP_RULES` entry whose prefix (and modifier, if given) matches; else OTHER."""
    def matches(prefix: str, mod: str | None) -> Column:
        cond = code.startswith(prefix)
        return cond & (modifier == mod) if mod else cond

    # Builds CASE WHEN rule1 THEN name1 WHEN rule2 THEN name2 ... ELSE 'other' END; Spark
    # evaluates WHEN branches in order and stops at the first true one.
    (first_name, first_prefix, first_mod), *rest = ROLLUP_RULES
    expr = F.when(matches(first_prefix, first_mod), F.lit(first_name))
    for name, prefix, mod in rest:
        expr = expr.when(matches(prefix, mod), F.lit(name))
    return expr.otherwise(F.lit(OTHER))


def dictionary_lookups(dictionary: DataFrame) -> tuple[DataFrame, DataFrame]:
    """(hierarchy, modifiers) lookups from the bronze data dictionary.

    hierarchy: `code8` (first 8 digits) -> the four level texts, split from "A - B - C - D".
    modifiers: `modifier_no` -> `modifier_text`.
    Each is checked unique on its key: a duplicate key would make the join return two rows for
    one finding (join fan-out) and silently double-count it.
    """
    d = clean_strings(dictionary).where(F.col("Table") == "Findings")
    parts = F.split(F.col("meaning"), r"\s+-\s+")
    hierarchy = (d.where(F.col("Column") == "findings_code")
                 .select(F.substring("code_iaids", 1, 8).alias("code8"),
                         *[F.trim(parts.getItem(i)).alias(name) for i, name in enumerate(LEVELS)]))
    modifiers = (d.where(F.col("Column") == "modifier_no")
                 .select(F.substring("code_iaids", 9, 2).alias("modifier_no"),
                         F.col("meaning").alias("modifier_text")))
    check_unique(hierarchy, "data dictionary findings_code", ["code8"])
    check_unique(modifiers, "data dictionary modifier_no", ["modifier_no"])
    return hierarchy, modifiers


def silver_findings(bronze: DataFrame, dictionary: DataFrame, aircraft: DataFrame) -> DataFrame:
    """Findings of aircraft in silver (so the year filter applies), decoded and rolled up.
    Keeps every bronze column and adds the level texts, `modifier_text`, `decode_source`,
    `category`, `rollup` and `role`."""
    hierarchy, modifiers = dictionary_lookups(dictionary)
    df = (clean_strings(bronze)
          .join(aircraft.select("ev_id", "Aircraft_Key"), ["ev_id", "Aircraft_Key"], "left_semi"))
    df = parse_datetimes(df, "findings", timestamps=["lchg_date"])

    # Fallback text for codes the dictionary lacks: the description is "A-B-C-D-Modifier",
    # sometimes with " - C"/" - F" appended. Level names can contain hyphens, so the levels are
    # used only when the split gives exactly 5 parts; the modifier is the last part either way.
    desc = F.regexp_replace(F.col("finding_description"), r"\s+-\s*[CF]\s*$", "")
    desc_parts = F.split(desc, "-")
    five_parts = F.size(desc_parts) == 5

    df = (df.withColumn("code8", F.substring("finding_code", 1, 8))
          .join(hierarchy, "code8", "left")
          .join(modifiers, "modifier_no", "left"))
    from_dictionary = F.col("category_text").isNotNull() & F.col("modifier_text").isNotNull()
    df = df.withColumns({
        **{name: F.coalesce(F.col(name), F.when(five_parts, F.trim(desc_parts.getItem(i))))
           for i, name in enumerate(LEVELS)},
        "modifier_text": F.coalesce(F.col("modifier_text"), F.trim(F.element_at(desc_parts, -1))),
        "decode_source": F.when(from_dictionary, F.lit("dictionary")).otherwise(F.lit("description")),
        "category": F.coalesce(*[F.when(F.col("category_no") == k, F.lit(v)) for k, v in CATEGORIES.items()]),
        "rollup": rollup(F.col("finding_code"), F.col("modifier_no")),
        "role": F.when(F.col("Cause_Factor") == "C", F.lit("cause"))
                 .when(F.col("Cause_Factor") == "F", F.lit("factor")),
    }).drop("code8")

    check_unique(df, "findings", FINDING_KEY)
    return df.select(*bronze.columns, *LEVELS, "modifier_text", "decode_source", "category",
                     "rollup", "role")
