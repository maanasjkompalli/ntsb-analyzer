"""Silver flight phase: one row per aircraft with its phase of flight label (D-08, D-42).

The phase comes from the aircraft's *defining event* in `Events_Sequence`: of the occurrences
in an accident sequence (e.g. "loss of engine power" then "collision with terrain"), the NTSB
marks one as the event that defines the accident (`Defining_ev`). Its `phase_no` is the phase.

For learning, two traps this module avoids:
- Two phase-code systems with overlapping numbers. The data dictionary's 3-digit phase entries
  (500 "Standing", 550 "Descent", ...) belong to the old system (`Occurrences.Phase_of_Flight`,
  `aircraft.phase_flt_spec`, both empty here). `Events_Sequence.phase_no` uses a newer numbering
  in which 550 is "Landing". Phase text therefore comes only from the `Events_Sequence`
  dictionary entries, keyed "NNNxxx".
- Grain. Phase belongs to an aircraft, not an event: in a midair collision one aircraft can be
  landing (550) while the other is in initial climb (350). The key is `(ev_id, Aircraft_Key)`.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from ntsb.silver.clean import EXAMPLES, check_unique, clean_strings

AIRCRAFT_KEY = ["ev_id", "Aircraft_Key"]

# Phase label (the label set the extraction model chooses from) by phase_no range. The NTSB's
# main phases sit at multiples of 50; codes in between are sub-phases (551 "Landing-Flare/
# Touchdown"). A few main phases are merged where a narrative can't tell them apart or they are
# too rare to score (counts are defining events in the full data, 2026-11-23).
PHASE_RANGES: list[tuple[str, int, int]] = [
    ("standing", 100, 249),              # prior to flight, standing, pushback/towing (632)
    ("taxi", 250, 299),                  # taxi to/from runway (957)
    ("takeoff", 300, 349),               # incl. rejected takeoff (3,582)
    ("initial_climb", 350, 399),         # (2,915)
    ("enroute", 400, 449),               # climb to cruise, cruise, descent, holding (5,728)
    ("maneuvering", 450, 499),           # aerobatics, low-altitude flying, hover (3,731)
    ("approach", 500, 549),              # IFR and VFR pattern, incl. go-around (3,371)
    ("landing", 550, 599),               # flare/touchdown, roll, aborted after touchdown (8,953)
    ("emergency_descent", 600, 649),     # incl. 601 autorotation (271)
    ("uncontrolled_descent", 650, 699),  # (35)
    ("other", 700, 749),                 # post-impact (6)
    ("taxi", 750, 799),                  # after landing (4)
    ("other", 800, 899),                 # other (94)
    ("unknown", 990, 990),               # the NTSB coded the phase as unknown (840)
]
PHASES = sorted({label for label, _, _ in PHASE_RANGES})

# Phase codes that occur in the data but are missing from the dictionary; text as it appears
# in Occurrence_Description.
PHASE_TEXT_ADDENDUM = {"553": "Landing-Aborted After Touchdown", "601": "Autorotation"}


def phase_label(phase_no: str) -> F.Column:
    """`PHASE_RANGES` label for a `phase_no` string; null if no range matches."""
    n = F.col(phase_no).cast("int")
    expr = None
    for label, lo, hi in PHASE_RANGES:
        cond = n.between(lo, hi)
        expr = F.when(cond, F.lit(label)) if expr is None else expr.when(cond, F.lit(label))
    return expr


def phase_text_lookup(spark, dictionary: DataFrame) -> DataFrame:
    """`phase_no` -> `phase_text` from the Events_Sequence "NNNxxx" entries plus the addendum."""
    d = clean_strings(dictionary)
    entries = (d.where((F.col("Table") == "Events_Sequence") & (F.col("Column") == "Occurrence_Code")
                       & F.col("code_iaids").rlike(r"^\d{3}xxx$"))
               .select(F.substring("code_iaids", 1, 3).alias("phase_no"), F.col("meaning").alias("phase_text")))
    addendum = spark.createDataFrame(list(PHASE_TEXT_ADDENDUM.items()), "phase_no string, phase_text string")
    lookup = entries.unionByName(addendum.join(entries, "phase_no", "left_anti"))
    check_unique(lookup, "phase dictionary", ["phase_no"])
    return lookup


def silver_flight_phase(sequence: DataFrame, dictionary: DataFrame, aircraft: DataFrame) -> DataFrame:
    """One row per aircraft in `aircraft` (silver), with the occurrence that sets its phase.

    `phase_source` says where the phase came from:
      defining_event   the occurrence marked `Defining_ev` (31,119 aircraft in the full data)
      only_occurrence  no defining event, but the sequence has exactly one occurrence (151)
      null             no defining event and several occurrences (28), or no sequence at all
                       (712): phase is null rather than guessed
    Raises if a phase_no falls outside `PHASE_RANGES`: the phase codes are a small closed set,
    so a new one should be looked at before it is labeled.
    """
    seq = clean_strings(sequence)
    w = Window.partitionBy(*AIRCRAFT_KEY)
    seq = (seq.withColumn("n_defining", F.sum(F.col("Defining_ev").cast("int")).over(w))
              .withColumn("n_occurrences", F.count(F.lit(1)).over(w)))
    chosen = seq.where(F.col("Defining_ev") | ((F.col("n_defining") == 0) & (F.col("n_occurrences") == 1)))
    chosen = chosen.select(
        *AIRCRAFT_KEY, "Occurrence_No", "Occurrence_Code", "Occurrence_Description", "phase_no",
        F.when(F.col("Defining_ev"), F.lit("defining_event")).otherwise(F.lit("only_occurrence"))
        .alias("phase_source"),
    )
    check_unique(chosen, "flight phase", AIRCRAFT_KEY)  # the source has at most one defining event

    texts = phase_text_lookup(sequence.sparkSession, dictionary)
    df = (aircraft.select(*AIRCRAFT_KEY)
          .join(chosen, AIRCRAFT_KEY, "left")
          .join(texts, "phase_no", "left")
          .withColumn("phase", phase_label("phase_no")))

    unmapped = df.where(F.col("phase_no").isNotNull() & F.col("phase").isNull())
    bad = [r.phase_no for r in unmapped.select("phase_no").distinct().limit(EXAMPLES).collect()]
    if bad:
        raise ValueError(f"flight phase: phase_no outside PHASE_RANGES: {bad}")
    return df.select(*AIRCRAFT_KEY, "phase", "phase_no", "phase_text", "phase_source",
                     "Occurrence_No", "Occurrence_Code", "Occurrence_Description")
