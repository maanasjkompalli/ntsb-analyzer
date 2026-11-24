"""silver_flight_phase: the defining event's phase per aircraft (D-08, D-42)."""

from datetime import datetime

import pytest

from conftest import load_avall_fixture
from ntsb.bronze.write import to_bronze_df
from ntsb.silver.events import silver_aircraft, silver_events
from ntsb.silver.phase import PHASES, phase_label, silver_flight_phase

TS = datetime(2026, 11, 20, 16, 0, 0)
MIDAIR = "20080107X00026"
CFIT = "20080421X00524"      # defining 400 enroute, then 601 autorotation (not defining)
ROLLOUT = "20210104102483"   # defining 552 landing roll, then 552 gear collapse


def bronze(spark, table, columns=None):
    return to_bronze_df(spark, table, columns or load_avall_fixture(table), "avall.zip", TS)


@pytest.fixture
def aircraft(spark):
    return silver_aircraft(bronze(spark, "aircraft"), silver_events(bronze(spark, "events"), 2008))


def phases(spark, aircraft, sequence=None):
    df = silver_flight_phase(bronze(spark, "Events_Sequence", sequence),
                             bronze(spark, "eadmspub_datadictionary"), aircraft)
    return {(r.ev_id, r.Aircraft_Key): r for r in df.collect()}


def sequence_where(change):
    """Fixture sequence rows with `change(row_dict)` applied to each; return None to drop a row."""
    raw = load_avall_fixture("Events_Sequence")
    rows = [dict(zip(raw, values)) for values in zip(*raw.values())]
    rows = [r for r in (change(dict(r)) for r in rows) if r is not None]
    return {k: [r[k] for r in rows] for k in raw}


# --- real rows ---------------------------------------------------------------------------------

def test_one_row_per_silver_aircraft(spark, aircraft):
    assert len(phases(spark, aircraft)) == aircraft.count() == 6


def test_midair_aircraft_each_get_their_own_phase(spark, aircraft):
    got = phases(spark, aircraft)
    assert (got[(MIDAIR, 1)].phase, got[(MIDAIR, 1)].phase_text) == ("landing", "Landing")
    assert (got[(MIDAIR, 2)].phase, got[(MIDAIR, 2)].phase_text) == ("initial_climb", "Initial Climb")


def test_phase_comes_from_the_defining_event_not_the_first_or_last(spark, aircraft):
    got = phases(spark, aircraft)
    cfit = got[(CFIT, 1)]
    assert (cfit.phase, cfit.phase_no, cfit.Occurrence_No, cfit.phase_source) == (
        "enroute", "400", 1, "defining_event")
    rollout = got[(ROLLOUT, 1)]
    assert (rollout.phase, rollout.phase_text, rollout.Occurrence_Code) == (
        "landing", "Landing-Landing Roll", "552230")


# --- no defining event ---------------------------------------------------------------------------

def test_single_occurrence_without_a_defining_flag_is_used(spark, aircraft):
    seq = sequence_where(lambda r: {**r, "Defining_ev": False} if r["ev_id"] == "20150102X22749" else r)
    row = phases(spark, aircraft, seq)[("20150102X22749", 1)]
    assert (row.phase, row.phase_source) == ("takeoff", "only_occurrence")


def test_several_occurrences_without_a_defining_flag_give_null(spark, aircraft):
    seq = sequence_where(lambda r: {**r, "Defining_ev": False} if r["ev_id"] == ROLLOUT else r)
    row = phases(spark, aircraft, seq)[(ROLLOUT, 1)]
    assert (row.phase, row.phase_no, row.phase_source) == (None, None, None)


def test_aircraft_without_a_sequence_get_a_null_row(spark, aircraft):
    seq = sequence_where(lambda r: None if r["ev_id"] == "20080208X00158" else r)
    row = phases(spark, aircraft, seq)[("20080208X00158", 1)]
    assert (row.phase, row.phase_source) == (None, None)


# --- codes and labels ------------------------------------------------------------------------

def test_phase_missing_from_the_dictionary_uses_the_addendum(spark, aircraft):
    """601 Autorotation is in the data but not in the dictionary (590 occurrences)."""
    seq = sequence_where(lambda r: {**r, "Defining_ev": r["Occurrence_No"] == 2} if r["ev_id"] == CFIT else r)
    row = phases(spark, aircraft, seq)[(CFIT, 1)]
    assert (row.phase, row.phase_text) == ("emergency_descent", "Autorotation")


def test_phase_outside_the_ranges_fails(spark, aircraft):
    seq = sequence_where(lambda r: {**r, "phase_no": "999"} if r["ev_id"] == MIDAIR else r)
    with pytest.raises(ValueError, match=r"phase_no outside PHASE_RANGES: \['999'\]"):
        phases(spark, aircraft, seq)


@pytest.mark.parametrize("phase_no, label", [
    ("100", "standing"), ("153", "standing"), ("203", "standing"), ("253", "taxi"),
    ("301", "takeoff"), ("350", "initial_climb"), ("405", "enroute"), ("453", "maneuvering"),
    ("509", "approach"), ("553", "landing"), ("601", "emergency_descent"),
    ("650", "uncontrolled_descent"), ("700", "other"), ("750", "taxi"), ("800", "other"),
    ("990", "unknown"), ("950", None), ("099", None),
])
def test_phase_label_ranges(spark, phase_no, label):
    assert spark.createDataFrame([(phase_no,)], "phase_no string").select(phase_label("phase_no")).first()[0] == label


def test_phase_vocabulary():
    assert PHASES == ["approach", "emergency_descent", "enroute", "initial_climb", "landing", "maneuvering",
                      "other", "standing", "takeoff", "taxi", "uncontrolled_descent", "unknown"]
