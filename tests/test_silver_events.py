"""silver_events and silver_aircraft on the real-row fixtures (D-29)."""

from datetime import date, datetime

import pytest
from pyspark.sql import types as T

from conftest import load_avall_fixture
from ntsb.bronze.write import to_bronze_df
from ntsb.silver.events import WEATHER, silver_aircraft, silver_events

TS = datetime(2026, 11, 20, 16, 0, 0)
MIDAIR = "20080107X00026"


@pytest.fixture
def bronze_events(spark):
    return to_bronze_df(spark, "events", load_avall_fixture("events"), "avall.zip", TS)


@pytest.fixture
def bronze_aircraft(spark):
    return to_bronze_df(spark, "aircraft", load_avall_fixture("aircraft"), "avall.zip", TS)


def test_events_keep_every_column_with_dates_typed(spark, bronze_events):
    events = silver_events(bronze_events, min_year=2008)
    assert events.columns == [*bronze_events.columns, "weather"] and events.count() == 5
    types = {f.name: f.dataType for f in events.schema.fields}
    assert types["ev_date"] == T.DateType() and types["lchg_date"] == T.TimestampNTZType()
    row = events.where(events.ev_id == MIDAIR).first()
    assert row.ev_date == date(2008, 1, 1) and row.lchg_date == datetime(2020, 9, 25, 18, 5, 31)


def test_events_text_is_trimmed_and_blanks_are_null(spark, bronze_events):
    """Every text column: no blank values, no leading/trailing whitespace, and a value is null in
    silver exactly where the source was null or blank."""
    events = silver_events(bronze_events, min_year=2008)
    raw = load_avall_fixture("events")
    text_cols = [f.name for f in events.schema.fields if isinstance(f.dataType, T.StringType)]
    by_id = {r.ev_id: r for r in events.collect()}
    for col in text_cols:
        if col not in raw:  # _source_file and the derived weather label
            continue
        for i, ev in enumerate(raw["ev_id"]):
            source = raw[col][i]
            expected = source.strip() if isinstance(source, str) and source.strip() else None
            assert by_id[ev.strip()][col] == expected, (col, ev, source)


def test_events_before_min_year_are_dropped(spark, bronze_events):
    events = silver_events(bronze_events, min_year=2015)
    assert sorted(r.ev_id for r in events.collect()) == ["20150102X22749", "20210104102483"]


def test_aircraft_are_unique_per_event_and_key_with_dates_typed(spark, bronze_events, bronze_aircraft):
    aircraft = silver_aircraft(bronze_aircraft, silver_events(bronze_events, min_year=2008))
    assert aircraft.count() == 6
    midair = {r.Aircraft_Key: r for r in aircraft.where(aircraft.ev_id == MIDAIR).collect()}
    assert sorted(midair) == [1, 2]
    assert midair[1].date_last_insp == date(2007, 4, 1)
    assert midair[1].dprt_apt_id == "O69"  # "O69 " in the source


def test_aircraft_follow_the_event_year_filter(spark, bronze_events, bronze_aircraft):
    aircraft = silver_aircraft(bronze_aircraft, silver_events(bronze_events, min_year=2015))
    assert sorted({r.ev_id for r in aircraft.collect()}) == ["20150102X22749", "20210104102483"]


def test_duplicate_aircraft_rows_fail(spark, bronze_events, bronze_aircraft):
    with pytest.raises(ValueError, match="aircraft: duplicate keys"):
        silver_aircraft(bronze_aircraft.unionByName(bronze_aircraft),
                        silver_events(bronze_events, min_year=2008))


# --- weather (D-42) -------------------------------------------------------------------------

def events_with_weather(spark, values):
    """Fixture events with wx_cond_basic replaced by `values` (one per event)."""
    raw = load_avall_fixture("events")
    return to_bronze_df(spark, "events", {**raw, "wx_cond_basic": values}, "avall.zip", TS)


def test_weather_maps_vmc_imc_unk_and_keeps_null_as_missing(spark):
    events = silver_events(events_with_weather(spark, ["VMC", "IMC", "Unk", None, "  "]), min_year=2008)
    got = {r.wx_cond_basic: r.weather for r in events.collect()}
    assert got == {"VMC": "vmc", "IMC": "imc", "Unk": "unknown", None: None}  # "  " cleans to null
    assert events.where(events.weather.isNull()).count() == 2


def test_weather_outside_the_closed_set_fails(spark):
    with pytest.raises(ValueError, match=r"wx_cond_basic outside .*'MVFR'"):
        silver_events(events_with_weather(spark, ["VMC", "MVFR", "VMC", "VMC", "VMC"]), min_year=2008)


def test_weather_labels():
    assert sorted(WEATHER.values()) == ["imc", "unknown", "vmc"]
