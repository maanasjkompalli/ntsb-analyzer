"""silver_findings: decode, roll up, role (D-08, D-41), on real fixture rows plus edge cases."""

from datetime import datetime

import pytest

from conftest import load_avall_fixture
from ntsb.bronze.write import to_bronze_df
from ntsb.silver.events import silver_aircraft, silver_events
from ntsb.silver.findings import LEVELS, ROLLUP_RULES, ROLLUPS, rollup, silver_findings

TS = datetime(2026, 11, 20, 16, 0, 0)
MIDAIR = "20080107X00026"


def bronze(spark, table, columns=None):
    return to_bronze_df(spark, table, columns or load_avall_fixture(table), "avall.zip", TS)


@pytest.fixture
def dictionary(spark):
    return bronze(spark, "eadmspub_datadictionary")


def aircraft_for(spark, min_year=2008):
    return silver_aircraft(bronze(spark, "aircraft"), silver_events(bronze(spark, "events"), min_year))


@pytest.fixture
def findings(spark, dictionary):
    return silver_findings(bronze(spark, "Findings"), dictionary, aircraft_for(spark))


def with_codes(rows):
    """Fixture finding rows rewritten to (finding_code, finding_description) pairs, so edge cases
    keep the real bronze schema. finding_no is renumbered to stay unique."""
    raw = load_avall_fixture("Findings")
    out = {k: [] for k in raw}
    for n, (code, desc) in enumerate(rows, start=1):
        for k in raw:
            out[k].append(raw[k][0])
        parts = dict(category_no=code[0:2], subcategory_no=code[2:4], section_no=code[4:6],
                     subsection_no=code[6:8], modifier_no=code[8:10])
        for k, v in {**parts, "finding_code": code, "finding_description": desc, "finding_no": n}.items():
            out[k][-1] = v
    return out


# --- decode on real rows ---------------------------------------------------------------------

def test_one_row_per_finding_with_bronze_columns_first(findings):
    assert findings.count() == 16
    assert findings.columns[:14] == list(load_avall_fixture("Findings"))


def test_midair_finding_is_decoded_from_the_dictionary(findings):
    row = findings.where((findings.ev_id == MIDAIR) & (findings.Aircraft_Key == 1)).first()
    assert row.finding_code == "0204151045"
    assert [row[c] for c in LEVELS] == ["Personnel issues", "Action/decision",
                                        "Info processing/decision", "Identification/recognition"]
    assert (row.modifier_text, row.decode_source, row.category, row.rollup) == (
        "Pilot of other aircraft", "dictionary", "personnel", "personnel_decision")


def test_every_fixture_finding_decodes_from_the_dictionary(findings):
    assert {r.decode_source for r in findings.collect()} == {"dictionary"}
    for col in [*LEVELS, "modifier_text", "category", "rollup"]:
        assert findings.where(findings[col].isNull()).count() == 0, col


def test_role_maps_c_and_f_and_leaves_the_rest_null(findings):
    """Fixture Cause_Factor values: C, F, a single space (2008-2020 'not recorded') and null
    (every finding from 2021 on)."""
    got = {(r.ev_id, r.finding_no): r.role for r in findings.collect()}
    assert got[("20080208X00158", 1)] == "factor" and got[("20080208X00158", 2)] == "cause"
    assert got[("20080208X00158", 3)] is None                  # " " in the source
    assert got[("20210104102483", 1)] is None and got[("20210104102483", 3)] is None


def test_findings_follow_the_aircraft_year_filter(spark, dictionary):
    findings = silver_findings(bronze(spark, "Findings"), dictionary, aircraft_for(spark, 2015))
    assert sorted({r.ev_id for r in findings.collect()}) == ["20150102X22749", "20210104102483"]


# --- rollup ----------------------------------------------------------------------------------

@pytest.mark.parametrize("code, expected", [
    ("0105725005", "aircraft_powerplant"),
    ("0104621005", "aircraft_powerplant"),              # propeller/rotor
    ("0106202020", "aircraft_control_performance"),
    ("0107100024", "fuel_fluids"),                      # before the rest of 0107
    ("0107140001", "aircraft_systems"),                 # 0107 misc hardware
    ("0101050015", "maintenance"),                      # aircraft maintenance/inspections
    ("0206200041", "maintenance"),                      # personnel task performance: maintenance
    ("0204101041", "maintenance"),                      # a maintenance person's decision
    ("0204101044", "personnel_decision"),               # the same code, by the pilot
    ("0206304044", "personnel_task_performance"),
    ("0201200044", "personnel_physical"),
    ("0303404082", "weather"),
    ("0302101082", "terrain_obstacles_surface"),
    ("0403502069", "organizational"),
    ("0500000000", "undetermined"),
    ("0301700099", "other"),                            # operating environment
    ("0205100042", "other"),                            # personnel misc
])
def test_rollup_rules_in_order(spark, code, expected):
    df = spark.createDataFrame([(code,)], "code string")
    assert df.select(rollup(df.code, df.code.substr(9, 2))).first()[0] == expected


def test_rollup_vocabulary_is_16_names():
    assert len(ROLLUPS) == 16 and {r for r, _, _ in ROLLUP_RULES} < set(ROLLUPS)


# --- fallback for codes the dictionary lacks --------------------------------------------------

def test_codes_missing_from_the_dictionary_decode_from_the_description(spark, dictionary):
    rows = with_codes([
        # 01011100 "Placards and markings" is not in the NTSB dictionary (11 real findings).
        ("0101110014", "Aircraft-Aircraft handling/service-Placards and markings-(general)-Not serviced/maintained - F"),
        # Known hierarchy, modifier 27 missing from the dictionary (92 real findings).
        ("0106202027", "Aircraft-Aircraft oper/perf/capability-Performance/control parameters-Directional control-Not installed/available"),
        # A level name with a hyphen: 6 parts, so levels can't be trusted; modifier still parsed.
        ("0101110099", "Aircraft-Aircraft handling/service-Placards-and markings-(general)-Not specified"),
    ])
    got = {r.finding_no: r for r in silver_findings(bronze(spark, "Findings", rows), dictionary,
                                                    aircraft_for(spark)).collect()}
    placards, modifier_only, hyphen = got[1], got[2], got[3]
    assert [placards[c] for c in LEVELS] == ["Aircraft", "Aircraft handling/service",
                                             "Placards and markings", "(general)"]
    assert (placards.modifier_text, placards.decode_source, placards.rollup) == (
        "Not serviced/maintained", "description", "maintenance")
    assert modifier_only.subsection_text == "Directional control"     # from the dictionary
    assert (modifier_only.modifier_text, modifier_only.decode_source) == ("Not installed/available", "description")
    assert [hyphen[c] for c in LEVELS] == [None] * 4
    assert hyphen.modifier_text == "Not specified"


def test_duplicate_dictionary_keys_fail_instead_of_double_counting(spark, dictionary, findings):
    with pytest.raises(ValueError, match="data dictionary findings_code: duplicate keys"):
        silver_findings(bronze(spark, "Findings"), dictionary.unionByName(dictionary), aircraft_for(spark))
