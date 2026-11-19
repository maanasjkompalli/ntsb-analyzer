"""read_mdb tests. The real avall.mdb is too large to keep locally (D-29), so access-parser is
replaced by an in-memory stand-in; access-parser itself was verified on Databricks (D-30)."""

from collections import defaultdict
from datetime import datetime

import pytest

from ntsb.bronze import mdb


class InMemoryAccessParser:
    """Stands in for access_parser.AccessParser, serving tables from memory instead of a file.
    Same interface read_mdb uses: `catalog` maps table names to offsets, and `parse_table`
    returns a defaultdict(list) of columns."""

    tables = {
        "events": {"ev_id": ["20080107X00026", "20080211X00175"],
                   "ev_date": [datetime(2008, 1, 7), datetime(2008, 2, 11)]},
        "aircraft": {"ev_id": ["20080107X00026", "20080107X00026"], "Aircraft_Key": [1, 2]},
        "Occurrences": {"ev_id": [], "Occurrence_Code": []},
        "MSysObjects": {"Name": ["events"]},
    }

    def __init__(self, path):
        self.path = path
        self.catalog = {name: i for i, name in enumerate(self.tables)}
        self.parsed = []

    def parse_table(self, name):
        self.parsed.append(name)
        return defaultdict(list, {k: list(v) for k, v in self.tables[name].items()})


@pytest.fixture
def parsers(monkeypatch):
    """Route read_mdb to InMemoryAccessParser; returns the parsers it creates."""
    created = []

    def make(path):
        parser = InMemoryAccessParser(path)
        created.append(parser)
        return parser

    monkeypatch.setattr(mdb, "AccessParser", make)
    return created


def test_reads_all_ntsb_tables_sorted_without_system_tables(parsers):
    result = dict(mdb.read_mdb("avall.mdb"))
    assert list(result) == ["Occurrences", "aircraft", "events"]
    assert result["aircraft"] == {"ev_id": ["20080107X00026", "20080107X00026"], "Aircraft_Key": [1, 2]}


def test_values_come_through_unchanged(parsers):
    events = dict(mdb.read_mdb("avall.mdb", ["events"]))["events"]
    assert events["ev_date"] == [datetime(2008, 1, 7), datetime(2008, 2, 11)]


def test_empty_table_keeps_its_columns(parsers):
    occ = dict(mdb.read_mdb("avall.mdb", ["Occurrences"]))["Occurrences"]
    assert occ == {"ev_id": [], "Occurrence_Code": []}


def test_returns_plain_dict_so_missing_columns_raise(parsers):
    events = dict(mdb.read_mdb("avall.mdb", ["events"]))["events"]
    assert type(events) is dict
    with pytest.raises(KeyError):
        events["ev_idd"]


def test_selected_tables_only_and_lazily(parsers):
    it = mdb.read_mdb("avall.mdb", ["events", "aircraft"])
    name, _ = next(it)
    assert name == "events"
    assert parsers[0].parsed == ["events"]  # aircraft not read yet
    assert [n for n, _ in it] == ["aircraft"]


def test_unknown_table_raises_before_reading(parsers):
    with pytest.raises(KeyError, match="narrative"):
        list(mdb.read_mdb("avall.mdb", ["events", "narrative"]))
    assert parsers[0].parsed == []


def test_system_table_cannot_be_requested(parsers):
    with pytest.raises(KeyError, match="MSysObjects"):
        list(mdb.read_mdb("avall.mdb", ["MSysObjects"]))


def test_ragged_columns_raise(parsers, monkeypatch):
    monkeypatch.setitem(InMemoryAccessParser.tables, "events", {"ev_id": ["a", "b"], "ev_date": [None]})
    with pytest.raises(ValueError, match="different lengths"):
        list(mdb.read_mdb("avall.mdb", ["events"]))
