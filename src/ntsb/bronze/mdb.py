"""Read tables out of the NTSB Access database (`avall.mdb`) with access-parser (D-28, D-30).

Pure Python, so the same code runs locally and on Databricks serverless. This module only
reads: it returns each table as columns of the Python values access-parser decodes (str, int,
float, bool, datetime, None), unchanged. Writing to bronze is a separate step.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

from access_parser import AccessParser

Columns = dict[str, list[Any]]


def list_tables(parser: AccessParser) -> list[str]:
    """NTSB tables in the database, sorted.

    Access system tables (`MSys*`: object list, permissions, saved queries) describe the file,
    not the data. access-parser keeps `MSysObjects` in its catalog for its own use, so it is
    filtered out here.
    """
    return sorted(name for name in parser.catalog if not name.startswith("MSys"))


def read_table(parser: AccessParser, name: str) -> Columns:
    """One table as `{column: [values...]}`, with every column the same length.

    Returns a plain dict: access-parser returns a defaultdict, which would silently create an
    empty column when a misspelled column name is looked up.
    """
    columns = dict(parser.parse_table(name))
    lengths = {len(values) for values in columns.values()}
    if len(lengths) > 1:
        raise ValueError(f"table {name!r} has columns of different lengths: {sorted(lengths)}")
    return columns


def read_mdb(path: str, tables: Iterable[str] | None = None) -> Iterator[tuple[str, Columns]]:
    """Yield `(table_name, columns)` for each table, one table at a time to bound memory.

    `tables` limits the read to those names (exact match); by default every NTSB table is read.
    An unknown name raises before anything is read.
    """
    parser = AccessParser(path)
    available = list_tables(parser)
    if tables is None:
        selected = available
    else:
        selected = list(tables)
        missing = sorted(set(selected) - set(available))
        if missing:
            raise KeyError(f"tables not in {path}: {missing}; available: {available}")
    for name in selected:
        yield name, read_table(parser, name)
