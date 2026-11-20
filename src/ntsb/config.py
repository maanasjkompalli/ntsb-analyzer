"""Environment config (conf/local.yaml, conf/databricks.yaml) and where each table lives (D-05)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

Config = dict[str, Any]


def load_config(path: str | Path) -> Config:
    config = yaml.safe_load(Path(path).read_text())
    if config.get("env") not in ("local", "databricks"):
        raise ValueError(f"{path}: env must be 'local' or 'databricks', got {config.get('env')!r}")
    return config


def table_target(config: Config, layer: str, table: str) -> str:
    """Where a table lives: a Unity Catalog name on Databricks (`ntsb.bronze.events`), or a
    Delta path locally that mirrors it (`./data/ntsb/bronze/events`)."""
    catalog, schema = config["catalog"], config["schemas"][layer]
    if config["env"] == "databricks":
        return f"{catalog}.{schema}.{table}"
    return f"{config['storage_root']}/{catalog}/{schema}/{table}"
