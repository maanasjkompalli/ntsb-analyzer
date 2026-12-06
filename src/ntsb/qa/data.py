"""The app's numbers: pandas over the exported gold Parquet, no model involved (D-20, D-52).

For learning, the split this module enforces: the model plans a query and writes prose, but every
count, share and ranking the app shows is computed here from the NTSB's own coding. A language
model asked "what causes most landing accidents?" would answer from memory and could invent a
number; here it only chooses filters, and pandas does the arithmetic.

Counts are aircraft, not findings: an aircraft with three weather findings counts once. A share
is that count over the aircraft in the filter that have any finding on the chosen basis, since an
aircraft with no findings can't have a cause category.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ntsb.gold.facts import CAROL_SEARCH

APP_DATA = Path("data/app")
TABLES = ["accident_facts", "eval_metrics", "eval_confusion_phase", "eval_disagreements"]

# Readable names for the label codes.
CATEGORY_NAMES = {
    "aircraft_control_performance": "Aircraft control not maintained (airspeed, altitude, direction)",
    "aircraft_systems": "Aircraft system failure (gear, brakes, fuel system, controls, electrical)",
    "aircraft_structure": "Structural failure",
    "aircraft_powerplant": "Engine or propeller/rotor failure",
    "fuel_fluids": "Fuel exhaustion, starvation or contamination",
    "maintenance": "Maintenance and ground handling",
    "personnel_physical": "Pilot impairment, fatigue or medical",
    "personnel_attention_perception": "Distraction, disorientation, situational awareness",
    "personnel_experience_knowledge": "Experience, training or knowledge",
    "personnel_decision": "Decisions and actions (poor judgment, delayed or omitted action)",
    "personnel_task_performance": "Pilot task performance (aircraft handling, planning, checklists)",
    "terrain_obstacles_surface": "Terrain, obstacles, wildlife or runway surface",
    "weather": "Weather and light conditions",
    "organizational": "Operator, manufacturer or regulator",
    "undetermined": "Undetermined",
    "other": "Other (airport, ATC, workspace, intentional acts)",
}
ACFT_CATEGORIES = {  # dictionary meanings of acft_category (WSFT, PPAR, RCKT named from the codes)
    "AIR": "Airplane", "HELI": "Helicopter", "GLI": "Glider", "BALL": "Balloon", "WSFT": "Weight-shift",
    "GYRO": "Gyrocraft", "PPAR": "Powered parachute", "ULTR": "Ultralight", "PLFT": "Powered-lift",
    "BLIM": "Blimp", "RCKT": "Rocket", "UNK": "Unknown",
}
ENGINES = ["0", "1", "2", "3+"]
BASIS_COLUMN = {"any": "categories", "cause": "causes", "factor": "factors"}


@dataclass
class Filters:
    phase: str | None = None
    engines: str | None = None
    acft_category: str | None = None
    weather: str | None = None
    year_from: int | None = None
    year_to: int | None = None
    fatal_only: bool = False
    category: str | None = None  # restrict to accidents with this cause category
    basis: str = "any"  # any finding (all years), or by recorded role: cause / factor (2008-2020)


def load(directory: Path = APP_DATA) -> dict[str, pd.DataFrame]:
    """Every exported table that exists; the Eval tables are absent before the first eval."""
    return {t: pd.read_parquet(directory / t) for t in TABLES if (directory / t).exists()}


def apply_filters(facts: pd.DataFrame, f: Filters) -> pd.DataFrame:
    mask = pd.Series(True, index=facts.index)
    for col in ("phase", "engines", "acft_category", "weather"):
        if (value := getattr(f, col)) is not None:
            mask &= facts[col] == value
    if f.year_from is not None:
        mask &= facts["ev_year"] >= f.year_from
    if f.year_to is not None:
        mask &= facts["ev_year"] <= f.year_to
    if f.fatal_only:
        mask &= facts["inj_tot_f"].fillna(0) > 0
    if f.category is not None:
        mask &= facts[BASIS_COLUMN[f.basis]].map(lambda cats: f.category in set(cats))
    return facts[mask]


def rank_causes(filtered: pd.DataFrame, basis: str = "any", top_n: int = 5) -> pd.DataFrame:
    """Cause categories by number of aircraft, with the share of aircraft that have findings."""
    col = BASIS_COLUMN[basis]
    with_findings = filtered[filtered[col].map(len) > 0]
    counts = (with_findings[col].explode().value_counts()
              .rename_axis("category").reset_index(name="aircraft"))
    counts["share"] = counts["aircraft"] / len(with_findings) if len(with_findings) else 0.0
    counts["name"] = counts["category"].map(CATEGORY_NAMES)
    return counts.head(top_n)[["category", "name", "aircraft", "share"]]


def representatives(filtered: pd.DataFrame, category: str, basis: str = "any", n: int = 3) -> pd.DataFrame:
    """Example accidents for a category: those with a report link first, then the most recent."""
    col = BASIS_COLUMN[basis]
    rows = filtered[filtered[col].map(lambda cats: category in set(cats))]
    rows = rows.assign(_linked=rows["report_url"].notna())
    return rows.sort_values(["_linked", "ev_date"], ascending=False).head(n).drop(columns="_linked")


def link(row: pd.Series) -> str:
    """Markdown citation: the report when its link is verified (D-51), else the NTSB number and the
    CAROL search page to look it up."""
    if isinstance(row.get("report_url"), str):
        return f"[{row['ntsb_no']}]({row['report_url']})"
    return f"{row['ntsb_no']} (search on [CAROL]({CAROL_SEARCH}))"
