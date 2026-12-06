"""Computed numbers + example accidents -> a short cited answer (D-52).

The model writes prose only. It receives the question, the filters that were applied, the table
`qa.data` computed and a few example accidents with their citation links, and is told to use no
other numbers. The probable-cause text of the examples is included as context: showing it in the
app is allowed; it is only ever kept from the extraction model (D-10).
"""

from __future__ import annotations

from typing import Any

import anthropic
import pandas as pd

from ntsb.qa.data import ACFT_CATEGORIES, Filters, link
from ntsb.qa.planner import MODEL

SYSTEM = """You write short answers about NTSB aviation accident data for a general reader.
Use only the numbers in the table you are given; never compute, estimate or add other numbers.
Counts are aircraft. "Share" is the share of the filtered aircraft that have NTSB findings.
Cite example accidents only with the exact markdown citation given for each (keep the link).
Say what the filters were in plain words. Keep it under 150 words. If the table is empty, say \
that no accidents match the filters."""


def describe(f: Filters) -> str:
    parts = []
    if f.phase:
        parts.append(f"phase of flight: {f.phase.replace('_', ' ')}")
    if f.engines:
        parts.append(f"engines: {f.engines}")
    if f.acft_category:
        parts.append(f"aircraft: {ACFT_CATEGORIES.get(f.acft_category, f.acft_category)}")
    if f.weather:
        parts.append(f"weather: {f.weather.upper()}")
    if f.year_from or f.year_to:
        parts.append(f"years: {f.year_from or 2008} to {f.year_to or 'now'}")
    if f.fatal_only:
        parts.append("fatal accidents only")
    if f.category:
        parts.append(f"cause category: {f.category}")
    basis = {"any": "all NTSB findings", "cause": "findings coded as causes (2008-2020)",
             "factor": "findings coded as contributing factors (2008-2020)"}[f.basis]
    return "; ".join(parts + [f"counting {basis}"])


def answer_prompt(question: str, f: Filters, total: int, table: pd.DataFrame,
                  examples: dict[str, pd.DataFrame]) -> str:
    lines = [f"Question: {question}", f"Filters: {describe(f)}", f"Aircraft matching the filters: {total}", "",
             "Table (computed from the data):"]
    lines += [f"- {r.name}: {r.aircraft} aircraft ({r.share:.0%})" for r in table.itertuples()] or ["(empty)"]
    for category, rows in examples.items():
        lines += ["", f"Example accidents for {category}:"]
        for _, r in rows.iterrows():
            cause = (r.get("narr_cause") or "").strip().replace("\n", " ")
            lines.append(f"- {link(r)}: {r['ev_date']}, {r['ev_city']}, {r['ev_state']}; "
                         f"{r['acft_make']} {r['acft_model']}. NTSB probable cause: {cause[:400] or 'n/a'}")
    return "\n".join(lines)


def write_answer(prompt: str, client: Any = None) -> str:
    client = client or anthropic.Anthropic()
    response = client.messages.create(
        model=MODEL, max_tokens=4000, output_config={"effort": "low"},
        system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": prompt}],
    )
    if response.stop_reason != "end_turn":
        raise RuntimeError(f"answer stopped: {response.stop_reason}")
    return "".join(b.text for b in response.content if b.type == "text")
