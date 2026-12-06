"""Question -> query plan: the model picks filters from a fixed menu (D-52).

The plan schema's enums are the real label values (phases, engine groups, aircraft categories,
weather, cause categories), sent as a structured output, so the model can only choose filters
that exist in the data. It never sees the data or computes anything; `qa.data` does that.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import anthropic

from ntsb.qa.data import ACFT_CATEGORIES, ENGINES, Filters
from ntsb.silver.findings import ROLLUPS
from ntsb.silver.phase import PHASES

MODEL = "claude-haiku-5-5"  # cheap and fast: about $0.0005 per question (D-47 budget)
INTENTS = ["rank_causes", "count_accidents", "unsupported"]


def nullable(values: list[Any], kind: str = "string") -> dict:
    return {"anyOf": [{"type": kind, "enum": values}, {"type": "null"}]}


PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": INTENTS},
        "phase": nullable(PHASES),
        "engines": nullable(ENGINES),
        "acft_category": nullable(list(ACFT_CATEGORIES)),
        "weather": nullable(["vmc", "imc"]),
        "year_from": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "year_to": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "fatal_only": {"type": "boolean"},
        "category": nullable(ROLLUPS),
        "basis": {"type": "string", "enum": ["any", "cause", "factor"]},
    },
    "required": ["intent", "phase", "engines", "acft_category", "weather", "year_from", "year_to",
                 "fatal_only", "category", "basis"],
    "additionalProperties": False,
}

SYSTEM = f"""You turn a question about US civil aviation accidents (NTSB data, 2008 to now) into \
a query plan. You do not answer the question; another step computes the numbers.

intent: rank_causes for questions about causes, factors or why accidents happen; count_accidents \
for how many / how often; unsupported if the question can't be answered from accident counts and \
NTSB cause categories (say a question about a specific person, or a prediction).
Filters (null when the question doesn't mention them):
- phase: one of {", ".join(PHASES)}. "Taking off" is takeoff, "on approach" is approach, \
"touchdown" or "rollout" is landing.
- engines: "0", "1", "2" or "3+". Single-engine is "1", twin is "2".
- acft_category: {", ".join(f"{k} ({v})" for k, v in ACFT_CATEGORIES.items())}. "Planes" is AIR.
- weather: vmc (visual conditions) or imc (instrument conditions, clouds, low visibility).
- year_from / year_to: inclusive years.
- fatal_only: true for fatal accidents only.
- category: a cause category when the question is about one (e.g. fuel exhaustion is \
fuel_fluids, engine failure is aircraft_powerplant): {", ".join(ROLLUPS)}.
- basis: any (every NTSB finding, all years) unless the question asks specifically for causes as \
opposed to contributing factors: then cause or factor (recorded only for 2008-2020)."""


@dataclass
class Plan:
    intent: str
    filters: Filters


def plan_request(question: str) -> dict[str, Any]:
    return {
        "model": MODEL,
        "max_tokens": 4000,
        "system": [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": question}],
        "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": PLAN_SCHEMA}},
    }


def to_plan(answer: dict[str, Any]) -> Plan:
    fields = {k: answer[k] for k in ("phase", "engines", "acft_category", "weather", "year_from", "year_to",
                                     "fatal_only", "category", "basis")}
    return Plan(intent=answer["intent"], filters=Filters(**fields))


def plan(question: str, client: Any = None) -> Plan:
    client = client or anthropic.Anthropic()
    response = client.messages.create(**plan_request(question))
    if response.stop_reason != "end_turn":
        raise RuntimeError(f"planner stopped: {response.stop_reason}")
    return to_plan(json.loads(next(b.text for b in response.content if b.type == "text")))
