"""The shape of the extraction model's answer: a JSON schema in the eval's vocabulary (D-09, D-44).

For learning: the model's answers are *predictions*; the NTSB's coding built in silver is the
*labels* (the answer key). The eval compares them row by row, which only means something if
both use one vocabulary. So every enum here is imported from the silver module that builds the
matching label (`PHASES`, `WEATHER`, `ROLLUPS`) instead of being retyped: if a silver label set
changes, the schema changes with it.

    schema field                        graded against (silver label)
    phase_of_flight                     flight_phase.phase            single-label (D-14)
    weather_condition                   events.weather                single-label
    engine_count                        aircraft.num_eng              single-label
    contributing_factors[].category     findings_normalized.rollup    multi-label (D-15)
    contributing_factors[].role         findings_normalized.role      2008-2020 only (D-41)

`evidence` (a verbatim quote per factor) and `confidence` are not compared with a label: the
first lets the eval check a factor is grounded in the text and shows *why* during the manual
review (D-16); the second lets it check calibration (are "high" answers right more often?).

The schema is sent with every request as a structured output (`output_config.format`), so the
API guarantees a successful answer parses and uses only these values. `silver.extractions` holds
these fields plus the keys and provenance the job adds (`model`, `prompt_version`, ...).
"""

from __future__ import annotations

from typing import Any

from ntsb.silver.events import WEATHER
from ntsb.silver.findings import ROLLUPS
from ntsb.silver.phase import PHASES

WEATHER_LABELS = sorted(set(WEATHER.values()))  # imc, unknown, vmc
ROLES = ["cause", "factor"]
CONFIDENCE = ["low", "medium", "high"]

# Two levels of one answer. EXTRACTION_SCHEMA is the whole answer for one narrative (one row per
# aircraft in silver.extractions). FACTOR_SCHEMA is a single record inside it: one contributing
# factor, an item of the `contributing_factors` list. The nesting follows the label types:
# phase, weather and engine count are single-label (one value per aircraft, like
# silver.flight_phase), while factors are multi-label (zero or more per aircraft, each with its own
# category, role and evidence, like the rows of silver.findings_normalized). The eval compares the
# top-level fields directly and explodes the list to one row per factor. FACTOR_SCHEMA is a
# separate name only for readability: Python embeds it below, and the API receives one schema.
FACTOR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": ROLLUPS},
        "role": {"type": "string", "enum": ROLES},
        "evidence": {"type": "string"},
    },
    "required": ["category", "role", "evidence"],
    "additionalProperties": False,
}

EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "phase_of_flight": {"type": "string", "enum": PHASES},
        "weather_condition": {"type": "string", "enum": WEATHER_LABELS},
        # null: the narrative doesn't say. 0 is a real answer (gliders, balloons).
        "engine_count": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "contributing_factors": {"type": "array", "items": FACTOR_SCHEMA},
        "confidence": {"type": "string", "enum": CONFIDENCE},
    },
    "required": ["phase_of_flight", "weather_condition", "engine_count", "contributing_factors", "confidence"],
    "additionalProperties": False,
}
