"""Prompt v1: read one factual narrative, answer in the `EXTRACTION_SCHEMA` vocabulary (D-44).

The system prompt is the same for every request (so it can be cached); the narrative goes in the
user message. The guides below define each label in general terms, written from the NTSB code
hierarchy each label rolls up (`ROLLUP_RULES`, `PHASE_RANGES`). They describe the vocabulary,
never a particular accident, so they carry no answer for any row.
"""

from __future__ import annotations

PROMPT_VERSION = "v1"

# Keys must equal `PHASES` (silver/phase.py); a test checks it.
PHASE_GUIDE = {
    "standing": "before flight or parked: preflight, engine start, run-up while stationary, pushback or towing",
    "taxi": "moving on the ground under its own power before takeoff or after landing",
    "takeoff": "takeoff roll and liftoff, including a rejected takeoff",
    "initial_climb": "climb after liftoff until leaving the traffic pattern or departure area",
    "enroute": "climb to cruise, cruise, descent from cruise, holding",
    "maneuvering": "low-altitude or deliberate maneuvering: aerial application, aerobatics, low passes, "
                   "hover, banner towing, sightseeing turns",
    "approach": "approach to land, IFR or VFR traffic pattern, including a go-around",
    "landing": "flare, touchdown and landing roll, including a landing aborted after touchdown",
    "emergency_descent": "an emergency descent or autorotation",
    "uncontrolled_descent": "an uncontrolled descent after control was lost in flight",
    "other": "a phase that fits none of the others",
    "unknown": "the narrative does not establish the phase",
}

# Keys must equal `ROLLUPS` (silver/findings.py); a test checks it.
CATEGORY_GUIDE = {
    "aircraft_control_performance": "what the aircraft did: airspeed, altitude, directional control, descent "
                                    "rate, clearance, crosswind correction or other flight parameters not "
                                    "achieved or maintained; aircraft performance or capability exceeded",
    "aircraft_systems": "failure or malfunction of aircraft systems or hardware: flight controls, landing "
                        "gear, brakes, electrical, hydraulic, fuel system hardware, instruments, avionics",
    "aircraft_structure": "fuselage, wings, empennage, doors, windows: structural failure or damage that led "
                          "to the accident",
    "aircraft_powerplant": "engine, propeller or rotor system failure or malfunction (mechanical cause)",
    "fuel_fluids": "fuel exhaustion, fuel starvation, fuel contamination or the wrong fuel; oil or other "
                   "fluid problems",
    "maintenance": "maintenance, inspection, installation or servicing of the aircraft, or actions of "
                   "maintenance personnel",
    "personnel_physical": "a person's physical state: impairment, alcohol or drugs, incapacitation, fatigue, "
                          "medical condition",
    "personnel_attention_perception": "a person's attention or perception: distraction, lack of situational "
                                      "awareness, spatial disorientation, not seeing or monitoring",
    "personnel_experience_knowledge": "a person's experience, training, knowledge or proficiency",
    "personnel_decision": "a person's decisions and judgment: continuing into bad weather, the decision to "
                          "take off, land or go around, fuel planning choices, risk assessment",
    "personnel_task_performance": "how a person carried out a task: control of the aircraft, use of "
                                  "checklists, equipment or information, planning, communication, "
                                  "following procedures or instructions",
    "terrain_obstacles_surface": "terrain, obstacles (wires, trees, structures) and runway or landing-area "
                                 "surface and condition",
    "weather": "wind, gusts, turbulence, icing, low ceiling or visibility, density altitude, thunderstorms, "
               "other weather phenomena",
    "organizational": "an operator's, company's or regulator's policies, procedures, oversight, training "
                      "programs or safety programs",
    "undetermined": "the narrative states that the reason could not be determined",
    "other": "a contributing issue that fits none of the other categories, such as lighting or the task "
             "environment",
}


def _guide(entries: dict[str, str]) -> str:
    return "\n".join(f"- {label}: {meaning}" for label, meaning in entries.items())


SYSTEM = f"""You read the factual narrative of one aviation accident or incident investigated by the \
NTSB and record what it shows in a fixed vocabulary. Use only what the narrative states or clearly \
implies; do not guess beyond it.

phase_of_flight: the phase in which the accident's defining event happened, meaning the event that \
best characterizes the accident (an engine power loss, a loss of control, a runway excursion), not \
the phase in which the aircraft came to rest. An engine that quits in cruise followed by a forced \
landing is enroute. One of:
{_guide(PHASE_GUIDE)}

weather_condition: vmc (visual meteorological conditions) or imc (instrument meteorological \
conditions) at the accident site, as stated or as clearly described; unknown if the narrative does \
not establish it.

engine_count: the number of engines on the accident aircraft, as stated or as implied by its make \
and model; 0 for gliders and balloons; null if it cannot be determined.

contributing_factors: every issue that the narrative's facts show caused or contributed to the \
accident, each with a category, a role and evidence. role is cause for an issue that directly led to \
the accident, factor for one that contributed to it. evidence is a short quote copied exactly from \
the narrative that supports the entry; leave out any issue you cannot support with a quote. Use \
several entries when several issues apply; the same category may appear twice with different \
evidence. A loss of control usually involves two categories: what the aircraft did \
(aircraft_control_performance) and how the pilot handled it (personnel_task_performance). \
Categories:
{_guide(CATEGORY_GUIDE)}

confidence: high if the narrative clearly supports your answers, medium if some required judgment, \
low if the narrative is thin or ambiguous."""


def user_message(narrative: str) -> str:
    """The user turn for one narrative. It takes the narrative text only, by design (D-10): no row,
    key or other column can reach the prompt through this function."""
    return f"<narrative>\n{narrative}\n</narrative>"
