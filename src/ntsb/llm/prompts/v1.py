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

# Keys must equal `ROLLUPS` (silver/findings.py); a test checks it. Checked against the full
# findings data (2026-12-01): each entry names the sections and subsections that hold most of the
# category's findings, e.g. dark night and carburetor-icing conditions are weather, fuel planning
# and preflight inspection are task performance, and a delayed or omitted action is a decision.
CATEGORY_GUIDE = {
    "aircraft_control_performance": "what the aircraft did: airspeed, altitude, directional control, descent "
                                    "rate, clearance, crosswind correction or other flight parameters not "
                                    "achieved or maintained; the aircraft's performance or capability exceeded",
    "aircraft_systems": "failure or malfunction of aircraft systems or hardware: landing gear and brakes, fuel "
                        "system hardware, flight controls, electrical, hydraulic, ice and rain protection, "
                        "instruments, equipment and furnishings",
    "aircraft_structure": "structural failure or damage that led to the accident: wings, fuselage, doors, "
                          "empennage, windows and windshield, nacelles, balloon envelope",
    "aircraft_powerplant": "a mechanical problem in the engine (reciprocating or turbine), engine fuel "
                           "control, ignition, engine controls, propeller or rotor system",
    "fuel_fluids": "fuel exhaustion, fuel starvation, fuel contamination or the wrong fuel; oil or other "
                   "fluid problems",
    "maintenance": "maintenance, inspection, repair or installation work on the aircraft, or what maintenance "
                   "personnel did; ground handling: parking and securing, towing, loading",
    "personnel_physical": "a person's physical state: impairment by alcohol, drugs or medication, "
                          "incapacitation, health, fatigue, sensory limitations",
    "personnel_attention_perception": "a person's attention, perception and mental state: distraction, not "
                                      "monitoring, lack of situational awareness, spatial disorientation or "
                                      "visual illusion, attitude such as complacency, emotional state",
    "personnel_experience_knowledge": "a person's experience, qualifications, knowledge or training",
    "personnel_decision": "a person's decisions and actions: poor decision making or judgment, not recognizing "
                          "a situation, an action performed incorrectly, done too late, not done at all or "
                          "forgotten, or the wrong action chosen",
    "personnel_task_performance": "how a person carried out a task: control of the aircraft, use of "
                                  "equipment, systems, checklists and procedures; planning and preparation "
                                  "(fuel planning, weather planning, weight and balance, performance "
                                  "calculations); preflight inspection; communication; workload management",
    "terrain_obstacles_surface": "terrain, objects and animals struck or encountered (trees, wires, fences, "
                                 "signs, birds, wildlife), and the runway or landing-area surface and its "
                                 "condition",
    "weather": "wind and gusts, turbulence, low ceiling, visibility or precipitation, convective weather; "
               "temperature and pressure effects (conditions conducive to carburetor or structural icing, "
               "high density altitude); light conditions (dark night, glare, flat light)",
    "organizational": "an operator's, company's, manufacturer's or regulator's role: policies and procedures, "
                      "oversight, training and safety programs, record keeping, aircraft design, manufacture "
                      "or certification",
    "undetermined": "the narrative states that the reason could not be determined",
    "other": "an issue that fits none of the other categories: airport facilities or design, air traffic "
             "control or operating procedures, communication systems, the cockpit workspace, time or "
             "operational pressures, an intentional act",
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
