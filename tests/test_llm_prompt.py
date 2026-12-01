"""Extraction schema, prompt v1 and the input guard (D-10, D-44)."""

from datetime import datetime

from conftest import load_avall_fixture
from ntsb.bronze.write import to_bronze_df
from ntsb.llm.inputs import INPUT_COLUMNS, extraction_input
from ntsb.llm.prompts.v1 import CATEGORY_GUIDE, PHASE_GUIDE, SYSTEM, user_message
from ntsb.llm.schema import EXTRACTION_SCHEMA, WEATHER_LABELS
from ntsb.silver.findings import ROLLUPS
from ntsb.silver.narratives import silver_narratives
from ntsb.silver.phase import PHASES

TS = datetime(2026, 11, 20, 16, 0, 0)


def test_schema_uses_the_silver_label_sets():
    props = EXTRACTION_SCHEMA["properties"]
    assert props["phase_of_flight"]["enum"] == PHASES
    assert props["weather_condition"]["enum"] == WEATHER_LABELS == ["imc", "unknown", "vmc"]
    assert props["contributing_factors"]["items"]["properties"]["category"]["enum"] == ROLLUPS


def test_schema_objects_are_closed_and_fully_required():
    """Structured outputs needs every object to list all its properties as required and to set
    additionalProperties false."""
    def objects(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                yield node
            for value in node.values():
                yield from objects(value)
        elif isinstance(node, list):
            for value in node:
                yield from objects(value)

    found = list(objects(EXTRACTION_SCHEMA))
    assert len(found) == 2  # the whole answer and one contributing factor
    for obj in found:
        assert obj["additionalProperties"] is False
        assert sorted(obj["required"]) == sorted(obj["properties"])


def test_every_label_is_defined_in_the_prompt():
    assert set(PHASE_GUIDE) == set(PHASES)
    assert set(CATEGORY_GUIDE) == set(ROLLUPS)
    for label in [*PHASES, *ROLLUPS, *WEATHER_LABELS]:
        assert label in SYSTEM


def test_input_keeps_only_keys_and_factual_text(spark):
    """Whatever else the narratives table carries (analysis, probable cause, coded fields), the
    extraction input has only the fixed columns."""
    df = spark.createDataFrame(
        [("e1", 1, "Factual.", "Analysis.", "Cause.", "C", "landing")],
        "ev_id string, Aircraft_Key long, narr_factual string, narr_accf string, narr_cause string, "
        "Cause_Factor string, phase string",
    )
    assert extraction_input(df).columns == INPUT_COLUMNS == ["ev_id", "Aircraft_Key", "narr_factual"]


def test_input_drops_rows_without_factual_text(spark):
    df = spark.createDataFrame([("e1", 1, "Text."), ("e2", 1, None), ("e3", 1, " \n\t")],
                               "ev_id string, Aircraft_Key long, narr_factual string")
    assert [r.ev_id for r in extraction_input(df).collect()] == ["e1"]


def test_probable_cause_never_reaches_the_prompt(spark):
    """The real path on the real fixture narratives: silver -> extraction input -> full prompt.

    Each prompt must contain the factual text (the model gets what it should read) and must not
    contain the probable cause. Rows whose cause is already quoted inside `narr_factual` are
    skipped: there the allowed text itself contains it, which is `leak_flag`'s job (D-40), not
    this guard's. Passes trivially today, since `user_message` takes only the narrative; it is
    here to fail if the prompt is ever built from more of the row.
    """
    bronze = to_bronze_df(spark, "narratives", load_avall_fixture("narratives"), "avall.zip", TS)
    narratives = silver_narratives(bronze)
    causes = {(r.ev_id, r.Aircraft_Key): r.narr_cause for r in narratives.collect()}
    rows = extraction_input(narratives).collect()
    checked = 0
    for r in rows:
        prompt = SYSTEM + user_message(r.narr_factual)
        assert r.narr_factual in prompt
        cause = (causes[(r.ev_id, r.Aircraft_Key)] or "").strip()
        if cause and cause not in r.narr_factual:
            assert cause not in prompt
            checked += 1
    # Guards against a vacuous pass: the check above must have run on at least one row.
    assert checked
