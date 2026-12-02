"""ClaudeExtractor against a fake client: the request it sends and how it records each outcome.
No network: the fake stands in for `client.beta.messages.create`."""

import json
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from ntsb.llm.prompts.v1 import SYSTEM, user_message
from ntsb.llm.providers.anthropic import MODEL, ClaudeExtractor
from ntsb.llm.schema import EXTRACTION_SCHEMA

ANSWER = {
    "phase_of_flight": "landing",
    "weather_condition": "vmc",
    "engine_count": 1,
    "contributing_factors": [{"category": "weather", "role": "factor", "evidence": "a gusting crosswind"}],
    "confidence": "high",
}
REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def response(stop_reason="end_turn", text=json.dumps(ANSWER), category=None, model=MODEL):
    return SimpleNamespace(
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category=category) if stop_reason == "refusal" else None,
        model=model,
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=900, cache_read_input_tokens=1500, output_tokens=300),
        _request_id="req_1",
    )


class FakeClient:
    """Records each request and returns (or raises) the given outcome."""

    def __init__(self, outcome):
        self.requests = []
        self.outcome = outcome
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **params):
        self.requests.append(params)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def test_request_sends_the_narrative_and_nothing_else_per_row():
    client = FakeClient(response())
    ClaudeExtractor(client=client).extract("The pilot reported a gusting crosswind.")
    (req,) = client.requests
    assert req["model"] == MODEL == "claude-opus-5-5"
    assert req["system"][0]["text"] == SYSTEM
    assert req["messages"] == [{"role": "user", "content": user_message("The pilot reported a gusting crosswind.")}]
    assert req["output_config"]["format"] == {"type": "json_schema", "schema": EXTRACTION_SCHEMA}


def test_system_prompt_is_the_same_for_every_row():
    """Caching needs an identical prefix: only the user message may differ between rows."""
    client = FakeClient(response())
    extractor = ClaudeExtractor(client=client)
    extractor.extract("First narrative.")
    extractor.extract("Second narrative.")
    a, b = client.requests
    assert {k: v for k, v in a.items() if k != "messages"} == {k: v for k, v in b.items() if k != "messages"}


def test_answer_is_parsed_with_usage_and_served_model():
    result = ClaudeExtractor(client=FakeClient(response())).extract("Narrative.")
    assert result.answer == ANSWER and result.error is None
    assert (result.served_model, result.input_tokens, result.cache_read_tokens, result.output_tokens) == \
        (MODEL, 900, 1500, 300)


def test_fallback_answer_records_the_model_that_served_it():
    result = ClaudeExtractor(client=FakeClient(response(model="claude-opus-4-8"))).extract("Narrative.")
    assert result.answer == ANSWER and result.served_model == "claude-opus-4-8"


@pytest.mark.parametrize("stop_reason, category, error", [
    ("refusal", "cyber", "stop_reason refusal (cyber)"),
    ("refusal", None, "stop_reason refusal"),
    ("max_tokens", None, "stop_reason max_tokens"),
])
def test_incomplete_answers_are_recorded_as_errors(stop_reason, category, error):
    result = ClaudeExtractor(client=FakeClient(response(stop_reason, "{", category))).extract("Narrative.")
    assert result.answer is None and result.error == error and result.stop_reason == stop_reason


@pytest.mark.parametrize("exc", [
    anthropic.RateLimitError("rate limited", response=httpx2.Response(429, request=REQUEST), body=None),
    anthropic.InternalServerError("overloaded", response=httpx2.Response(529, request=REQUEST), body=None),
    anthropic.APIConnectionError(request=REQUEST),
])
def test_transient_failures_after_retries_are_recorded_per_row(exc):
    result = ClaudeExtractor(client=FakeClient(exc)).extract("Narrative.")
    assert result.answer is None and result.error.startswith(type(exc).__name__)


@pytest.mark.parametrize("exc", [
    anthropic.AuthenticationError("bad key", response=httpx2.Response(401, request=REQUEST), body=None),
    anthropic.BadRequestError("bad schema", response=httpx2.Response(400, request=REQUEST), body=None),
])
def test_setup_failures_stop_the_run(exc):
    with pytest.raises(type(exc)):
        ClaudeExtractor(client=FakeClient(exc)).extract("Narrative.")
