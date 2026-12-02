"""Claude as the extraction model: one narrative in, one result out (D-13, D-44, D-45, D-47).

`ClaudeExtractor.extract(narrative)` sends the fixed system prompt plus the narrative, with the
answer schema as a structured output, and returns an `Extraction`: the parsed answer, or an
error saying why there is none. The job (next step) calls it once per row and stores every
result, successes and failures alike, so a gap in `silver.extractions` is always explained.

For learning, how failures are split:
- Per-row failures are recorded and the run goes on: a refusal, an answer cut off at
  `max_tokens`, a rate limit or server error that outlasted the SDK's retries, a dropped
  connection. A re-run retries only these rows.
- Setup failures stop the run (`FATAL`): a bad key, a missing permission, an unknown model, or a
  request the API rejects as malformed. These would fail every row the same way, so recording
  1,500 identical errors would only hide the one real problem.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import anthropic

from ntsb.llm.prompts import v1 as prompt
from ntsb.llm.schema import EXTRACTION_SCHEMA

# Haiku 5.5 fits the ~$5/month budget: about $1 for the 1,500-row sample versus ~$35 on Opus 5.5
# (D-47). It has no server-side refusal fallback, so a refusal is a per-row error and every
# stored answer comes from this one model.
MODEL = "claude-haiku-5-5"
# Effort sets how much the model thinks before answering (thinking is on by default on Haiku 5.5).
# Its default is medium; it is set explicitly so a change of API default can't silently change
# the run. A prompt version can be compared at another effort later.
EFFORT = "medium"
# Ceiling for thinking plus the answer. The answer is a few hundred tokens; the rest is room to
# think. Hitting it is recorded as a per-row error, never a truncated answer.
MAX_TOKENS = 16000
MAX_RETRIES = 5  # SDK retries with backoff on 408/409/429/5xx and connection errors (default 2)

FATAL = (anthropic.AuthenticationError, anthropic.PermissionDeniedError,
         anthropic.NotFoundError, anthropic.BadRequestError)


@dataclass
class Extraction:
    """One narrative's result. Exactly one of `answer` and `error` is set."""
    answer: dict[str, Any] | None
    error: str | None
    stop_reason: str | None = None
    served_model: str | None = None
    input_tokens: int | None = None  # uncached input only
    cache_write_tokens: int | None = None
    cache_read_tokens: int | None = None
    output_tokens: int | None = None  # thinking + answer
    request_id: str | None = None


def request_params(narrative: str) -> dict[str, Any]:
    """The full request for one narrative. The narrative is the only per-row content (D-10)."""
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        # Identical for every request, so it is cached after the first: later requests pay
        # about 5% of the input price for it.
        "system": [{"type": "text", "text": prompt.SYSTEM, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": prompt.user_message(narrative)}],
        "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": EXTRACTION_SCHEMA}},
    }


class ClaudeExtractor:
    model = MODEL
    prompt_version = prompt.PROMPT_VERSION

    def __init__(self, api_key: str | None = None, client: Any = None):
        """`api_key` defaults to `ANTHROPIC_API_KEY`; `client` replaces the SDK client in tests."""
        self.client = client or anthropic.Anthropic(api_key=api_key, max_retries=MAX_RETRIES)

    def extract(self, narrative: str) -> Extraction:
        try:
            response = self.client.messages.create(**request_params(narrative))
        except FATAL:
            raise
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
            return Extraction(answer=None, error=f"{type(e).__name__}: {e}")

        usage = response.usage
        meta = {
            "stop_reason": response.stop_reason,
            "served_model": response.model,
            "input_tokens": usage.input_tokens,
            "cache_write_tokens": usage.cache_creation_input_tokens,
            "cache_read_tokens": usage.cache_read_input_tokens,
            "output_tokens": usage.output_tokens,
            "request_id": getattr(response, "_request_id", None),
        }
        if response.stop_reason != "end_turn":
            # refusal (with a category), or max_tokens: no complete answer to store.
            details = getattr(response, "stop_details", None)
            category = f" ({details.category})" if details is not None and details.category else ""
            return Extraction(answer=None, error=f"stop_reason {response.stop_reason}{category}", **meta)
        text = next(b.text for b in response.content if b.type == "text")
        return Extraction(answer=json.loads(text), error=None, **meta)
