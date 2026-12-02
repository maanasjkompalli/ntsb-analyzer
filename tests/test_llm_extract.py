"""The extraction job against local Delta tables and a fake extractor (no API calls, no cost)."""

import threading

import anthropic
import httpx2
import pytest

from ntsb.llm.extract import estimated_cost, latest_answers, run_extraction
from ntsb.llm.providers.anthropic import Extraction

ANSWER = {"phase_of_flight": "landing", "weather_condition": "vmc", "engine_count": 1,
          "contributing_factors": [{"category": "weather", "role": "factor", "evidence": "gusts"}],
          "confidence": "high"}


class FakeExtractor:
    """Answers every narrative, except those listed in `fail`; records what it was sent."""
    model = "claude-haiku-5-5"
    prompt_version = "v1"

    def __init__(self, fail=(), raise_on=None):
        self.sent, self.fail, self.raise_on = [], set(fail), raise_on
        self.lock = threading.Lock()

    def extract(self, narrative):
        with self.lock:
            self.sent.append(narrative)
        if narrative == self.raise_on:
            request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
            raise anthropic.AuthenticationError("bad key", response=httpx2.Response(401, request=request), body=None)
        if narrative in self.fail:
            return Extraction(answer=None, error="RateLimitError: rate limited",
                              input_tokens=600, cache_write_tokens=0, cache_read_tokens=0, output_tokens=0)
        return Extraction(answer=ANSWER, error=None, stop_reason="end_turn", served_model=self.model,
                          input_tokens=600, cache_write_tokens=0, cache_read_tokens=1500, output_tokens=1000)


@pytest.fixture
def config(spark, tmp_path):
    """Silver narratives for 4 aircraft (one without text) and a sample of 3 of them."""
    config = {"env": "local", "storage_root": str(tmp_path), "catalog": "ntsb", "schemas": {"silver": "silver"}}
    root = tmp_path / "ntsb" / "silver"
    spark.createDataFrame(
        [("e1", 1, "Narrative one.", "Cause one."), ("e2", 1, "Narrative two.", "Cause two."),
         ("e3", 1, "Narrative three.", None), ("e4", 1, None, None)],
        "ev_id string, Aircraft_Key long, narr_factual string, narr_cause string",
    ).write.format("delta").save(str(root / "narratives"))
    spark.createDataFrame([("e1", 1), ("e2", 1), ("e4", 1)], "ev_id string, Aircraft_Key long") \
        .write.format("delta").save(str(root / "extraction_sample"))
    return config


def extractions(spark, config):
    return spark.read.format("delta").load(f"{config['storage_root']}/ntsb/silver/extractions")


def test_extracts_sampled_rows_with_text_and_sends_only_the_narrative(spark, config):
    fake = FakeExtractor()
    summary = run_extraction(spark, config, fake, workers=2)
    assert sorted(fake.sent) == ["Narrative one.", "Narrative two."]  # e3 not sampled, e4 no text
    assert summary["written"] == summary["answered"] == 2
    row = extractions(spark, config).where("ev_id = 'e1'").first()
    assert (row.phase_of_flight, row.engine_count, row.contributing_factors[0].category) == ("landing", 1, "weather")
    assert row.model == "claude-haiku-5-5" and row.prompt_version == "v1" and len(row.input_hash) == 64


def test_rerun_skips_answered_rows_and_retries_failures(spark, config):
    run_extraction(spark, config, FakeExtractor(fail={"Narrative two."}), workers=2)
    again = FakeExtractor()
    summary = run_extraction(spark, config, again, workers=2)
    assert again.sent == ["Narrative two."]  # only the failed row costs a second call
    assert summary["pending_before"] == 1
    assert extractions(spark, config).count() == 3  # both attempts for e2 are kept
    assert run_extraction(spark, config, FakeExtractor(), workers=2)["pending_before"] == 0


def test_failures_are_stored_with_their_reason(spark, config):
    summary = run_extraction(spark, config, FakeExtractor(fail={"Narrative two."}), workers=2)
    assert summary["errors"] == {"RateLimitError": 1}
    row = extractions(spark, config).where("ev_id = 'e2'").first()
    assert row.error.startswith("RateLimitError") and row.phase_of_flight is None and row.contributing_factors is None


def test_limit_caps_the_rows_called(spark, config):
    fake = FakeExtractor()
    assert run_extraction(spark, config, fake, limit=1, workers=2)["written"] == 1
    assert len(fake.sent) == 1


def test_setup_failure_stops_the_run_and_keeps_finished_rows(spark, config):
    with pytest.raises(anthropic.AuthenticationError):
        run_extraction(spark, config, FakeExtractor(raise_on="Narrative two."), workers=1, chunk=1)
    # workers=1 sends rows in key order: e1 is answered and written before e2 fails.
    assert [r.ev_id for r in extractions(spark, config).collect()] == ["e1"]


def test_a_new_prompt_version_extracts_everything_again(spark, config):
    run_extraction(spark, config, FakeExtractor(), workers=2)
    v2 = FakeExtractor()
    v2.prompt_version = "v2"
    assert run_extraction(spark, config, v2, workers=2)["written"] == 2


def test_latest_answers_keep_the_newest_success_per_row(spark, config):
    run_extraction(spark, config, FakeExtractor(fail={"Narrative two."}), workers=2)
    run_extraction(spark, config, FakeExtractor(), workers=2)
    latest = latest_answers(extractions(spark, config), "claude-haiku-5-5", "v1")
    assert sorted(r.ev_id for r in latest.collect()) == ["e1", "e2"]
    assert latest.where("error is not null").count() == 0


def test_estimated_cost_uses_the_model_prices(spark, config):
    run_extraction(spark, config, FakeExtractor(), workers=2)
    rows = [tuple(r) for r in extractions(spark, config).collect()]
    # 2 rows x (600 input x $0.10 + 1,500 cache-read x $0.01 + 1,000 output x $0.50) per million
    assert estimated_cost("claude-haiku-5-5", rows) == pytest.approx(2 * (60 + 15 + 500) / 1e6)
    assert estimated_cost("unknown-model", rows) is None
