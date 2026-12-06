"""Q&A core: numbers from pandas, the model only plans and writes (no API calls: fake clients)."""

import json
from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from ntsb.qa.answer import answer_prompt, describe, write_answer
from ntsb.qa.data import Filters, apply_filters, link, rank_causes, representatives
from ntsb.qa.planner import PLAN_SCHEMA, plan, plan_request


def facts():
    def row(ev, phase, engines, cats, causes=(), fatal=0, url=True, year=2020, day=1):
        return {"ev_id": ev, "Aircraft_Key": 1, "ntsb_no": f"N-{ev}", "phase": phase, "engines": engines,
                "acft_category": "AIR", "weather": "vmc", "ev_year": year, "ev_date": date(year, 1, day),
                "inj_tot_f": fatal, "categories": list(cats), "causes": list(causes), "factors": [],
                "report_url": f"https://example/{ev}" if url else None, "ev_city": "Town", "ev_state": "CA",
                "acft_make": "CESSNA", "acft_model": "172", "narr_cause": "The pilot's failure to..."}
    return pd.DataFrame([
        row("a", "landing", "1", ["aircraft_control_performance", "personnel_task_performance"], fatal=1),
        row("b", "landing", "1", ["aircraft_control_performance", "weather"], url=False, day=5),
        row("c", "landing", "1", ["weather"], ["weather"], year=2015),
        row("d", "landing", "1", []),                       # no findings: not in any share
        row("e", "takeoff", "1", ["aircraft_powerplant"]),
        row("f", "landing", "2", ["weather"]),
    ])


def test_filters_select_rows():
    f = Filters(phase="landing", engines="1")
    assert sorted(apply_filters(facts(), f).ev_id) == ["a", "b", "c", "d"]
    assert list(apply_filters(facts(), Filters(fatal_only=True)).ev_id) == ["a"]
    assert sorted(apply_filters(facts(), Filters(year_to=2016)).ev_id) == ["c"]
    assert sorted(apply_filters(facts(), Filters(category="weather")).ev_id) == ["b", "c", "f"]


def test_ranking_counts_aircraft_and_shares_exclude_aircraft_without_findings():
    ranked = rank_causes(apply_filters(facts(), Filters(phase="landing", engines="1")))
    top = ranked.set_index("category")
    # 3 aircraft with findings (d has none): control in a and b, weather in b and c.
    assert top.loc["aircraft_control_performance", "aircraft"] == 2
    assert top.loc["weather", "aircraft"] == 2
    assert top.loc["weather", "share"] == pytest.approx(2 / 3)


def test_ranking_on_causes_uses_the_recorded_role():
    ranked = rank_causes(facts(), basis="cause")
    # Only c has a recorded cause (weather), so it is the whole ranking.
    assert list(ranked.category) == ["weather"]
    assert (ranked.aircraft.iloc[0], ranked.share.iloc[0]) == (1, 1.0)


def test_representatives_prefer_linked_then_recent():
    reps = representatives(apply_filters(facts(), Filters(phase="landing")), "weather", n=3)
    assert list(reps.ev_id) == ["f", "c", "b"]  # linked (f 2020, c 2015), then b without a link


def test_citation_uses_the_link_only_when_verified():
    rows = facts().set_index("ev_id")
    assert link(rows.loc["a"]) == "[N-a](https://example/a)"
    assert link(rows.loc["b"]) == "N-b (search on [CAROL](https://data.ntsb.gov/carol-main-public/basic-search))"


def fake_client(text):
    calls = []

    def create(**params):
        calls.append(params)
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)])
    return SimpleNamespace(messages=SimpleNamespace(create=create)), calls


def test_planner_sends_only_the_question_and_parses_the_plan():
    answer = {"intent": "rank_causes", "phase": "landing", "engines": "1", "acft_category": "AIR",
              "weather": None, "year_from": None, "year_to": None, "fatal_only": False, "category": None,
              "basis": "any"}
    client, calls = fake_client(json.dumps(answer))
    p = plan("What causes most single-engine landing accidents?", client)
    assert p.intent == "rank_causes" and p.filters == Filters(phase="landing", engines="1", acft_category="AIR")
    assert calls[0]["messages"] == [{"role": "user", "content": "What causes most single-engine landing accidents?"}]
    assert calls[0]["output_config"]["format"]["schema"] is PLAN_SCHEMA


def test_plan_schema_is_closed_and_fully_required():
    assert PLAN_SCHEMA["additionalProperties"] is False
    assert sorted(PLAN_SCHEMA["required"]) == sorted(PLAN_SCHEMA["properties"])
    assert plan_request("q")["model"] == "claude-haiku-5-5"


def test_answer_prompt_carries_the_computed_numbers_and_citations():
    filtered = apply_filters(facts(), Filters(phase="landing", engines="1"))
    table = rank_causes(filtered, top_n=2)
    prompt = answer_prompt("Why?", Filters(phase="landing", engines="1"), len(filtered), table,
                           {"weather": representatives(filtered, "weather", n=1)})
    assert "Aircraft matching the filters: 4" in prompt
    assert "2 aircraft (67%)" in prompt
    assert "[N-c](https://example/c)" in prompt
    assert "phase of flight: landing; engines: 1" in describe(Filters(phase="landing", engines="1"))


def test_answer_returns_the_model_text():
    client, calls = fake_client("Most were loss of control [N-a](https://example/a).")
    assert write_answer("prompt", client).startswith("Most were")
    assert calls[0]["messages"] == [{"role": "user", "content": "prompt"}]
