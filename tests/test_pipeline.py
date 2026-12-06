"""Fast checks of the whole system (needs the Neo4j graph running; no LLM calls).   pytest -q"""
import os
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from f1assist import entities as E  # noqa: E402
from f1assist.intents import classify_rules  # noqa: E402
from f1assist.kg import get_kg  # noqa: E402
from f1assist.pipeline import Session, handle  # noqa: E402
from f1assist.templates import T  # noqa: E402

pytestmark = pytest.mark.skipif(not get_kg().ping(), reason="Neo4j not running")


# ---------------------------------------------------------------- entities
def test_aliases_and_possessives():
    assert E.constructor_name(E.extract("redbull wins in 2023").constructor) == "Red Bull"
    assert E.constructor_name(E.extract("mercedes amg points").constructor) == "Mercedes"
    assert E.constructor_name(E.extract("What was Ferrari's points haul in 2022?").constructor) == "Ferrari"
    assert E.circuit_name(E.extract("races at the Red Bull Ring").circuit) == "Red Bull Ring"


def test_time_expressions():
    assert E.extract_time("before 2020")[2] == 2019
    assert E.extract_time("between 2014 and 2021")[1:] == (2014, 2021)
    assert E.extract_time("in the 2010s")[1:] == (2010, 2019)
    assert E.extract_time("And in 2020?")[0] == 2020


def test_ambiguous_driver_is_not_guessed():
    ex = E.extract("How many wins did Schumacher get?")
    assert ex.drivers[0].resolved is None and len(ex.drivers[0].candidates) == 3
    assert E.driver_name(E.extract("Schumacher points in 2022").drivers[0].resolved) == "Mick Schumacher"


def test_grid_extraction():
    ex = E.extract("Predict Norris at the 2024 Miami Grand Prix starting from P3")
    assert ex.grid == 3 and ex.race_names == ["Miami Grand Prix"] and ex.season == 2024


# ---------------------------------------------------------------- intents
@pytest.mark.parametrize("q,intent", [
    ("How many podiums did Leclerc get in 2022?", "driver_performance"),
    ("Who won the 2019 German Grand Prix?", "race_facts"),
    ("What was the fastest pit stop at the 2023 Qatar Grand Prix?", "pit_stops"),
    ("What's the weather at Spa?", "out_of_scope"),
    ("Predict Norris at the 2024 Miami Grand Prix", "podium_prediction"),
])
def test_rule_classifier(q, intent):
    assert classify_rules(q).intent == intent


# ---------------------------------------------------------------- templates: parameters only, bounded output
def test_templates_are_parameterised_and_bounded():
    for t in T.values():
        body = t.cypher.strip()
        last = body.splitlines()[-1]
        assert "LIMIT" in last or re.search(r"\b(count|sum|avg|min|max|collect)\(", body), t.name
        # only parameter lookups {key: $param} and Cypher map literals built from graph values (no quotes) may use braces
        assert "{" not in re.sub(r"\{\w+: \$\w+\}|\{position: 1\}|\{\w+: [^{}'\"]*\}", "", body.replace("' '", "")), t.name


# ---------------------------------------------------------------- session: follow-ups and cache
def test_followups_replace_only_named_slot():
    s = Session()
    t = handle("How many wins did Hamilton have at Silverstone before 2020?", s, call_llm=False)
    assert t.kind == "answer" and t.trace["params"]["year_to"] == 2019
    t = handle("And in 2020?", s, call_llm=False)
    assert t.trace["params"]["year_from"] == 2020 and E.driver_name(t.trace["params"]["driver_id"]) == "Lewis Hamilton"
    assert t.trace["params"]["circuit_id"] is not None
    t = handle("What about Norris?", s, call_llm=False)
    assert E.driver_name(t.trace["params"]["driver_id"]) == "Lando Norris" and t.trace["params"]["year_from"] == 2020
    t = handle("How many points did he score in 2019?", s, call_llm=False)
    assert E.driver_name(t.trace["params"]["driver_id"]) == "Lando Norris"


def test_out_of_scope_keeps_cache_and_has_no_trace():
    s = Session()
    handle("How many podiums did Leclerc get in 2022?", s, call_llm=False)
    t = handle("What is the capital of France?", s, call_llm=False)
    assert t.kind == "refusal" and t.trace == {}
    assert s.cache.get("driver_id")


def test_generic_who_is_question_is_refused_not_a_driver_profile():
    s = Session()
    assert handle("Who is the best footballer in the world?", s, call_llm=False).kind == "refusal"
    assert handle("Who is Lewis Hamilton?", s, call_llm=False).trace["intent"] == "driver_profile"
    assert handle("Tell me about Monaco", s, call_llm=False).trace["intent"] == "circuit_facts"


def test_clarification_turn():
    s = Session()
    assert handle("How many wins did Schumacher get?", s, call_llm=False).kind == "clarify"
    t = handle("Michael", s, call_llm=False)
    assert t.kind == "answer" and t.trace["rows"][0]["driver"] == "Michael Schumacher"


def test_empty_result_says_no_data():
    s = Session()
    t = handle("How many points did Lando Norris score in 2015?", s, call_llm=False)
    assert t.kind == "no_data" and not t.answers


def test_api_failure_falls_back_to_rows():
    s = Session()
    t = handle("Who won the 2019 German Grand Prix?", s, call_llm=False)
    assert all(a["error"] == "API connection error" and "Max Verstappen" in a["text"] for a in t.answers)


# ---------------------------------------------------------------- prediction
def test_saved_model_and_validation():
    from f1assist.prediction import model as M
    from f1assist.prediction.features import SPECS, prefill, to_display, validate
    race = E.find_races(["Japanese Grand Prix"], 2023, None)[0]
    did = E.extract("Max Verstappen").drivers[0].resolved
    values, source, flags, info = prefill(did, race)
    p = M.predict(values)
    assert abs(p["probability"] - 0.8868) < 1e-3 and p["podium"]           # M1 inference demo 1
    disp = {s.name: to_display(s.name, values.get(s.name)) for s in SPECS}
    row, errors = validate(disp, flags)
    assert not errors and np.isclose(M.predict(row)["probability"], p["probability"], atol=1e-3)
    disp["grid_pos"] = 40
    assert validate(disp, flags)[0] is None
    disp["grid_pos"], disp["field_size"] = 5, None
    assert validate(disp, flags)[0] is None


def test_prediction_view_opens_without_chat_prefill():
    """Manual-input mode: opening the prediction view from the sidebar (no chat prefill) must not crash."""
    from streamlit.testing.v1 import AppTest
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    at = AppTest.from_file(os.path.join(root, "app", "streamlit_app.py"), default_timeout=240)
    at.run()
    at.sidebar.radio[0].set_value("Prediction").run()
    assert not at.exception
    assert any(b.label == "Predict" for b in at.button)


def _run(*messages):
    s = Session()
    return [handle(m, s, call_llm=False) for m in messages]


@pytest.mark.parametrize("q,template,expect", [
    ("Who drove for McLaren in 2020?", "season_drivers", "Lando Norris"),            # McLaren = the team, not Bruce McLaren
    ("What team did Hamilton drive for in 2012?", "driver_by_season", "McLaren"),
    ("Did Ferrari or Mercedes score more points in 2018?", "constructor_compare", "Mercedes"),
    ("Which circuits in Spain have hosted a Grand Prix?", "country_circuits", "Catalunya"),
    ("Who won the 2021 championship?", "driver_points_table", "Max Verstappen"),
    ("Which driver scored the most points at Monza?", "driver_leaderboard", "Lewis Hamilton"),
    ("Which driver scored the most points with McLaren?", "driver_leaderboard", "Lewis Hamilton"),
    ("Who was on pole in Singapore 2023?", "race_qualifying", "Carlos Sainz"),
    ("Who won in Bahrain 2022?", "race_results", "Charles Leclerc"),
])
def test_routing_regressions(q, template, expect):
    t = _run(q)[0]
    assert t.kind == "answer" and t.trace["template"] == template, (q, t.kind, t.trace.get("template"))
    assert expect in str(t.trace["rows"]), q


@pytest.mark.parametrize("q", ["What engine did Red Bull use in 2021?", "How tall is Lewis Hamilton?",
                               "Who is Michael Schumacher's brother?", "How many championships does Hamilton have?"])
def test_out_of_graph_facts_are_refused(q):
    assert _run(q)[0].kind == "refusal"


def test_greeting_gets_help_not_refusal():
    assert _run("Hello")[0].kind == "help"


def test_person_context_asks_which_fittipaldi():
    assert _run("When was Fittipaldi born?")[0].kind == "clarify"


def test_clarification_keeps_grid_and_reply_shown():
    t = _run("Predict Schumacher at Monaco starting from P3", "Michael")[-1]
    assert t.kind == "prediction" and t.prefill["grid_pos"] == 3 and t.message == "Michael"
    assert t.trace["answering"].startswith("Predict Schumacher")


def test_two_driver_reply_fills_both_slots():
    t = _run("Who finished ahead more often?", "Hamilton and Rosberg")[-1]
    assert t.kind == "answer" and t.trace["rows"][0]["driver_b"] == "Nico Rosberg"


def test_followup_keeps_cached_season_for_ambiguous_name():
    t = _run("How many wins did Hamilton have in 2018?", "And Verstappen?")[-1]
    assert t.kind == "answer" and t.trace["rows"][0]["driver"] == "Max Verstappen"


def test_new_race_replaces_cached_country():
    s = Session()
    handle("Who won the 2025 Monaco Grand Prix?", s, call_llm=False)
    handle("Predict Norris at the 2024 Miami Grand Prix starting from P3", s, call_llm=False)
    assert "country" not in s.cache_view() and "Miami" in s.cache_view()["race"]


def test_followup_keeps_sub_question():
    t = _run("Which team was the most reliable between 2014 and 2021?", "And since 2018?")[-1]
    assert t.trace["template"] == "constructor_leaderboard" and t.trace["params"]["metric"] == "reliability"


def test_kg_down_gives_message_not_traceback(monkeypatch):
    from f1assist import pipeline
    class Down:
        def run(self, *a, **k):
            raise ConnectionError("down")
    monkeypatch.setattr(pipeline, "get_kg", lambda: Down())
    assert _run("How many podiums did Leclerc get in 2022?")[0].kind == "error"


def test_grounding_check_flags_invented_numbers():
    from f1assist.verify import unsupported_numbers
    ctx = '{"wins": 11, "points": 413.0, "reliability": 0.955}'
    assert unsupported_numbers("He won 11 races and scored 413 points (95.5% reliable).", ctx) == []
    assert unsupported_numbers("He won 12 races.", ctx) == [12]


def test_last_finisher_question_retrieves_whole_classification():
    """Query-stage fix: 'finished last' used to return only the podium rows, so the answer was not in the context."""
    t = handle("Who finished last in the 2020 Italian Grand Prix?", Session(), call_llm=False)
    rows = t.trace["rows"]
    assert t.trace["template"] == "race_results" and len(rows) > 3
    assert rows[-1]["finish_position"] == max(r["finish_position"] for r in rows)


def test_race_answer_has_a_subgraph():
    t = _run("Who won the 2019 German Grand Prix?")[0]
    assert t.trace["graph"] and t.trace["graph"]["nodes"] and t.trace["graph"]["edges"]


def test_explanation_prompt_spells_out_grid_vs_quali_sign():
    """Browser test: 'grid minus qualifying = -2' was read as 'two places behind'. v4 states the direction in words."""
    from f1assist.prediction.explain import _fmt_plain
    assert "AHEAD" in _fmt_plain("grid_vs_quali", -2) and "BEHIND" in _fmt_plain("grid_vs_quali", 5)
