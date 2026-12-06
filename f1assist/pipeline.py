"""Session state and the end-to-end question pipeline.

message -> entity extraction -> intent classification -> clarification / out-of-scope checks
        -> slot merge with the session entity cache -> template routing -> Cypher (parameters only)
        -> (empty result? say so) -> subgraph for the trace -> two LLM answers side by side -> log
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field

from . import entities as E
from .config import DEFAULT_MODEL_A, DEFAULT_MODEL_B, DEFAULT_PROMPT_VERSION, LOG_DIR, PROMPT_VERSION, ZERO_SHOT_MODELS
from .intents import INTENTS, SMALLTALK_RE, classify, is_followup, rule_scores
from .kg import get_kg
from .llm import API_ERROR, build_messages, chat, fallback_text
from .templates import SUBGRAPH, route
from .verify import grounding_context, unsupported_numbers

REFUSAL = ("I don't have the knowledge to answer that. I can only answer questions that the Formula 1 knowledge graph "
           "(championship races 1950-2024: results, qualifying, pit stops, drivers, teams, circuits) can answer, "
           "and run the podium-prediction model.")
REPHRASE = ("I'm not sure what you are asking. Could you rephrase it? For example: \"How many podiums did Leclerc get "
            "in 2022?\", \"Who won the 2019 German Grand Prix?\" or \"Predict Norris at the 2024 Miami Grand Prix\".")
NO_DATA = "The knowledge graph has no data for that question."
KG_DOWN = ("The knowledge graph is not reachable right now, so I cannot look this up. Please check that Neo4j is "
           "running and try again.")
HELP = ("Hi! I'm PitWall. I answer Formula 1 questions from a knowledge graph of championship races 1950-2024: driver "
        "and team records, head-to-heads, race results, circuits, qualifying, pit stops and season history. I can also run "
        "the podium-prediction model, e.g. \"Predict Norris at the 2024 Miami Grand Prix starting from P3\".")

SLOT_QUESTIONS = {
    "driver_id": "Which driver do you mean?",
    "driver2_id": "Which driver should I compare {driver} with?",
    "constructor_id": "Which team (constructor) do you mean?",
    "circuit_id": "Which circuit do you mean?",
    "race_id": "Which race? Please give the Grand Prix and the year, e.g. \"the 2021 Italian Grand Prix\".",
    "season": "Which season (year) do you mean?",
    "year_a": "Between which two seasons? For example \"between 2020 and 2021\".",
    "year_b": "Between which two seasons? For example \"between 2020 and 2021\".",
    "constructor2_id": "Which team should I compare it with?",
    "country": "Which country do you mean?",
}
SLOT_KEYS = ["driver_id", "driver2_id", "constructor_id", "constructor2_id", "circuit_id", "country", "race_names", "race_id",
             "season", "year_from", "year_to"]


@dataclass
class Session:
    cache: dict = field(default_factory=dict)          # last identified entities
    intent: str | None = None                          # cached intent
    template: str | None = None                        # cached template (sub-question type)
    pending: dict | None = None                        # clarification waiting for an answer
    last_question: str | None = None                   # last answered question (context for follow-ups)
    base_question: str | None = None                   # last NON-follow-up question: its wording routes follow-ups
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])

    def cache_view(self) -> dict:
        c = self.cache
        out = {}
        if c.get("driver_id"):
            out["driver"] = E.driver_name(c["driver_id"])
        if c.get("driver2_id"):
            out["driver 2"] = E.driver_name(c["driver2_id"])
        if c.get("constructor_id"):
            out["constructor"] = E.constructor_name(c["constructor_id"])
        if c.get("constructor2_id"):
            out["constructor 2"] = E.constructor_name(c["constructor2_id"])
        if c.get("circuit_id"):
            out["circuit"] = E.circuit_name(c["circuit_id"])
        if c.get("country"):
            out["country"] = c["country"]
        if c.get("race_id"):
            out["race"] = E.race_label(c["race_id"])
        elif c.get("race_names"):
            out["race"] = " / ".join(c["race_names"])
        if c.get("season"):
            out["season"] = c["season"]
        if c.get("year_from") or c.get("year_to"):
            out["seasons"] = f"{c.get('year_from') or '...'}–{c.get('year_to') or '...'}"
        if self.intent:
            out["intent"] = self.intent
        return out


@dataclass
class Turn:
    kind: str                       # answer | no_data | clarify | refusal | rephrase | prediction
    message: str
    text: str = ""                  # for non-answer turns
    answers: list = field(default_factory=list)   # [{model, text, ok, latency_s, input_tokens, output_tokens}]
    trace: dict = field(default_factory=dict)
    prefill: dict | None = None     # for prediction turns


# ----------------------------------------------------------------------------- helpers
def entities_text(slots: dict) -> str:
    parts = []
    if slots.get("driver_id"):
        parts.append(f"driver = {E.driver_name(slots['driver_id'])}")
    if slots.get("driver2_id"):
        parts.append(f"driver 2 = {E.driver_name(slots['driver2_id'])}")
    if slots.get("constructor_id"):
        parts.append(f"constructor = {E.constructor_name(slots['constructor_id'])}")
    if slots.get("constructor2_id"):
        parts.append(f"constructor 2 = {E.constructor_name(slots['constructor2_id'])}")
    if slots.get("circuit_id"):
        parts.append(f"circuit = {E.circuit_name(slots['circuit_id'])}")
    if slots.get("country"):
        parts.append(f"country = {slots['country']}")
    if slots.get("race_id"):
        parts.append(f"race = {E.race_label(slots['race_id'])}")
    elif slots.get("race_name"):
        parts.append(f"Grand Prix = {slots['race_name']}")
    if slots.get("season"):
        parts.append(f"season = {slots['season']}")
    elif slots.get("year_from") or slots.get("year_to"):
        parts.append(f"seasons = {slots.get('year_from') or 'start of data'} to {slots.get('year_to') or '2024'}")
    if slots.get("limit"):
        parts.append(f"top = {slots['limit']}")
    return "; ".join(parts)


SLOT_PARAM = {"driver_id": "driver_id", "driver2_id": "driver2_id", "constructor_id": "constructor_id", "circuit_id": "circuit_id",
              "constructor2_id": "constructor2_id", "country": "country",
              "race_id": "race_id", "race_name": "race_name", "season": "year_from", "year_from": "year_from",
              "year_to": "year_to", "limit": "limit"}


def used_slots(slots: dict, tpl) -> dict:
    """Only the slots the chosen template actually uses (the prompt and trace never show unused cache entries)."""
    out = {k: v for k, v in slots.items() if k in SLOT_PARAM and f"${SLOT_PARAM[k]}" in tpl.cypher}
    if "$year_a" in tpl.cypher:          # team_changes compares two seasons
        out.update({k: slots.get(k) for k in ("season", "year_from", "year_to") if slots.get(k) is not None})
    return out


def _set_time(slots, ex: E.Extraction):
    if ex.season is not None:
        slots["season"], slots["year_from"], slots["year_to"] = ex.season, None, None
    elif ex.year_from is not None or ex.year_to is not None:
        slots["season"], slots["year_from"], slots["year_to"] = None, ex.year_from, ex.year_to


def merge_slots(session: Session, ex: E.Extraction, intent: str, followup: bool, text: str) -> dict:
    """Follow-ups reuse the whole cache and replace only the slots the new message names.
    A new full question starts from its own entities (pronouns and 'that year' still read the cache)."""
    cache = session.cache
    t = text.lower()
    slots = copy.deepcopy(cache) if followup else {}
    slots.pop("race_id", None)
    if not followup:
        if ex.pronoun and not ex.drivers and cache.get("driver_id"):
            slots["driver_id"] = cache["driver_id"]
        if re.search(r"\b(that|same|this) (year|season)\b", t):
            for k in ("season", "year_from", "year_to"):
                slots[k] = cache.get(k)
        if re.search(r"\b(that|same|this) (race|grand prix|gp)\b", t):
            slots["race_names"], slots["season"] = cache.get("race_names"), cache.get("season")
            slots["circuit_id"] = cache.get("circuit_id")
        if re.search(r"\b(there|that circuit|that track|same circuit)\b", t) and cache.get("circuit_id"):
            slots["circuit_id"] = cache["circuit_id"]
        if ex.team_pronoun and ex.constructor is None and cache.get("constructor_id") and intent == "constructor_performance":
            slots["constructor_id"] = cache["constructor_id"]
    resolved = ex.resolved_drivers
    if resolved:
        if intent == "head_to_head" and followup and len(resolved) == 1 and slots.get("driver_id") and slots.get("driver2_id"):
            slots["driver2_id"] = resolved[0]            # "What about Piastri?" replaces the second driver
        elif intent == "head_to_head" and len(resolved) == 1 and not slots.get("driver2_id") and \
                (ex.pronoun or followup) and cache.get("driver_id") and cache["driver_id"] != resolved[0]:
            slots["driver_id"], slots["driver2_id"] = cache["driver_id"], resolved[0]
        else:
            slots["driver_id"] = resolved[0]
            if len(resolved) > 1:
                slots["driver2_id"] = resolved[1]
            elif not followup:
                slots.pop("driver2_id", None)
    if ex.constructor is not None:
        if followup and ex.constructor2 is None and slots.get("constructor2_id") and intent == "head_to_head":
            slots["constructor2_id"] = ex.constructor        # "What about Red Bull?" replaces the second team
        else:
            slots["constructor_id"] = ex.constructor
            if ex.constructor2 is not None:
                slots["constructor2_id"] = ex.constructor2
            else:
                slots.pop("constructor2_id", None)
    if ex.country is not None and ex.circuit is None:
        slots["country"] = ex.country
        slots.pop("circuit_id", None)
    if ex.circuit is not None:
        slots["circuit_id"] = ex.circuit
        slots.pop("country", None)
        if not ex.race_names:
            slots.pop("race_names", None)
    if ex.race_names:
        slots["race_names"] = ex.race_names
        if ex.circuit is None:
            slots.pop("circuit_id", None)
        if ex.country is None:
            slots.pop("country", None)     # a newly named race replaces a cached country (Monaco → "2024 Miami GP")
    _set_time(slots, ex)
    if ex.limit:
        slots["limit"] = ex.limit
    else:
        slots.pop("limit", None)
    return {k: v for k, v in slots.items() if v is not None}


def resolve_race(slots: dict, intent: str, text: str):
    """Turn (Grand Prix name | circuit) + season into a raceId. Returns (slots, clarification or None)."""
    names, season, circuit = slots.get("race_names") or [], slots.get("season"), slots.get("circuit_id")
    needs_race = intent in ("race_facts", "podium_prediction") or \
        (intent in ("qualifying_grid", "pit_stops") and (names or (circuit and season)))
    if intent == "qualifying_grid" and not names and not re.search(r"gain|made up|places|positions|pole|front row|grid", text.lower()):
        needs_race = needs_race and bool(names)
    if not needs_race or not (names or circuit):
        if names and len(names) == 1:
            slots["race_name"] = names[0]
        return slots, None
    if season is None:
        if intent == "podium_prediction":
            return slots, None
        return slots, {"slot": "season", "question": "Which year's race do you mean?"}
    races = E.find_races(names, season, circuit)
    if len(races) == 1:
        slots["race_id"] = races[0]["id"]
        if not circuit:
            slots["circuit_id_of_race"] = races[0]["circuit_id"]
        return slots, None
    if len(races) > 1:
        options = [f"{r['year']} {r['name']}" for r in races]
        return slots, {"slot": "race_choice", "question": "That matches more than one race: " + ", ".join(options)
                       + ". Which one do you mean?", "candidates": [r["id"] for r in races]}
    return slots, None     # no such race in the graph -> template will be told it is missing / empty


def log_turn(record: dict):
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(os.path.join(LOG_DIR, "turns.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def log_prediction(session: "Session", driver: str, race: str | None, row: dict, sources: dict, out: dict, actual: dict | None):
    """Log a prediction-view turn (Predict button) with the same fields as a chat turn: the feature row and where each
    value came from, the pre-race graph facts (template, Cypher, parameters, rows), the explanation prompt and answer,
    the model, latency and token counts."""
    pred = out["prediction"]
    rec = {"ts": dt.datetime.now().isoformat(timespec="seconds"), "session": session.session_id, "kind": "prediction_explanation",
           "user_message": f"[Predict] {driver}" + (f", {race}" if race else ""), "intent": "podium_prediction",
           "entities": {"driver": driver, "race": race}, "features": row, "feature_sources": sources,
           "template": [f["template"] for f in out["facts"]], "cypher": [f["cypher"] for f in out["facts"]],
           "params": [f["params"] for f in out["facts"]], "results": [f["row"] for f in out["facts"]],
           "prediction": {"probability": pred["probability"], "podium": pred["podium"], "threshold": pred["threshold"]},
           "top_contributions": out["shap"].get("contributions"), "actual": actual, "prompt": out["messages"],
           "answers": [{"model": out["model"], "ok": out["ok"], "text": out["explanation"], "error": out["error"],
                        "error_detail": out["error_detail"], "latency_s": round(out["latency_s"], 3),
                        "input_tokens": out["input_tokens"], "output_tokens": out["output_tokens"]}]}
    try:
        log_turn(rec)
    except OSError:
        pass


# ----------------------------------------------------------------------------- main entry point
def handle(message: str, session: Session, models=(DEFAULT_MODEL_A, DEFAULT_MODEL_B), classifier: str | None = None,
           few_shot: bool = True, prompt_version: int | None = None, call_llm: bool = True) -> Turn:
    t0 = time.time()
    message = message.strip()
    ex = E.extract(message)

    # 1) a clarification is pending: try to complete it with this reply
    if session.pending:
        done = _resume_pending(message, ex, session)
        if done is not None:
            if done[0] == "ask":                          # the reply (or the original) still names an ambiguous driver
                _, original, intent, mention, extra = done
                trace = {"intent": intent, "classifier": "clarification", "intent_reason": "answer to a clarifying question",
                         "clarification_reply": message, "answering": original}
                return _ask_driver(session, message, original, intent, mention, trace, t0, **extra)
            slots, intent, original, oex = done
            return _answer(original, intent, slots, session, models, few_shot, prompt_version, call_llm, t0,
                           clar_reply=message, ex=oex)

    # 2) greetings and "what can you do?": a short help text, no retrieval, cache kept
    if SMALLTALK_RE.match(message):
        turn = Turn("help", message, HELP, trace={})
        _log(session, turn, t0, extra={"intent": "smalltalk"})
        return turn

    # 3) intent
    ir = classify(message, ex, cached_intent=session.intent, method=classifier)
    trace = {"intent": ir.intent, "classifier": ir.method, "intent_reason": ir.reason,
             "intent_scores": {k: round(v, 3) for k, v in sorted(ir.scores.items(), key=lambda kv: -kv[1])[:4]},
             "followup": ir.followup}
    if ir.intent is None:
        turn = Turn("rephrase", message, REPHRASE, trace=trace)
        _log(session, turn, t0)
        return turn
    if ir.intent == "out_of_scope":
        turn = Turn("refusal", message, REFUSAL, trace={})       # no retrieval trace for refusals
        _log(session, turn, t0, extra={"intent": "out_of_scope", "intent_reason": ir.reason})
        return turn                                              # the entity cache is NOT cleared

    followup = ir.followup or is_followup(message, ex)
    # 4) ambiguous driver names: first use the session context (a follow-up keeps the cached seasons; "him" in a
    #    comparison is the cached driver), then ask - never guess
    if ex.ambiguous_drivers and session.cache:
        c = session.cache
        own_time = ex.season or ex.year_from or ex.year_to
        others = [c["driver_id"]] if c.get("driver_id") and (ex.pronoun or ir.intent == "head_to_head") and len(ex.drivers) == 1 else []
        if followup and not own_time:
            E.resolve_with_context(ex, c.get("season"), c.get("year_from"), c.get("year_to"), others)
        elif others:
            E.resolve_with_context(ex, other_ids=others)
    amb = ex.ambiguous_drivers
    if amb:
        trace["entities"] = _ex_view(ex)
        return _ask_driver(session, message, message, ir.intent, amb[0], trace, t0, followup=ir.followup)

    if not ex.named_slots() and not ex.pronoun and session.cache and ir.intent != "podium_prediction":
        followup = True          # nothing named: the question is about the entities already in the cache
    slots = merge_slots(session, ex, ir.intent, followup, message)
    slots["_named"] = sorted(ex.named_slots() | ({"driver"} if ex.pronoun else set()))
    return _answer(message, ir.intent, slots, session, models, few_shot, prompt_version, call_llm, t0, trace=trace, ex=ex,
                   followup=followup)


def _ask_driver(session, shown, original, intent, mention, trace, t0, followup=False, slots=None, slot=None):
    """Ask which driver an ambiguous name means. The pending clarification remembers the original question
    (and, for a missing-slot reply, the slots already collected) so that nothing the user said is lost."""
    opts = [E.describe_driver(c) for c in mention.candidates[:6]]
    q = f"\"{mention.text.title()}\" matches several drivers: " + "; ".join(opts) + ". Which one do you mean?"
    session.pending = {"kind": "driver_choice", "message": original, "intent": intent, "candidates": mention.candidates,
                       "mention": mention.text, "followup": followup, "slots": slots, "slot": slot}
    turn = Turn("clarify", shown, q, trace=trace)
    _log(session, turn, t0)
    return turn


def _with_reply_details(oex: E.Extraction, ex: E.Extraction) -> E.Extraction:
    """Pre-race details given in the reply ("from P3") are added to the original question's extraction."""
    for k in ("grid", "quali"):
        if getattr(ex, k) is not None:
            setattr(oex, k, getattr(ex, k))
    oex.pit_lane = oex.pit_lane or ex.pit_lane
    return oex


def _resume_pending(message, ex, session):
    """Complete a pending clarification with the user's reply.
    Returns (slots, intent, original question, extraction), ("ask", ...) for a further clarification, or None
    when the reply does not answer the question (it is then handled as a new message)."""
    p = session.pending
    original, intent = p["message"], p["intent"]
    if p["kind"] == "driver_choice":
        did = E.resolve_reply_to_driver(message, p["candidates"])
        if did is None and ex.resolved_drivers and ex.resolved_drivers[0] in p["candidates"]:
            did = ex.resolved_drivers[0]
        if did is None:
            session.pending = None                    # not an answer: treat it as a new question
            return None
        session.pending = None
        oex = _with_reply_details(E.extract(original), ex)
        if p.get("slots") is not None:                # the reply to "which driver?" was itself ambiguous
            slots = dict(p["slots"])
            slots[p["slot"]] = did
            slots["_named"] = sorted(set(slots.get("_named") or []) | {"driver"})
            return slots, intent, original, oex
        for d in oex.drivers:
            if d.resolved is None and set(d.candidates) == set(p["candidates"]):
                d.resolved, d.note = did, "chosen by the user"
        E.narrow_by_other_drivers(oex, why="the driver you chose")
        if oex.ambiguous_drivers:                     # "Compare Schumacher and Verstappen" -> "Michael" -> which Verstappen?
            return "ask", original, intent, oex.ambiguous_drivers[0], {"followup": p.get("followup", False)}
        slots = merge_slots(session, oex, intent, p.get("followup", False), original)
        slots["_named"] = sorted(oex.named_slots())
        return slots, intent, original, oex
    if p["kind"] in ("slot", "race_choice"):
        slots = dict(p["slots"])
        oex = _with_reply_details(E.extract(original), ex)
        if p["kind"] == "race_choice":
            text = message.lower()
            chosen = None
            for rid in p["candidates"]:
                lab = E.race_label(rid).lower()
                if any(w in text for w in lab.split()[1:2]) or lab in text:
                    chosen = rid
            if chosen is None and ex.race_names:
                races = E.find_races(ex.race_names, slots.get("season"), None)
                chosen = races[0]["id"] if len(races) == 1 else None
            if chosen is None:
                session.pending = None
                return None
            slots["race_id"] = chosen
            slots["race_names"] = [E.race_by_id(chosen)["name"]]
        else:
            slot = p["slot"]
            filled = False
            if slot in ("driver_id", "driver2_id") and ex.ambiguous_drivers and not ex.resolved_drivers:
                session.pending = None
                return "ask", original, intent, ex.ambiguous_drivers[0], {"slots": slots, "slot": slot}
            if slot in ("driver_id", "driver2_id") and ex.resolved_drivers:
                res = ex.resolved_drivers
                slots[slot] = res[0]
                if slot == "driver_id" and len(res) > 1:          # "Hamilton and Rosberg" answers both driver slots
                    slots["driver2_id"] = res[1]
                filled = True
            elif slot == "constructor_id" and ex.constructor is not None:
                slots[slot], filled = ex.constructor, True
            elif slot == "constructor2_id" and ex.constructor is not None:
                slots[slot], filled = ex.constructor, True
            elif slot == "circuit_id" and ex.circuit is not None:
                slots[slot], filled = ex.circuit, True
            elif slot == "country" and ex.country is not None:
                slots[slot], filled = ex.country, True
            elif slot in ("season", "year_a", "year_b") and (ex.season or ex.year_from or ex.year_to):
                _set_time(slots, ex)
                filled = True
            elif slot == "race_id" and (ex.race_names or ex.circuit):
                if ex.race_names:
                    slots["race_names"] = ex.race_names
                if ex.circuit:
                    slots["circuit_id"] = ex.circuit
                if ex.season:
                    slots["season"] = ex.season
                filled = True
            if not filled:
                session.pending = None
                return None
            kind = {"driver_id": "driver", "driver2_id": "driver", "constructor_id": "constructor",
                    "constructor2_id": "constructor", "circuit_id": "circuit", "country": "country"}.get(slot)
            if kind:                                  # the reply named it: a "who ... more" question must not drop it
                slots["_named"] = sorted(set(slots.get("_named") or []) | {kind})
        session.pending = None
        return slots, intent, original, oex
    session.pending = None
    return None


def _ex_view(ex: E.Extraction) -> dict:
    return {"drivers": [{"mention": d.text, "resolved": E.driver_name(d.resolved) if d.resolved else None,
                         "candidates": [E.driver_name(c) for c in d.candidates[:6]], "note": d.note} for d in ex.drivers],
            "constructor": E.constructor_name(ex.constructor) if ex.constructor else None,
            "circuit": E.circuit_name(ex.circuit) if ex.circuit else None, "grand_prix": ex.race_names,
            "season": ex.season, "year_from": ex.year_from, "year_to": ex.year_to,
            "grid": ex.grid, "quali": ex.quali, "pronoun": ex.pronoun, "masked": ex.masked}


def _answer(message, intent, slots, session: Session, models, few_shot, prompt_version, call_llm, t0, trace=None,
            ex=None, followup=False, clar_reply=None) -> Turn:
    """message = the question being answered (after a clarification: the ORIGINAL question). The turn shows what the
    user actually typed (``shown``), so the reply to a clarifying question stays in the conversation and the log."""
    shown = clar_reply or message
    trace = dict(trace or {"intent": intent, "classifier": "clarification", "intent_reason": "answer to a clarifying question"})
    trace["intent"] = intent
    if clar_reply:
        trace["clarification_reply"] = clar_reply
        trace["answering"] = message
    if ex is not None:
        trace["entities"] = _ex_view(ex)

    # podium prediction: hand over to the prediction view with the extracted details
    if intent == "podium_prediction":
        slots, clar = resolve_race(slots, intent, message)
        if not slots.get("driver_id"):
            session.pending = {"kind": "slot", "slot": "driver_id", "message": message, "intent": intent, "slots": slots}
            turn = Turn("clarify", shown, "Which driver should I run the podium model for?", trace=trace)
            _log(session, turn, t0)
            return turn
        pre = {"driver_id": slots.get("driver_id"), "race_id": slots.get("race_id"),
               "constructor_id": slots.get("constructor_id"), "season": slots.get("season"),
               "grid_pos": ex.grid if ex else None, "quali_pos": ex.quali if ex else None,
               "pit_lane_start": bool(ex and ex.pit_lane)}
        session.intent, session.cache = intent, {k: v for k, v in slots.items() if k in SLOT_KEYS}   # slots already hold the reused cache
        who = E.driver_name(pre["driver_id"])
        where = E.race_label(pre["race_id"]) if pre["race_id"] else "a race you choose"
        turn = Turn("prediction", shown, f"Opening the prediction view for {who} at {where}. Check the pre-filled "
                    f"features (grey = not supplied by you) and press Predict.", trace={**trace, "slots": entities_text(slots)}, prefill=pre)
        _log(session, turn, t0)
        return turn

    # "Where is the Monaco Grand Prix held?" (no year): the venue of that Grand Prix, i.e. a circuit question
    t = message.lower()
    if intent == "race_facts" and slots.get("race_names") and not slots.get("season") and not slots.get("circuit_id") and \
            re.search(r"\b(where|which circuit|what circuit|which track|venue|located|location)\b", t) and \
            not re.search(r"\b(won|win|winner|podium)\b", t):
        held = [r for r in E._tables()["races"] if r["name"] in slots["race_names"]]
        if held:
            intent = "circuit_facts"
            slots["circuit_id"] = held[-1]["circuit_id"]
            slots.pop("race_names", None)
            trace["intent"] = intent
            trace["intent_reason"] = trace.get("intent_reason", "") + "; no year given: answered with the circuit of the latest such Grand Prix"

    slots, clar = resolve_race(slots, intent, message)
    if clar:
        session.pending = {"kind": "race_choice" if clar["slot"] == "race_choice" else "slot", "slot": clar["slot"],
                           "message": message, "intent": intent, "slots": slots, "candidates": clar.get("candidates")}
        session.cache.update({k: v for k, v in slots.items() if k in SLOT_KEYS})
        turn = Turn("clarify", shown, clar["question"], trace=trace)
        _log(session, turn, t0)
        return turn

    # a follow-up that keeps the cached intent also keeps the sub-question of the original question
    # ("Which team was the most reliable between 2014 and 2021?" -> "And since 2018?" is still a reliability ranking)
    route_text = message
    if followup and session.base_question and session.intent == intent and session.base_question != message:
        own = rule_scores(message, ex) if ex is not None else {}
        if max([v for k, v in own.items() if k not in ("out_of_scope", intent)] or [0]) < 2:
            route_text = f"{session.base_question} {message}"
            trace["routed_with"] = route_text
    r = route(intent, slots, route_text, subtype_hint=session.template if followup else None)
    if r.template is None:
        turn = Turn("rephrase", shown, REPHRASE, trace=trace)
        _log(session, turn, t0)
        return turn
    if r.missing:
        q = SLOT_QUESTIONS.get(r.missing, "Could you give me a bit more detail?")
        if r.missing == "driver2_id":
            q = q.format(driver=E.driver_name(slots["driver_id"]) if slots.get("driver_id") else "that driver")
        if r.missing == "race_id" and (slots.get("race_names") or slots.get("circuit_id")) and slots.get("season"):
            # the race was named but does not exist in the graph (e.g. a 2025 race)
            session.intent, session.template = intent, r.template.name
            session.cache = {k: v for k, v in slots.items() if k in SLOT_KEYS}
            what = " / ".join(slots.get("race_names") or [E.circuit_name(slots["circuit_id"])])
            turn = Turn("no_data", shown, f"{NO_DATA} There is no {slots['season']} {what} in the graph (it covers 1950-2024).",
                        trace={**trace, "template": r.template.name, "slots": entities_text(slots)})
            _log(session, turn, t0)
            return turn
        session.pending = {"kind": "slot", "slot": r.missing, "message": message, "intent": intent, "slots": slots}
        session.intent = intent
        session.cache.update({k: v for k, v in slots.items() if k in SLOT_KEYS})
        turn = Turn("clarify", shown, q, trace={**trace, "template": r.template.name, "missing": r.missing})
        _log(session, turn, t0)
        return turn

    tpl, params = r.template, r.params
    kg = get_kg()
    try:
        rows = kg.run(tpl.cypher, params)
    except Exception as exc:  # noqa: BLE001  - Neo4j down: say so instead of crashing the app
        turn = Turn("error", shown, KG_DOWN, trace={**trace, "template": tpl.name, "error_detail": f"{type(exc).__name__}: {exc}"})
        _log(session, turn, t0)
        return turn
    session.intent, session.template = intent, tpl.name
    session.cache = {k: v for k, v in slots.items() if k in SLOT_KEYS}
    if not followup or not session.base_question:
        session.base_question = message
    trace.update({"template": tpl.name, "template_description": tpl.description, "cypher": tpl.cypher.strip(),
                  "params": {k: v for k, v in params.items() if v is not None}, "rows": rows, "scope": tpl.scope,
                  "slots": entities_text(used_slots(slots, tpl)), "hops": tpl.hops, "graph": None})
    if not rows:
        turn = Turn("no_data", shown, NO_DATA, trace=trace)
        _log(session, turn, t0)
        return turn
    if tpl.graph:
        ids = [row[tpl.graph] for row in rows if row.get(tpl.graph) is not None]
        try:
            nodes, rels = kg.run_graph(SUBGRAPH[tpl.graph], {"ids": ids})
            trace["graph"] = {"nodes": nodes, "edges": rels}
        except Exception:  # noqa: BLE001
            trace["graph"] = None

    ent_txt = trace["slots"]
    prev = session.last_question if (followup and session.last_question and session.last_question != message) else None
    def prompt_for(model_id):
        fs = few_shot and model_id not in ZERO_SHOT_MODELS
        version = prompt_version or PROMPT_VERSION.get(model_id, DEFAULT_PROMPT_VERSION)
        return build_messages(message, intent, INTENTS[intent], ent_txt, tpl.name, tpl.description, tpl.scope, rows,
                              few_shot=fs, version=version, previous_question=prev)
    session.last_question = message
    prompts = {m: prompt_for(m) for m in models}     # each model may get a different prompt: log each one
    trace["prompt"] = prompts[models[0]]
    trace["prompts"] = prompts
    answers = []
    fb = fallback_text(rows, tpl.description)
    ctx = grounding_context(message, ent_txt, rows, tpl.scope)
    for m in models:
        if call_llm:
            res = chat(m, prompts[m])
        else:
            from .llm import LLMResult
            res = LLMResult(m, "", False, error="LLM disabled")
        answers.append({"model": m, "ok": res.ok, "text": res.text if res.ok else fb, "error": "" if res.ok else API_ERROR,
                        "error_detail": res.error, "latency_s": round(res.latency_s, 3), "input_tokens": res.input_tokens,
                        "output_tokens": res.output_tokens,
                        "unsupported_numbers": unsupported_numbers(res.text, ctx) if res.ok else []})
    turn = Turn("answer", shown, answers=answers, trace=trace)
    _log(session, turn, t0)
    return turn


def _log(session: Session, turn: Turn, t0: float, extra: dict | None = None):
    tr = turn.trace or {}
    rec = {"ts": dt.datetime.now().isoformat(timespec="seconds"), "session": session.session_id, "kind": turn.kind,
           "user_message": turn.message, "intent": tr.get("intent"), "classifier": tr.get("classifier"),
           "entities": tr.get("entities"), "slots": tr.get("slots"), "template": tr.get("template"),
           "cypher": tr.get("cypher"), "params": tr.get("params"), "results": tr.get("rows"),
           "prompt": tr.get("prompts") or tr.get("prompt"), "reply_text": turn.text,
           "answers": [{k: a[k] for k in ("model", "ok", "text", "error", "error_detail", "latency_s", "input_tokens", "output_tokens", "unsupported_numbers") if k in a}
                       for a in turn.answers],
           "cache_after": session.cache_view(), "total_latency_s": round(time.time() - t0, 3)}
    if tr.get("answering"):                       # a reply to a clarifying question: the question it completes
        rec["answering"] = tr["answering"]
    if extra:
        rec.update(extra)
    try:
        log_turn(rec)
    except OSError:
        pass
