"""Prediction explainer: run the saved model on one row, compute the live local explanation, fetch
pre-race graph facts (strictly before the race date) and ask a language model to explain the result
without causal language. Also provides the deterministic fallback and the fidelity check."""
from __future__ import annotations

import re

from .. import entities as E
from ..kg import get_kg
from ..llm import API_ERROR, chat
from ..verify import unsupported_numbers
from ..templates import T
from . import model as M
from .features import LABEL, SPEC, to_display

# words a reader would use for each feature (for the fidelity metric)
FEATURE_TERMS = {
    "grid_pos": ["grid", "starting position", "starting slot", "starts from", "starting from", "start from", "starts on",
                 "starting on", "pole", "on the grid", "grid slot", "grid position", "starting spot", "start position"],
    "front_row": ["front row", "front-row"],
    "pit_lane_start": ["pit lane", "pit-lane"],
    "quali_pos": ["qualifying position", "qualified", "qualifying result", "in qualifying he", "qualifying spot"],
    "quali_gap_pct": ["gap to pole", "off pole", "slower than pole", "qualifying gap", "qualifying pace", "gap", "off the pole time",
                      "slower than the pole", "pole time"],
    "grid_vs_quali": ["penalty", "grid minus qualifying", "dropped back", "grid drop", "places from qualifying", "qualifying to the grid",
                      "grid penalty", "moved back", "behind where he qualified", "lost places", "gained places from qualifying"],
    "drv_podium_rate_last5": ["recent podium", "last 5 starts", "last five starts", "last five races", "last 5 races", "recent form",
                              "podium rate", "recent podiums"],
    "drv_finish_pct_last5": ["finishing percentile", "recent finishing", "recent finishes", "average finish", "finished lately",
                             "recent results", "where he has finished"],
    "drv_dnf_rate_last10": ["dnf rate", "retirement rate", "did not finish", "dnfs", "retirements"],
    "drv_career_starts": ["career starts", "experience", "starts in his career", "earlier starts", "races of experience"],
    "drv_career_podium_rate": ["career podium", "career record", "podiums over his career", "career-long"],
    "con_podium_rate_last5": ["team podium", "team's podium", "team's recent podium", "car's recent podium", "team has been on the podium"],
    "con_finish_pct_last5": ["team finishing", "team's finishing", "team's recent finishes", "team's average finish", "car's recent",
                             "team has finished", "how the team has finished", "team's recent results", "team's form"],
    "con_mech_dnf_rate_last10": ["mechanical", "reliability", "breakdowns"],
    "drv_champ_pos_before": ["championship position", "in the championship", "championship standing", "standings position",
                             "place in the championship", "championship leader", "leads the championship", "leading the championship"],
    "drv_points_share_before": ["points share", "share of the leader", "leader's points", "% of the leader", "percentage of the leader",
                                "points relative to the leader", "points tally", "points standing", "his points"],
    "drv_wins_before": ["wins this season", "wins so far", "season wins", "wins before", "victories this season", "wins already"],
    "con_champ_pos_before": ["team championship", "constructors' championship", "constructors championship", "team's championship",
                             "team's place", "team's standing", "team's championship standing", "constructors' standings"],
    "con_points_share_before": ["team points", "team's points", "leading team", "percentage of the leading team", "team's points share",
                                "points haul"],
    "field_size": ["field size", "cars starting", "starters", "number of cars", "cars on the grid"],
}
CAUSAL_RE = re.compile(r"\b(because of|caused|causes|cause|due to|leads? to|results? in|thanks to|makes? (him|her|it)|"
                       r"ensures?|guarantees?|is why|responsible for)\b", re.I)

PERSONA = ("You are PitWall, a friendly Formula 1 analyst who explains a podium-prediction model to fans who know racing "
           "but not statistics.")
TASK = """Explain this prediction to a non-technical Formula 1 fan in 4 to 6 sentences.
1. Start with the predicted podium probability and the predicted class, exactly as given.
2. Say which features pushed the probability UP and which pushed it DOWN, naming the 2-3 strongest of each and roughly how much (in percentage points, as given).
3. Describe contributions as what the model relies on ("the model relies on...", "this pushed the estimate up"), never as causes of a podium. Do not use words such as "because", "causes", "leads to", "due to" or "guarantees" about features.
4. You may mention the pre-race graph facts as background, but only those listed; they were not inputs of the model.
5. Do not invent any feature, value, fact or result that is not in the context, and do not say how the race actually ended."""


TASK_V2 = TASK + """
6. Use plain racing language for features, never the technical feature names: e.g. "starting third on the grid",
   "his recent podium record", "how the team has finished lately", "his place in the championship".
7. Put the explanation in this order: the probability, what pushed it up, what pushed it down, then one sentence of background facts."""

# v3 (deployed, post-evaluation fix): ALLaM-7B copied the v2 example "starting third on the grid" for a driver starting
# 17th, so the concrete examples are replaced by placeholders.
TASK_V3 = TASK_V2.replace('e.g. "starting third on the grid",', 'patterns (fill in the real values, never copy\n   these placeholders): "starting <N>th on the grid",')

# v4 (post-audit fix): gpt-oss-20b turned the fact "classified_finishes=19" into "finished 19 of its last 20 cars in the
# top three". The pre-race facts are now given as complete sentences (fact_sentence) and two rules pin their meaning.
TASK_V4 = TASK_V3 + """
8. Repeat a background fact with exactly the meaning of its sentence: "classified at the finish" means the car reached
   the end of the race in any position, not a podium. Do not combine or extend the facts.
9. A feature listed under UP pushed the probability up and a feature listed under DOWN pushed it down; never swap them."""


def _fmt(name, value):
    if value is None:
        return "not applicable"
    s = SPEC[name]
    v = to_display(name, value)
    if s.kind == "pct":
        return f"{v:.1f}%"
    if s.kind in ("bool", "derived") and name != "grid_vs_quali":
        return "yes" if value else "no"
    if name == "quali_gap_pct":
        return f"{value:.2f}% slower than pole"
    return f"{v:g}"


def _fmt_plain(name, value):
    """v4: signed values spelled out, so the model cannot flip their meaning ("-2" read as "two places behind")."""
    out = _fmt(name, value)
    if name == "grid_vs_quali" and value is not None:
        v = int(value)
        if v < 0:
            out += f" (starts {-v} place{'s' if v != -1 else ''} AHEAD of his qualifying position)"
        elif v > 0:
            out += f" (starts {v} place{'s' if v != 1 else ''} BEHIND his qualifying position, e.g. a grid penalty)"
        else:
            out += " (starts exactly where he qualified)"
    return out


def _n(v):
    return int(v) if isinstance(v, float) and v.is_integer() else v


def fact_sentence(template: str, row: dict, race: dict) -> str:
    """One plain sentence per pre-race fact, so the explainer cannot misread a column name."""
    if template == "pre_driver_circuit_record":
        best = f"best finish there P{row['best_finish_here']}" if row.get("best_finish_here") else "no classified finish there"
        return (f"Before this race, {row['driver']} had {row['previous_starts_here']} earlier race starts at {row['circuit']}, "
                f"with {row['wins_here']} wins and {row['podiums_here']} podiums ({best}).")
    if template == "pre_driver_season_so_far":
        return (f"Earlier in the {race['year']} season, before this race, {row['driver']} started {row['races_this_season_before']} "
                f"races and scored {_n(row['points_before'])} points, {row['wins_before']} wins and {row['podiums_before']} podiums.")
    if template == "pre_constructor_reliability":
        return (f"In {row['constructor']}'s last {row['recent_car_entries']} car entries before this race, "
                f"{row['classified_finishes']} cars were classified at the finish (reached the end of the race in any position) "
                f"and {row['podiums_in_those_entries']} finished on the podium.")
    return ", ".join(f"{k}={v}" for k, v in row.items())


def graph_facts(driver_id: int, race: dict | None, constructor_id: int | None) -> list[dict]:
    """Pre-race facts from the knowledge graph, restricted to races dated strictly before the scored race."""
    if race is None:
        return []
    try:
        kg = get_kg()
        return _graph_facts(kg, driver_id, race, constructor_id)
    except Exception:  # noqa: BLE001  - graph down: explain without background facts
        return []


def _graph_facts(kg, driver_id, race, constructor_id):
    facts = []
    for name, params in [("pre_driver_circuit_record", {"driver_id": driver_id, "circuit_id": race["circuit_id"], "before_date": race["date"]}),
                         ("pre_driver_season_so_far", {"driver_id": driver_id, "before_date": race["date"], "season": race["year"]}),
                         ("pre_constructor_reliability", {"constructor_id": constructor_id, "before_date": race["date"]})]:
        if any(v is None for v in params.values()):
            continue
        rows = kg.run(T[name].cypher, params)
        if rows and any(v not in (None, 0) for k, v in rows[0].items() if k not in ("driver", "circuit", "constructor")):
            facts.append({"template": name, "description": T[name].description, "cypher": T[name].cypher.strip(),
                          "params": params, "row": rows[0], "sentence": fact_sentence(name, rows[0], race)})
    return facts


def top_contributions(contrib: dict, k: int = 3):
    pos = sorted([(f, v) for f, v in contrib.items() if v > 0], key=lambda x: -x[1])[:k]
    neg = sorted([(f, v) for f, v in contrib.items() if v < 0], key=lambda x: x[1])[:k]
    return pos, neg


def build_messages(driver: str, race_label: str, row: dict, pred: dict, shap: dict, facts: list[dict], global_imp: list[dict],
                   version: int = 2):
    pos, neg = top_contributions(shap["contributions"])
    fmt = _fmt_plain if version >= 4 else _fmt          # v1-v3 kept byte-identical to the evaluated prompts
    feat_lines = "\n".join(f"- {LABEL[f]}: {fmt(f, row.get(f))}" for f in M.features())
    up = "\n".join(f"- {LABEL[f]} = {fmt(f, row.get(f))}: +{v * 100:.1f} percentage points" for f, v in pos) or "- none"
    down = "\n".join(f"- {LABEL[f]} = {fmt(f, row.get(f))}: {v * 100:.1f} percentage points" for f, v in neg) or "- none"
    glob = "\n".join(f"- {LABEL[g['feature']]} (mean |SHAP| {g['mean_abs_shap'] * 100:.1f} pp)" for g in global_imp[:6])
    if version >= 4:
        fact_lines = "\n".join(f"- {f.get('sentence') or fact_sentence(f['template'], f['row'], {'year': ''})}" for f in facts) or "- none available"
    else:
        fact_lines = "\n".join(f"- {f['description']}: " + ", ".join(f"{k}={v}" for k, v in f["row"].items()) for f in facts) or "- none available"
    ctx = (f"### Context\nDriver: {driver}\nRace: {race_label}\n"
           f"Predicted podium probability: {pred['probability'] * 100:.1f}%\n"
           f"Predicted class: {'PODIUM' if pred['podium'] else 'NO PODIUM'} (decision threshold {pred['threshold'] * 100:.1f}%, chosen on validation in Milestone 1)\n"
           f"Average prediction before looking at this driver's features (SHAP base value): {shap['base_value'] * 100:.1f}%\n"
           f"Feature values:\n{feat_lines}\n"
           f"Strongest contributions pushing the probability UP (live SHAP for this row):\n{up}\n"
           f"Strongest contributions pushing the probability DOWN:\n{down}\n"
           f"Global SHAP importance found in Milestone 1 (300 test rows):\n{glob}\n"
           f"Pre-race facts from the knowledge graph (races strictly before this race):\n{fact_lines}")
    return [{"role": "system", "content": PERSONA},
            {"role": "user", "content": ctx + "\n\n### Task\n" + {1: TASK, 2: TASK_V2, 3: TASK_V3}.get(version, TASK_V4)}]


def fallback_explanation(row, pred, shap) -> str:
    pos, neg = top_contributions(shap["contributions"])
    up = ", ".join(f"{LABEL[f].lower()} ({_fmt_plain(f, row.get(f))}, +{v * 100:.1f} pp)" for f, v in pos) or "nothing"
    down = ", ".join(f"{LABEL[f].lower()} ({_fmt_plain(f, row.get(f))}, {v * 100:.1f} pp)" for f, v in neg) or "nothing"
    return (f"The model gives a {pred['probability'] * 100:.1f}% podium probability ({'podium' if pred['podium'] else 'no podium'} "
            f"at the {pred['threshold'] * 100:.1f}% threshold), starting from an average of {shap['base_value'] * 100:.1f}%. "
            f"Pushing the estimate up: {up}. Pushing it down: {down}. These are what the model relies on, not causes of the result.")


def explain(driver_id: int, race: dict | None, constructor_id: int | None, row: dict, model_id: str, call_llm: bool = True,
            with_lime: bool = True, version: int | None = None):
    from ..config import EXPLAIN_PROMPT_VERSION
    version = version or EXPLAIN_PROMPT_VERSION.get(model_id, 4)
    pred = M.predict(row)
    shap = M.shap_local(row)
    facts = graph_facts(driver_id, race, constructor_id)
    msgs = build_messages(E.driver_name(driver_id), E.race_label(race["id"]) if race else "an unspecified race", row, pred, shap,
                          facts, M.global_importance(), version=version)
    if call_llm:
        res = chat(model_id, msgs, max_tokens=500)
    else:
        from ..llm import LLMResult
        res = LLMResult(model_id, "", False, error="LLM disabled")
    text = res.text if res.ok else fallback_explanation(row, pred, shap)
    out = {"prediction": pred, "shap": shap, "facts": facts, "messages": msgs, "explanation": text, "ok": res.ok,
           "error": "" if res.ok else API_ERROR, "error_detail": res.error, "model": model_id, "latency_s": res.latency_s,
           "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
           "unsupported_numbers": unsupported_numbers(text, " ".join(m["content"] for m in msgs)) if res.ok else []}
    if with_lime:
        out["lime"] = M.lime_local(row)
    return out


def _norm_text(text: str) -> str:
    t = text.lower()
    for ch in ("\u2011", "\u2010", "\u2013", "\u2014"):
        t = t.replace(ch, "-")
    return t.replace("\u202f", " ").replace("\u00a0", " ").replace("\u2019", "'")


def mentioned_features(text: str) -> set[str]:
    """Features a reader would recognise in the text (longest phrase first, each occurrence counted once)."""
    t = _norm_text(text)
    pairs = []
    for f, terms in FEATURE_TERMS.items():
        for term in set(terms + [LABEL[f].lower(), LABEL[f].split(",")[0].lower()]):
            pairs.append((term, f))
    found = set()
    for term, f in sorted(pairs, key=lambda x: -len(x[0])):
        pat = r"(?<![a-z])" + re.escape(term) + r"(?![a-z])"
        if re.search(pat, t):
            found.add(f)
            t = re.sub(pat, " ", t)
    return found


UP_RE = re.compile(r"\b(up|boost\w*|rais\w*|increas\w*|add\w*|lift\w*|help\w*|support\w*|positive\w*|in favou?r)\b|\(\+|\+\d")
DOWN_RE = re.compile(r"\b(down|lower\w*|reduc\w*|pull\w*|drag\w*|decreas\w*|negative\w*|hurt\w*|against|weigh\w*)\b|\(-|(?<![\w.])-\d")


PP_RE = re.compile(r"([+-]?)\s?(\d+(?:\.\d+)?)\s*(?:pp\b|percentage[- ]points?|points? (?:up|down))")


def direction_errors(text: str, contributions: dict) -> list[str]:
    """Contributions quoted with the wrong direction. Every 'x pp' in the text is matched to the feature whose local SHAP
    value it quotes (|SHAP| x 100 = x); its stated direction is the explicit sign, else the last up/down word before it in
    the same sentence. A feature stated UP whose SHAP value is negative (or the reverse) is an error."""
    t = _norm_text(text)
    bad = []
    for m in PP_RE.finditer(t):
        val = float(m.group(2))
        if val < 0.1:
            continue
        feats = [f for f, v in contributions.items() if abs(abs(v) * 100 - val) < 0.051]
        signs = {contributions[f] > 0 for f in feats}
        if len(signs) != 1:
            continue                                       # the number matches no feature, or features of both signs
        if m.group(1):
            stated_up = m.group(1) == "+"
        else:
            before = re.split(r"[.;\n]", t[:m.start()])[-1]
            ups, downs = [x.end() for x in UP_RE.finditer(before)], [x.end() for x in DOWN_RE.finditer(before)]
            if not ups and not downs:
                continue
            stated_up = max(ups or [-1]) > max(downs or [-1])
        if stated_up != signs.pop():
            bad += feats
    return sorted(set(bad))


def fidelity(text: str, contributions: dict, k: int = 3) -> dict:
    """Do the features named in the explanation match the strongest local contributions?"""
    pos, neg = top_contributions(contributions, k)
    top = {f for f, _ in pos + neg}
    top_abs = {f for f, _ in sorted(contributions.items(), key=lambda kv: -abs(kv[1]))[:2 * k]}
    named = mentioned_features(text)
    # grid features overlap in wording ("pole", "front row"): credit the grid group once
    recall = len(named & top) / len(top) if top else 1.0
    precision = len(named & top_abs) / len(named) if named else 0.0
    return {"named": sorted(named), "top_local": sorted(top), "recall_top": round(recall, 3), "precision": round(precision, 3),
            "causal_flag": bool(CAUSAL_RE.search(text)), "direction_errors": direction_errors(text, contributions)}
