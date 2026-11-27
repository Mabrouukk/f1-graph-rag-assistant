"""LLM layer: grounded-answer prompt (persona / context / task), zero-shot and few-shot variants,
an OpenAI-compatible client (Groq free tier), the API-failure fallback and token / latency accounting.
The language model never sees anything except the retrieved rows and the question metadata.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from .config import LLM_MODELS, settings

API_ERROR = "API connection error"

PERSONA = (
    "You are PitWall, the data engineer on a Formula 1 team's strategy desk. Fans ask you questions and you answer them "
    "from a Formula 1 knowledge graph (World Championship races 1950-2024). You are friendly and concise, and you are "
    "known for never stating a number or a name that the data does not show."
)

TASK_RULES = """Answer the question using ONLY the retrieved results above.
1. Answer in one to three conversational sentences. Lead with the direct answer.
2. Quote every number exactly as it appears in the results (you may drop a trailing ".0"); do not round, recompute or estimate.
3. Do not add any count, name, date or fact that is not in the results, even if you know it.
4. If the results do not contain what the question asks, say that the knowledge graph does not contain it.
5. Finish with one short sentence that starts with "Scope:" and states what the figures cover and exclude, based on the data scope line."""

TASK_RULES_V2 = TASK_RULES + """
6. Mention only the columns that answer the question; do not list the other columns.
7. If several rows are returned, name the first row as the answer and mention at most two more rows.
8. Never turn a figure into another unit or a percentage unless that exact value is in the results.
9. A short follow-up question ("And in 2020?", "What about Norris?") is about the extracted entities above: answer it from the retrieved results."""

# v3 (deployed): the 7B model copied "Norris" from the example in rule 9 into unrelated answers -> placeholders only
TASK_RULES_V3 = TASK_RULES_V2.replace('("And in 2020?", "What about Norris?")', '("And in <year>?", "What about <driver>?")')

FEW_SHOT = [
    {"question": "How many podiums did Leclerc get in 2022?", "intent": "driver_performance",
     "entities": "driver = Charles Leclerc; season = 2022", "template": "driver_stats",
     "scope": "Race results only (no sprint races). A podium = classified 1st-3rd.",
     "rows": [{"driver": "Charles Leclerc", "races": 22, "wins": 3, "podiums": 11, "points": 308.0, "dnfs": 4}],
     "answer": "Charles Leclerc finished on the podium 11 times in 2022, from 22 races (3 of them wins). "
               "Scope: race classifications for the 2022 season only; sprint races are not included."},
    {"question": "Who finished ahead more often, Norris or Ricciardo at McLaren?", "intent": "head_to_head",
     "entities": "driver = Lando Norris; driver 2 = Daniel Ricciardo; constructor = McLaren", "template": "head_to_head",
     "scope": "Only races where both drivers have a result; a retirement counts as finishing behind.",
     "rows": [{"driver_a": "Lando Norris", "driver_b": "Daniel Ricciardo", "shared_races": 44,
               "driver_a_finished_ahead": 32, "driver_b_finished_ahead": 12}],
     "answer": "Lando Norris came out on top: in their 44 races together at McLaren he finished ahead 32 times, "
               "Daniel Ricciardo 12 times. Scope: only races both drove for McLaren; a retirement counts as finishing behind."},
    {"question": "Who set the fastest lap in the 2019 French Grand Prix?", "intent": "race_facts",
     "entities": "race = 2019 French Grand Prix", "template": "race_results",
     "scope": "Official race classification of that Grand Prix.",
     "rows": [{"race": "2019 French Grand Prix", "finish_position": 1, "driver": "Lewis Hamilton", "constructor": "Mercedes"}],
     "answer": "The knowledge graph results I retrieved only show the finishing order (Lewis Hamilton won for Mercedes), "
               "not the fastest lap, so I can't tell you who set it. Scope: race classification of the 2019 French Grand Prix only."},
]


def _rows_block(rows: list[dict], max_rows: int = 25) -> str:
    shown = rows[:max_rows]
    lines = [json.dumps({k: v for k, v in r.items() if not k.endswith("_id")}, ensure_ascii=False) for r in shown]
    more = f"\n... ({len(rows) - max_rows} more rows not shown)" if len(rows) > max_rows else ""
    return "\n".join(lines) + more


TIME_PHRASE = re.compile(r"\b(in|for|during|before|after|since|until|from|between|of|by)?\s*(the\s+)?(YEAR(\s*(and|to|-)\s*YEAR)?|YEAR\s+season|YEARs)\b", re.I)


def standalone_question(previous_question: str, entities_text: str) -> str:
    """Deterministic rewrite of a follow-up: the previous question with its entities masked and its time phrase
    removed, applied to the current entities (e.g. 'how many wins did DRIVER have at CIRCUIT' for: ...)."""
    from .entities import extract
    masked = extract(previous_question).masked
    masked = re.sub(r"\s+", " ", TIME_PHRASE.sub(" ", masked)).strip(" ?")
    return f"{masked}? (for: {entities_text})"


def context_block(question, intent, intent_desc, entities_text, template, template_desc, scope, rows, previous_question=None) -> str:
    prev = ""
    if previous_question:
        prev = (f"Standalone form of this follow-up (previous question with the new entities): "
                f"{standalone_question(previous_question, entities_text)}\n")
    return (f"### Context\nUser question: {question}\n{prev}Detected intent: {intent} ({intent_desc})\n"
            f"Extracted entities: {entities_text or 'none'}\nCypher template: {template} ({template_desc})\n"
            f"Data scope: {scope}\nRetrieved results ({len(rows)} row{'s' if len(rows) != 1 else ''}):\n{_rows_block(rows)}")


def build_messages(question, intent, intent_desc, entities_text, template, template_desc, scope, rows,
                   few_shot: bool = False, version: int = 1, previous_question: str | None = None) -> list[dict]:
    rules = {1: TASK_RULES, 2: TASK_RULES_V2}.get(version, TASK_RULES_V3)
    msgs = [{"role": "system", "content": PERSONA}]
    if version < 2:
        previous_question = None
    if few_shot:
        # v2: the "context is insufficient" example goes first, so the last example the model sees is a normal answer
        examples = FEW_SHOT if version < 2 else [FEW_SHOT[2], FEW_SHOT[0], FEW_SHOT[1]]
        for ex in examples:
            msgs.append({"role": "user", "content": context_block(ex["question"], ex["intent"], "", ex["entities"],
                                                                  ex["template"], "", ex["scope"], ex["rows"])
                         + "\n\n### Task\n" + rules})
            msgs.append({"role": "assistant", "content": ex["answer"]})
    msgs.append({"role": "user", "content": context_block(question, intent, intent_desc, entities_text, template,
                                                          template_desc, scope, rows, previous_question) + "\n\n### Task\n" + rules})
    return msgs


@dataclass
class LLMResult:
    model: str
    text: str
    ok: bool
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    error: str = ""
    raw: str = field(default="", repr=False)


def _clean(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    return text.replace(" ", " ").replace(" ", " ").strip()


_client = None


def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI
        s = settings()
        if not s.groq_api_key:
            raise RuntimeError("missing API key")
        _client = OpenAI(api_key=s.groq_api_key, base_url=s.llm_base_url, timeout=60, max_retries=0)
    return _client


def chat(model: str, messages: list[dict], max_tokens: int = 400, temperature: float = 0.0, retries: int = 3) -> LLMResult:
    extra = {"reasoning_effort": "low"} if model.startswith("openai/gpt-oss") else {}
    if model.startswith("qwen/"):
        extra = {"reasoning_format": "hidden"}
    t0 = time.time()
    last = ""
    for attempt in range(retries + 1):
        try:
            resp = _get_client().chat.completions.create(model=model, messages=messages, temperature=temperature,
                                                         max_tokens=max_tokens, extra_body=extra)
            text = _clean(resp.choices[0].message.content)
            if not text:
                raise RuntimeError("empty completion")
            u = resp.usage
            return LLMResult(model, text, True, time.time() - t0, getattr(u, "prompt_tokens", 0) or 0,
                             getattr(u, "completion_tokens", 0) or 0, raw=resp.choices[0].message.content or "")
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
            rate_limited = "429" in last or "rate" in last.lower()
            if attempt < retries and (rate_limited or "timeout" in last.lower() or "empty completion" in last):
                time.sleep(min(30, 4 * (attempt + 1)) if rate_limited else 1.5)
                continue
            break
    return LLMResult(model, "", False, time.time() - t0, error=last)


def fallback_text(rows: list[dict], template_desc: str, max_rows: int = 5) -> str:
    """Direct reading of the retrieved rows (used when the API call fails or no key is configured)."""
    if not rows:
        return "The knowledge graph has no data for that question."
    parts = []
    for r in rows[:max_rows]:
        items = []
        for k, v in r.items():
            if k.endswith("_id") or v is None:
                continue
            if isinstance(v, float) and v.is_integer():
                v = int(v)
            if isinstance(v, list):
                v = ", ".join(map(str, v[:12])) + (" ..." if len(v) > 12 else "")
            items.append(f"{k.replace('_', ' ')}: {v}")
        parts.append("; ".join(items))
    more = f" (+{len(rows) - max_rows} more rows)" if len(rows) > max_rows else ""
    return f"From the knowledge graph ({template_desc.rstrip('.')}): " + " | ".join(parts) + more


def available_models() -> list[str]:
    return list(LLM_MODELS)
