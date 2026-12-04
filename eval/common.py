"""Shared evaluation helpers: gold-parameter resolution, answer metrics and a disk cache for LLM calls."""
import hashlib
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from f1assist import entities as E  # noqa: E402
from f1assist.gazetteer import gazetteer, norm  # noqa: E402
from f1assist.llm import chat  # noqa: E402

RESULTS = os.path.join(ROOT, "eval", "results")
CACHE_PATH = os.path.join(RESULTS, "llm_cache.jsonl")
os.makedirs(RESULTS, exist_ok=True)


def load_testset(path=None):
    return json.load(open(path or os.path.join(ROOT, "eval", "qa_testset.json"), encoding="utf-8"))


# ------------------------------------------------------------------ gold parameters
def gold_params(p: dict) -> dict:
    """Entity names in the test set -> graph ids (exact lookups, independent of the entity extractor)."""
    g = gazetteer()
    out = {"driver_id": None, "driver2_id": None, "constructor_id": None, "circuit_id": None, "race_id": None,
           "year_from": None, "year_to": None, "limit": 5, "metric": "wins", "min_entries": 20, "teammates_only": False,
           "order": "asc", "race_name": None, "constructor2_id": None, "country": None}

    def drv(name):
        n = norm(name)
        ids = [d["id"] for d in g["drivers"] if norm(f"{d['forename']} {d['surname']}") == n]
        assert len(ids) == 1, (name, ids)
        return ids[0]

    for k, v in p.items():
        if k == "driver":
            out["driver_id"] = drv(v)
        elif k == "driver2":
            out["driver2_id"] = drv(v)
        elif k == "constructor":
            out["constructor_id"] = next(c["id"] for c in g["constructors"] if c["ref"] == v)
        elif k == "constructor2":
            out["constructor2_id"] = next(c["id"] for c in g["constructors"] if c["ref"] == v)
        elif k == "circuit":
            out["circuit_id"] = next(c["id"] for c in g["circuits"] if c["ref"] == v)
        elif k == "race":
            out["race_id"] = next(r["id"] for r in g["races"] if r["year"] == v[0] and r["name"] == v[1])
        elif k == "season":
            out["year_from"] = out["year_to"] = v
        else:
            out[k] = v
    return out


# ------------------------------------------------------------------ answer metrics
WORD_NUM = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
            "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
            "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "once": 1, "twice": 2}
REFUSAL_RE = re.compile(r"(does(?:n't| not) (?:contain|include|have|show|cover|list|provide)|do(?:n't| not) have|no (?:data|information|record)|"
                        r"not (?:in|available|included|part of|provided|recorded|shown)|can(?:no|')t (?:tell|answer|say|determine|provide)|"
                        r"unable to|insufficient|isn't (?:in|available|included|recorded)|not able to|doesn't tell)", re.I)


# the number / date checks are shared with the app (f1assist/verify.py), so the metric and the UI warning agree
from f1assist.verify import (DATE_RE, TIME_RE, allowed_numbers, clean_text, num_close as _num_close,  # noqa: E402,F401
                             num_variants as _num_variants, numbers_in, strings_in)


def flatten(value):
    if isinstance(value, list):
        for x in value:
            yield from flatten(x)
    elif isinstance(value, dict):
        for x in value.values():
            yield from flatten(x)
    else:
        yield value


def gold_values(rows, columns, k):
    vals = []
    for r in rows[:k]:
        for c in columns:
            for v in flatten(r.get(c)):
                if v is not None:
                    vals.append(v)
    return vals


def value_in_answer(v, answer: str) -> bool:
    answer = clean_text(answer)
    a = norm(answer)
    if isinstance(v, bool):
        return True
    if isinstance(v, (int, float)):
        nums = numbers_in(answer) + [float(n) for w, n in WORD_NUM.items() if re.search(rf"\b{w}\b", answer.lower())]
        return any(_num_close(n, x) for n in nums for x in _num_variants(float(v)))
    s = str(v)
    if TIME_RE.fullmatch(s) or DATE_RE.fullmatch(s):
        if s in answer:
            return True
        if DATE_RE.fullmatch(s):        # accept "29 July 1981" for 1981-07-29
            y, m, d = s.split("-")
            months = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
            return y in answer and months[int(m) - 1] in answer.lower() and str(int(d)) in re.findall(r"\d+", answer)
        return False
    ns = norm(s)
    if ns in a:
        return True
    toks = ns.split()
    if len(toks) >= 2 and toks[-1] in a.split():        # surname for driver names
        return True
    if ns.endswith(" grand prix") and ns.replace(" grand prix", "") in a:
        return True
    return False


def correctness(answer: str, gold_rows, columns, k) -> float:
    vals = gold_values(gold_rows, columns, k)
    if not vals:
        return float("nan")
    return sum(value_in_answer(v, answer) for v in vals) / len(vals)


def context_text(question, entities_text, rows, scope):
    from f1assist.llm import PERSONA
    return " ".join([PERSONA, question, entities_text or "", scope or "", json.dumps(rows, ensure_ascii=False)])


def unsupported(answer: str, ctx: str, rows=None):
    """Numbers and driver/constructor names in the answer that are not in the context."""
    allowed = allowed_numbers(ctx)
    bad_nums = [n for n in numbers_in(answer) if not any(_num_close(n, x) for x in allowed)]
    bad_strings = [s for s in strings_in(answer) if s not in ctx]
    ex = E.extract(answer)
    nctx = norm(ctx)
    bad_names = []
    for d in ex.drivers:
        cands = d.candidates or []
        if not any(norm(E._tables()["drivers"][c]["surname"]) in nctx for c in cands):
            bad_names.append(d.text)
    for cid in ex.constructors:                       # every team named (a proper noun: "personal life" is not the team Life)
        name = E.constructor_name(cid)
        aliases = [k for k, v in E._tables()["cons_alias"].items() if cid in v]
        if norm(name) in nctx or any(al in nctx for al in aliases):
            continue
        spans = [m.group(0) for al in aliases + [norm(name)] for m in re.finditer(rf"\b{re.escape(al)}\b", answer, re.I)]
        if any(sp[:1].isupper() for sp in spans):
            bad_names.append(name)
    return bad_nums, bad_strings, bad_names


def faithful(answer, ctx) -> tuple[bool, dict]:
    n, s, names = unsupported(answer, ctx)
    return (not n and not s and not names), {"numbers": n, "strings": s, "names": names}


def is_refusal(answer: str) -> bool:
    return bool(REFUSAL_RE.search(answer))


# ------------------------------------------------------------------ cached LLM calls
_cache = None


def _load_cache():
    global _cache
    if _cache is None:
        _cache = {}
        if os.path.exists(CACHE_PATH):
            for line in open(CACHE_PATH, encoding="utf-8"):
                try:
                    rec = json.loads(line)
                    _cache[rec["key"]] = rec
                except json.JSONDecodeError:
                    pass
    return _cache


def cached_chat(model, messages, max_tokens=400, tag=""):
    key = hashlib.sha256(json.dumps([model, messages, max_tokens], ensure_ascii=False).encode()).hexdigest()
    cache = _load_cache()
    if key in cache and cache[key]["ok"]:
        return cache[key]
    if os.getenv("EVAL_CACHE_ONLY") == "1":       # replay only (e.g. when the daily API quota is exhausted)
        return cache.get(key) or {"key": key, "model": model, "tag": tag, "ok": False, "text": "", "latency_s": 0.0,
                                  "input_tokens": 0, "output_tokens": 0, "error": "not in cache"}
    res = chat(model, messages, max_tokens=max_tokens, retries=6)
    rec = {"key": key, "model": model, "tag": tag, "ok": res.ok, "text": res.text, "latency_s": res.latency_s,
           "input_tokens": res.input_tokens, "output_tokens": res.output_tokens, "error": res.error}
    cache[key] = rec
    with open(CACHE_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    time.sleep(0.4)
    return rec
