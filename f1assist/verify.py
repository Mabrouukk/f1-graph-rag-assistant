"""Post-hoc grounding check used by the app AND by the evaluation (one implementation for both).

Every number, lap time and date in a model's answer must appear in the context the model was given
(the retrieved rows, the question, the extracted entities and the data scope). A number that does not is
reported, and the UI marks the answer, so a hallucinated figure is visible instead of silently trusted.
"""
from __future__ import annotations

import json
import re

NUM_RE = re.compile(r"(?<![\w.:])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.:])-?\d+(?:\.\d+)?")
TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(?:\.\d+)?\b")
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
LIST_MARK_RE = re.compile(r"(^|\n)\s*(?:\d{1,2}[.)]|[-*•])\s+")
DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−"), "-")


def clean_text(text: str) -> str:
    text = (text or "").translate(DASHES).replace(" ", " ").replace(" ", " ").replace("**", "")
    text = re.sub(r"(?<!\d)(\d{1,3}) (\d{3})(?!\d)", r"\1\2", text)          # "1 334" -> "1334"
    text = re.sub(r"\bP(\d{1,2})\b", r"P \1", text)                          # positions "P17" -> a checked number 17
    return re.sub(r"(?<=\s)(\d{1,2})[.)]\s+(?=[A-Z][A-Za-z ]{0,30}:)", " ", text)   # inline list markers "4. Average finish:"


def numbers_in(text: str) -> list[float]:
    text = LIST_MARK_RE.sub(r"\1", clean_text(text))        # list enumeration "1. ", "2) " is not a fact
    t = DATE_RE.sub(" ", TIME_RE.sub(" ", text))
    t = re.sub(r"(?<=\d)(st|nd|rd|th)\b", "", t)
    vals = []
    for m in NUM_RE.findall(t):
        try:
            vals.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return vals


def strings_in(text: str) -> set[str]:
    text = clean_text(text)
    return set(TIME_RE.findall(text)) | set(DATE_RE.findall(text))


def num_close(a: float, b: float) -> bool:
    return abs(a - b) < 0.006 or (b != 0 and abs(a - b) / abs(b) < 1e-3)


def num_variants(v: float) -> set[float]:
    """Accepted spellings of a context number: rounded, and a share 0-1 written as a percentage."""
    out = {v, round(v, 0), round(v, 1), round(v, 2)}
    if 0 < abs(v) <= 1:
        out |= {v * 100, round(v * 100, 0), round(v * 100, 1), round(v * 100, 2)}
    return out


def allowed_numbers(ctx: str) -> set[float]:
    nums = numbers_in(ctx)
    for d in DATE_RE.findall(ctx):                    # "1987-07-03" may be written "July 3, 1987"
        nums += [float(x) for x in d.split("-")]
    allowed = set()
    for n in nums:
        allowed |= num_variants(n) | num_variants(abs(n))   # "-2.9 pp" in the prompt may be written "lowered it by 2.9"
    return allowed


def unsupported_numbers(answer: str, ctx: str) -> list:
    """Numbers, lap times and dates in the answer that are not in the context."""
    allowed = allowed_numbers(ctx)
    bad = [n for n in numbers_in(answer) if not any(num_close(n, x) for x in allowed)]
    bad += [s for s in strings_in(answer) if s not in ctx]
    return [int(n) if isinstance(n, float) and n.is_integer() else n for n in bad]


def grounding_context(question: str, entities_text: str, rows, scope: str) -> str:
    """Everything the grounded-answer prompt shows the model (the persona mentions the years 1950-2024)."""
    from .llm import PERSONA
    return " ".join([PERSONA, question, entities_text or "", scope or "", json.dumps(rows, ensure_ascii=False, default=str)])
