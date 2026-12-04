"""Runs a scripted demo conversation through the full pipeline (with LLM calls) and writes the
turn log to logs/sample_turns.jsonl – an example of what the app logs for every turn."""
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from f1assist.config import LOG_DIR  # noqa: E402
from f1assist.pipeline import Session, handle  # noqa: E402

CONVERSATION = [
    "How many wins did Hamilton have at Silverstone before 2020?", "And in 2020?", "What about Norris?",
    "How many points did he score in 2019?", "What's the weather at Spa this weekend?", "How many wins did Schumacher get?",
    "Michael", "Who won the 2019 German Grand Prix?", "Who set the fastest lap?",
    "Which driver gained the most places from the grid at Monza in 2021?", "Who won the 2025 Monaco Grand Prix?",
    "Who drove for McLaren in 2020?", "Did Ferrari or Mercedes score more points in 2018?",
    "Predict Norris at the 2024 Miami Grand Prix starting from P3",
]

if __name__ == "__main__":
    live = os.path.join(LOG_DIR, "turns.jsonl")
    if os.path.exists(live):
        os.remove(live)
    s = Session()
    for msg in CONVERSATION:
        t = handle(msg, s, models=("openai/gpt-oss-120b", "allam-2-7b"))
        first = t.answers[0]["text"] if t.answers else t.text
        print(f"> {msg}\n  [{t.kind}] {first[:160]}")
    shutil.copy(live, os.path.join(LOG_DIR, "sample_turns.jsonl"))
    print("log ->", os.path.join(LOG_DIR, "sample_turns.jsonl"))
