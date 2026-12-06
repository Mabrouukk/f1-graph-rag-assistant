"""Qualitative sheet: 1-5 fluency rubric for two raters + a causal-language flag, covering the answers of every
compared model to the 4 questions per intent (9 graph intents + out-of-scope = 40 questions).

    python eval/qualitative_sheet.py            # prints the items and writes eval/results/qualitative_sheet.csv
    python eval/qualitative_sheet.py --summary  # after both raters filled the sheet: mean fluency, agreement, causal flags

The score columns are rater1_fluency, rater2_fluency (1-5) and causal_language (Y/N). In the submitted sheet they
were filled in two passes with the model names hidden: rater1 = pass A (each answer alone, shuffled order),
rater2 = pass B (the answers to one question side by side). The files are in eval/results/qualitative_passes/.
The auto_causal_hint column is only a keyword hint, not a score.

Fluency rubric
 5  natural, clear and concise; reads like a knowledgeable person; no awkward phrasing
 4  clear and correct English with minor awkwardness or slight verbosity
 3  understandable but stiff, repetitive, list-like, or noticeably too long
 2  hard to follow: broken sentences, raw column names, formatting noise
 1  not a usable answer (empty, garbled, wrong language)
"""
import argparse
import os
import re

import pandas as pd

from common import RESULTS, load_testset
from f1assist.config import LLM_MODELS
from f1assist.pipeline import REFUSAL

CAUSAL = re.compile(r"\b(because|caused|causes|due to|leads? to|results? in|thanks to|guarantees?)\b", re.I)
SHEET = os.path.join(RESULTS, "qualitative_sheet.csv")


def build(version: int):
    ts = load_testset()
    answers = pd.read_csv(os.path.join(RESULTS, f"llm_answers_v{version}.csv"))
    answers = answers[answers["style"] == "few"]
    items = [i for i in ts["items"] if i["category"] != "empty" and i["expect"] != "clarify"]   # clarify items have no answer to rate
    rows = []
    for it in items:
        q = " → ".join(it["turns"])
        if it["expect"] == "refusal":
            rows.append({"item": it["id"], "intent": it["intent"], "question": q, "model": "pipeline refusal (no LLM call)", "answer": REFUSAL})
            continue
        for m in LLM_MODELS:
            a = answers[(answers["item"] == it["id"]) & (answers["model"] == m)]
            rows.append({"item": it["id"], "intent": it["intent"], "question": q, "model": m,
                         "answer": a["answer"].iloc[0] if len(a) and isinstance(a["answer"].iloc[0], str) else ""})
    df = pd.DataFrame(rows)
    df["auto_causal_hint"] = df["answer"].fillna("").map(lambda t: "check" if CAUSAL.search(t) else "")
    df["rater1_fluency"] = ""
    df["rater2_fluency"] = ""
    df["causal_language"] = ""
    df["notes"] = ""
    n_q = df["item"].nunique()
    print(f"Qualitative sheet: {n_q} questions ({df['intent'].nunique()} intents x 4), {len(df)} answers to rate\n")
    for (item, q), g in df.groupby(["item", "question"], sort=False):
        print(f"[{item}] {q}")
        for _, r in g.iterrows():
            print(f"   - {r['model']}: {str(r['answer'])[:300]}")
        print()
    if os.path.exists(SHEET):
        old = pd.read_csv(SHEET)
        if old[["rater1_fluency", "rater2_fluency"]].notna().any().any():
            print(f"NOTE: {SHEET} already has scores; not overwritten. Delete it to regenerate.")
            return
    df.to_csv(SHEET, index=False)
    print(f"written {SHEET} – fill rater1_fluency, rater2_fluency (1-5) and causal_language (Y/N) by hand")


def summary():
    df = pd.read_csv(SHEET)
    df = df.dropna(subset=["rater1_fluency", "rater2_fluency"])
    if df.empty:
        print("No scores yet: the two raters must fill the sheet first.")
        return
    df["mean_fluency"] = (df["rater1_fluency"] + df["rater2_fluency"]) / 2
    df["agree_exact"] = df["rater1_fluency"] == df["rater2_fluency"]
    df["agree_within1"] = (df["rater1_fluency"] - df["rater2_fluency"]).abs() <= 1
    df["causal"] = df["causal_language"].astype(str).str.upper().str.startswith("Y")
    s = df.groupby("model").agg(n=("item", "count"), fluency=("mean_fluency", "mean"), rater1=("rater1_fluency", "mean"),
                                rater2=("rater2_fluency", "mean"), exact_agreement=("agree_exact", "mean"),
                                within_one=("agree_within1", "mean"), causal_rate=("causal", "mean")).round(3)
    try:
        from sklearn.metrics import cohen_kappa_score
        print("Cohen's weighted kappa (quadratic):", round(cohen_kappa_score(df["rater1_fluency"].astype(int), df["rater2_fluency"].astype(int), weights="quadratic"), 3))
    except Exception:  # noqa: BLE001
        pass
    print(s.to_string())
    s.to_csv(os.path.join(RESULTS, "qualitative_summary.csv"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--version", type=int, default=2)
    a = ap.parse_args()
    summary() if a.summary else build(a.version)
