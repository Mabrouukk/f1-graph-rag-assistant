"""Error analysis: group every failure by the stage where it happened, with examples.
  intent        wrong intent / refused or asked to rephrase an answerable question
  entity        wrong or missing entity (driver, team, circuit, race, season)
  query         wrong template or rows that differ from the gold template
  misread       the LLM answer misses or changes a gold fact although the rows contained it (no invented facts)
  hallucination the LLM answer contains a number, date or name that is not in the retrieved context
Inputs: qa_pipeline_stages.csv (eval_qa.py), llm_answers_v{1,2}.csv (eval_llm.py),
intent_predictions*.csv (eval_intents.py). Writes eval/results/error_analysis.md
    python eval/error_analysis.py
"""
import json
import os

import pandas as pd

from common import RESULTS

HISTORY = """### Failures found during development and fixed (with the fix)

| Stage | Example | Cause | Fix |
|---|---|---|---|
| entity | "What was Ferrari's points haul in 2022?" → classified as driver_performance; "Count Red Bull's victories" → rephrase | the possessive `'s` was kept, so "ferrari's" did not match the team alias | possessives stripped in `norm()`; intent accuracy rose (rules 0.758→0.833, embedding 0.758→0.818, hybrid 0.939→0.985) |
| entity | "Compare Hamilton and Rosberg as teammates" → clarification (Nico or Keke?) | surname shared by two drivers | context narrowing: a namesake must share seasons with the other driver named (Keke never raced with Hamilton) |
| entity | "Who won the race at the Red Bull Ring in 2020?" → team Red Bull | team aliases were matched before circuit names | multi-word circuit names are matched before team aliases |
| entity | "Which driver gained the most places…" → matched the 1950s driver *Paddy Driver* | surnames that are also English words | such surnames only match when capitalised mid-sentence |
| intent | "How many points did **he** score in 2019?" → constructor_performance | the pronoun was invisible to the embedding | pronouns he/his/him are masked as DRIVER |
| entity | "Verstappen vs Perez in 2023" inherited *Silverstone* from an earlier turn | a two-driver comparison looked like a short follow-up | a message naming two drivers is never a follow-up; prompts only list the slots the template uses |
| hallucination | follow-up "And in 2020?" answered with "the 2020 French Grand Prix fastest lap" (gpt-oss, few-shot v1) | elliptical question + the last few-shot example was about a fastest lap | prompt v2: standalone rewrite of follow-ups, few-shot order changed (see before/after) |
"""


def main():
    st = pd.read_csv(os.path.join(RESULTS, "qa_pipeline_stages.csv"))
    out = ["# Error analysis", "", "## Pipeline stages on the QA test set (deployed system)", ""]
    out.append(f"{len(st)} conversations; correct up to retrieval: {st['stage_ok'].mean():.1%}.")
    bad = st[~st["stage_ok"]]
    if len(bad):
        out.append("")
        out.append(bad[["id", "conversation", "failure_stage"]].to_markdown(index=False))
    else:
        out.append("No intent, entity or query failure remains on the 44 conversations (ambiguous names, follow-ups, "
                   "out-of-scope and empty results included).")
    ip = os.path.join(RESULTS, "intent_predictions.csv")
    if os.path.exists(ip):
        p = pd.read_csv(ip)
        out += ["", "## Intent stage on the 66-question intent set", ""]
        for col in ["rule-based", "embedding (bge-small, masked)", "hybrid (deployed)"]:
            wrong = p[p[col] != p["true"]]
            out.append(f"**{col}** – {len(wrong)} errors: " + "; ".join(f"\"{q}\" ({t} → {g})" for q, t, g in
                                                                     wrong[["question", "true", col]].head(6).itertuples(index=False)))
            out.append("")
    out += ["## LLM stage (same rows for every model)", ""]
    rows = []
    for v in (1, 2, 3):
        fp = os.path.join(RESULTS, f"llm_answers_v{v}.csv")
        if not os.path.exists(fp):
            continue
        a = pd.read_csv(fp)
        n_quota = int((~a["ok"]).sum())
        a = a[a["ok"]].copy()                     # quota-refused API calls are not model failures
        a["stage"] = ""
        a.loc[~a["faithful"], "stage"] = "hallucination"
        a.loc[a["faithful"] & (a["correctness"] < 1), "stage"] = "misread"
        g = a[a["stage"] != ""].groupby(["style", "model", "stage"]).size().unstack(fill_value=0)
        rows.append((v, a, g))
        out.append(f"### Prompt v{v}: failures per model (out of 36 answers per style" + (f"; {n_quota} calls refused for quota are excluded)" if n_quota else ")"))
        out.append("")
        out.append(g.reset_index().to_markdown(index=False))
        out.append("")
    if rows:
        v, a, _ = rows[0]
        out.append(f"### Examples (prompt v{v})")
        out.append("")
        for stage in ("hallucination", "misread"):
            ex = a[a["stage"] == stage].head(4)
            for r in ex.itertuples():
                bad = json.loads(r.unsupported) if isinstance(r.unsupported, str) else {}
                note = f" – not in context: {bad}" if stage == "hallucination" else f" – correctness {r.correctness:.2f}"
                out.append(f"* **{stage}** · `{r.model}` ({r.style}-shot) · {r.item}: \"{str(r.answer)[:220]}\"{note}")
        out.append("")
    out.append(HISTORY)
    open(os.path.join(RESULTS, "error_analysis.md"), "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
