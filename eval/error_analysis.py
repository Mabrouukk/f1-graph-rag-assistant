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
| entity | "What was Ferrari's points haul in 2022?" → classified as driver_performance; "Count Red Bull's victories" → rephrase | the possessive `'s` was kept, so "ferrari's" did not match the team alias | possessives stripped in `norm()`; intent accuracy rose (rules 0.758→0.833, embedding 0.758→0.818, hybrid 0.939→0.985, on the original version of the 66-question set) |
| entity | "Compare Hamilton and Rosberg as teammates" → clarification (Nico or Keke?) | surname shared by two drivers | context narrowing: a namesake must share seasons with the other driver named (Keke never raced with Hamilton) |
| entity | "Who won the race at the Red Bull Ring in 2020?" → team Red Bull | team aliases were matched before circuit names | multi-word circuit names are matched before team aliases |
| entity | "Which driver gained the most places…" → matched the 1950s driver *Paddy Driver* | surnames that are also English words | such surnames only match when capitalised mid-sentence |
| intent | "How many points did **he** score in 2019?" → constructor_performance | the pronoun was invisible to the embedding | pronouns he/his/him are masked as DRIVER |
| entity | "Verstappen vs Perez in 2023" inherited *Silverstone* from an earlier turn | a two-driver comparison looked like a short follow-up | a message naming two drivers is never a follow-up; prompts only list the slots the template uses |
| query | "Who finished last in the 2020 Italian Grand Prix?" → `race_results` with only the podium rows, so the last finisher was not in the context | only "top N", "results" and "finished fourth…sixth" widened the template's `$limit`; every other race question got the podium | "finished last / at the back" now returns the whole classification (`LIMIT 40`); seventh–tenth widen it too; regression test in `tests/` |
| hallucination | follow-up "And in 2020?" answered with "the 2020 French Grand Prix fastest lap" (gpt-oss, few-shot v1) | elliptical question + the last few-shot example was about a fastest lap | prompt v2: standalone rewrite of follow-ups, few-shot order changed (see before/after) |

### Failures found by probing the system with ~120 new questions on the real graph (fixed; regression tests in `tests/`)

| Stage | Example | Cause | Fix |
|---|---|---|---|
| query | "Which driver scored the most points at Monza?" → `circuit_info` | no points-at-a-circuit ranking | `driver_leaderboard` takes the circuit (and the team) as a filter; "most points / podiums at <circuit>" routes there |
| intent | "What was Verstappen's average finishing position in 2023?" → qualifying_grid | "average … position" was closer to the qualifying examples | qualifying_grid and pit_stops now need keyword evidence (qualif…, pole, grid, pit, stop…); without it the rule result is used |
| entity | "When was Fittipaldi born?" → the constructor Fittipaldi | team names were matched before surnames | person context (born, age, nationality, debut…) makes a surname-team a driver, so the assistant asks which Fittipaldi; a name right after "for / with / joined" stays the team ("Who drove for McLaren in 2020?") |
| intent | "Who won the 2021 championship?" → race_facts, asks "which race?" | "who won" + year looked like a race question | championship / title / standings with no Grand Prix named → season_history |
| query | "Ferrari or Mercedes in 2018?", "Who drove for McLaren in 2020?", "Which circuits are in Spain?" | no template compared two teams, listed a team's drivers or a country's circuits | three new templates: `constructor_compare`, `season_drivers`, `country_circuits` (33 in total); a second team and a country are extracted |
| entity | "Who won in Bahrain 2022?", "pole in Singapore 2023" → asked for the race | city / country names of a circuit were not aliases | every city or country with exactly one circuit is a circuit alias (unresolved names went from 39 to 5, the genuinely shared ones) |
| entity | "Compare Schumacher and Verstappen" → "Michael" → asked again; "Predict Schumacher … from P3" → "Michael" lost the P3 | the clarification reply replaced the original extraction | the reply resolves only the ambiguous mention; details in the original (grid, other drivers) are kept; a still-ambiguous second name is asked next |
| session | "How many wins did Hamilton have in 2018?" → "And Verstappen?" asked Max or Jos | ambiguity resolution ignored the cached season | a follow-up without its own season narrows ambiguous names with the cached seasons; "compare him with …" narrows with the cached driver |
| session | "Who finished ahead more often?" → "Hamilton and Rosberg" → asked again | a two-driver reply filled one slot, then the leaderboard rule dropped it | the reply fills both driver slots and counts as named |
| intent | "What engine…", "How tall…", "Who is his brother?", "How many championships…" → answered from unrelated rows | topics outside the graph had no out-of-scope pattern | out-of-scope patterns for engines, height / weight, family, ownership and title counts (titles are not in the graph) |
| session | "Hello", "What can you do?" → refused as out of scope | no small-talk handling | a short help text, no retrieval, cache kept |
| UI | changing the driver in the prediction view kept the old driver's features; switching views erased the form; Neo4j down → traceback | features were loaded once per chat prefill; Streamlit drops widget state of hidden widgets | reload on every driver / race change ("Reset to data" button); form keys re-assigned each run; graph errors become a message |
| LLM | gpt-oss-20b read the team's "cars classified at the finish" count as top-three finishes; ALLaM swapped UP and DOWN contributors | the graph facts were raw JSON | explanation prompt v4: facts as plain sentences, rules on fact meaning and direction; a grounding check marks numbers not in the prompt |

### Held-out QA set (written after the fixes above, run once before any change)

| Stage | Example | Cause | Fix (after the run; the first-run score is the one reported) |
|---|---|---|---|
| intent | "Who qualified fastest for the 2019 Japanese Grand Prix?" → race_facts | "qualified fastest" is not a pole phrase in the examples | a race question that mentions qualifying or pole and no result word is a qualifying question |
| entity | "Who moved to a different team going from 2018 into 2019?" → asked for the second season | "from 2018 into 2019" was not read as a range | "into" joins a year range |
| query | "For which constructor did Michael Schumacher race in 1995?" → career profile | "constructor" did not select the per-season template | "constructor / car" select `driver_by_season` like "team" |

### Remaining failures (not fixed, listed under the limitations)

| Stage | Example | Cause |
|---|---|---|
| entity | "Who won the British GP last year?" → asks which year | relative dates ("last year") are not resolved; the graph ends in 2024 |
| entity | "Compare Schumacher and Verstappen" → Michael → narrows Verstappen to Jos | the namesake rule keeps the driver whose career overlaps the chosen one; Michael and Max never raced together, so the other reading is no data |
| intent | "How many laps is the Monaco Grand Prix?" → asked to rephrase | lap counts are not in the graph schema; the message has F1 words, so it is not refused either |
| intent | "Who is in charge of the Mercedes team right now?" → Mercedes' record | the labelled-set error; "in charge of" was deliberately not added, so the test set is not tuned to |
"""


def main():
    st = pd.read_csv(os.path.join(RESULTS, "qa_pipeline_stages.csv"))
    out = ["# Error analysis", "", "## QA test set: failures by stage (deployed system)", ""]
    out.append(f"{len(st)} conversations; correct up to retrieval: {st['stage_ok'].mean():.1%}.")
    h1 = os.path.join(RESULTS, "qa_pipeline_stages_heldout_run1.csv")
    if os.path.exists(h1):
        h, hn = pd.read_csv(h1), pd.read_csv(os.path.join(RESULTS, "qa_pipeline_stages_heldout.csv"))
        out.append(f"Held-out set ({len(h)} conversations, new wordings, nothing tuned on it before the run): "
                   f"{h['stage_ok'].mean():.1%} on the first run; {hn['stage_ok'].mean():.1%} after the three fixes listed below.")
    bad = st[~st["stage_ok"]]
    if len(bad):
        out.append("")
        out.append(bad[["id", "conversation", "failure_stage"]].to_markdown(index=False))
    else:
        out.append(f"No intent, entity or query failure remains on the {len(st)} conversations (ambiguous names, follow-ups, "
                   "out-of-scope and empty results included).")
    ip = os.path.join(RESULTS, "intent_predictions.csv")
    if os.path.exists(ip):
        p = pd.read_csv(ip)
        out += ["", "## Intent stage on the 66-question intent set", ""]
        for col in ["rule-based", "embedding (bge-small, masked)", "hybrid (deployed)"]:
            wrong = p[p[col] != p["true"]]
            out.append(f"**{col}** – {len(wrong)} error{'' if len(wrong) == 1 else 's'}: " + "; ".join(f"\"{q}\" ({t} → {g})" for q, t, g in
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
    open(os.path.join(RESULTS, "error_analysis.md"), "w", encoding="utf-8").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
