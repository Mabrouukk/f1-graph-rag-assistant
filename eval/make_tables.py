"""Builds the 'question types and examples' table of the report (eval/results/question_types.md) and the
template catalogue (eval/results/templates.md) by running one example per intent through the pipeline."""
import os

from common import RESULTS
from f1assist.pipeline import Session, handle
from f1assist.templates import T, template_table

EXAMPLES = [
    ("driver_performance", "driver (+ season / range / circuit / team optional); none for 'who has the most'", "How many wins did Hamilton have at Silverstone before 2020?"),
    ("constructor_performance", "constructor + season or range; none for 'which team was most ...'", "How reliable was Williams between 2014 and 2021?"),
    ("head_to_head", "two drivers (+ constructor / seasons optional)", "Who finished ahead more often, Norris or Ricciardo at McLaren?"),
    ("race_facts", "race = Grand Prix name (or circuit) + year", "Who won the 2019 German Grand Prix?"),
    ("circuit_facts", "circuit (name or city) (+ seasons optional)", "Who has won the most races at Monaco?"),
    ("qualifying_grid", "driver + season, or race (GP / circuit + year)", "Which driver gained the most places from the grid at Monza in 2021?"),
    ("pit_stops", "race, or driver + season, or season (team ranking)", "What was the fastest pit stop at the 2023 Qatar Grand Prix?"),
    ("season_history", "season, or two seasons for team changes", "Which drivers changed teams between 2020 and 2021?"),
    ("driver_profile", "driver", "Which teams has Alonso driven for?"),
    ("podium_prediction", "driver + race (GP + year); grid / qualifying position optional", "Predict Norris at the 2024 Miami Grand Prix starting from P3"),
    ("out_of_scope", "-", "Which tyres did Hamilton use in the 2021 Abu Dhabi Grand Prix?"),
]
NEW_VS_M2 = {"driver_performance": "extends M2 Q1/Q4", "constructor_performance": "extends M2 Q2", "head_to_head": "extends M2 Q3",
             "season_history": "extends M2 Q5", "race_facts": "new", "circuit_facts": "new", "qualifying_grid": "new", "pit_stops": "new",
             "driver_profile": "new", "podium_prediction": "new", "out_of_scope": "new"}


def short(rows, n=2, width=160):
    out = []
    for r in rows[:n]:
        fields, used = [], 0
        for k, v in r.items():
            if k.endswith("_id") or isinstance(v, list):
                continue
            f = f"{k}={v}"
            if fields and used + len(f) > width:       # cut between whole fields, never inside a value
                fields.append("…")
                break
            fields.append(f)
            used += len(f) + 2
        out.append(", ".join(fields))
    return " | ".join(out) + (f" (+{len(rows) - n} rows)" if len(rows) > n else "")


def main():
    lines = ["| Intent | Entities needed | Templates | Hops (max) | vs. M2 | Example phrasing | Result of the matching template |",
             "|---|---|---|---|---|---|---|"]
    for intent, ents, q in EXAMPLES:
        t = handle(q, Session(), call_llm=False)
        tpls = [x.name for x in T.values() if x.intent == intent]
        hops = max([x.hops for x in T.values() if x.intent == intent] or [0])
        if t.kind == "answer":
            res = f"`{t.trace['template']}` → " + short(t.trace["rows"])
        elif t.kind == "prediction":
            res = "opens the prediction view, pre-filled: " + t.trace.get("slots", "")
        else:
            res = t.text if len(t.text) <= 120 else t.text[:120].rsplit(" ", 1)[0] + " …"
        lines.append(f"| {intent} | {ents} | {', '.join(tpls) or '-'} | {hops or '-'} | {NEW_VS_M2[intent]} | {q} | {res.replace('|', '/')} |")
    md = "\n".join(lines)
    open(os.path.join(RESULTS, "question_types.md"), "w", encoding="utf-8").write(md + "\n")
    cat = ["| Template | Intent | Required parameters | Hops | Subgraph | Description |", "|---|---|---|---|---|---|"]
    for r in template_table():
        cat.append(f"| {r['template']} | {r['intent']} | {r['required']} | {r['hops']} | {'yes' if r['graph'] else 'value'} | {r['description']} |")
    open(os.path.join(RESULTS, "templates.md"), "w", encoding="utf-8").write("\n".join(cat) + "\n")
    print(md)
    multi = [x.name for x in T.values() if x.hops >= 2]
    multi_ent = [x.name for x in T.values() if len(x.required) >= 2]
    print(f"\n{len(T)} templates; {len(multi)} cross >= 2 hops; {len(multi_ent)} require >= 2 entities: {multi_ent}")


if __name__ == "__main__":
    main()
