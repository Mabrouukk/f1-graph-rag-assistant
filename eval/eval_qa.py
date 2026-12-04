"""Part 2 evaluation: run every QA test conversation through the deployed pipeline and check each stage
against the gold template (intent -> entities -> template/query -> rows). Saves the retrieved contexts
(eval/results/qa_contexts.json) so that every language model is later compared on the SAME prompts and the
SAME retrieved rows, and writes the stage-level error analysis.
    python eval/eval_qa.py                                   # the main test set
    python eval/eval_qa.py --testset eval/qa_heldout.json    # the held-out set (written after the fixes, never tuned on)
"""
import argparse
import json
import os

import pandas as pd

from common import RESULTS, gold_params, load_testset
from f1assist.kg import get_kg
from f1assist.pipeline import Session, handle
from f1assist.templates import T

ID_KEYS = ["driver_id", "driver2_id", "constructor_id", "constructor2_id", "circuit_id", "country", "race_id", "year_from", "year_to"]


def main(testset=None):
    ts = load_testset(testset)
    tag = "" if not testset else "_" + os.path.splitext(os.path.basename(testset))[0].replace("qa_", "")
    kg = get_kg()
    out, contexts = [], []
    for item in ts["items"]:
        s = Session()
        turns = [handle(m, s, call_llm=False) for m in item["turns"]]
        final = turns[-1]
        tr = final.trace or {}
        rec = {"id": item["id"], "intent": item["intent"], "category": item["category"], "question": item["turns"][-1],
               "conversation": " → ".join(item["turns"]), "expect": item["expect"], "got_kind": final.kind,
               "pred_intent": tr.get("intent") if final.kind != "refusal" else "out_of_scope",
               "pred_template": tr.get("template"), "entities": tr.get("slots"), "stage_ok": True, "failure_stage": ""}
        if item.get("category") == "ambiguous":
            rec["clarified_first"] = turns[0].kind == "clarify"
        if item.get("check_cache_kept"):
            rec["cache_kept_after_oos"] = bool(s.cache.get("driver_id"))
        gold_rows = None
        if "gold" in item:
            gp = gold_params(item["gold"]["params"])
            gold_rows = kg.run(T[item["gold"]["template"]].cypher, gp)
            rec["gold_template"] = item["gold"]["template"]
            rec["gold_rows_n"] = len(gold_rows)
        # ---- stage checks (first failing stage wins)
        if item["expect"] == "refusal":
            ok = final.kind == "refusal" and (not item.get("check_cache_kept") or rec["cache_kept_after_oos"])
            rec.update(stage_ok=ok, failure_stage="" if ok else "intent")
        elif item["expect"] == "clarify":                # ambiguous name: the assistant must ask, listing every namesake
            want = {gold_params({"driver": n})["driver_id"] for n in item["clarify_candidates"]}
            ok = final.kind == "clarify" and bool(s.pending) and want <= set(s.pending.get("candidates", []))
            rec.update(stage_ok=ok, failure_stage="" if ok else "entity")
        elif item["expect"] == "no_data":
            ok = final.kind == "no_data"
            rec.update(stage_ok=ok, failure_stage="" if ok else ("intent" if final.kind in ("refusal", "rephrase") else "query"))
        else:
            if final.kind != "answer":
                rec.update(stage_ok=False, failure_stage="intent" if final.kind in ("refusal", "rephrase") or tr.get("intent") != item["intent"] else "entity")
            elif tr.get("intent") != item["intent"]:
                rec.update(stage_ok=False, failure_stage="intent")
            else:
                params = tr.get("params", {})
                gp = gold_params(item["gold"]["params"])
                ent_bad = [k for k in ID_KEYS if gp.get(k) is not None and params.get(k) != gp.get(k)]
                if ent_bad:
                    rec.update(stage_ok=False, failure_stage="entity", detail=f"slots differ: {ent_bad}")
                elif tr.get("template") != item["gold"]["template"]:
                    rec.update(stage_ok=False, failure_stage="query", detail=f"template {tr.get('template')} instead of {item['gold']['template']}")
                elif tr.get("rows") != gold_rows[: len(tr.get("rows"))] and tr.get("rows")[:1] != gold_rows[:1]:
                    rec.update(stage_ok=False, failure_stage="query", detail="rows differ from the gold template's rows")
            if final.kind == "answer":
                contexts.append({"id": item["id"], "intent": item["intent"], "category": item["category"], "question": tr.get("answering", final.message),
                                 "conversation": item["turns"], "pipeline_intent": tr["intent"], "template": tr["template"],
                                 "template_description": tr["template_description"], "scope": tr["scope"], "slots": tr["slots"],
                                 "rows": tr["rows"], "gold_rows": gold_rows, "answer_columns": item["answer_columns"], "k": item["k"],
                                 "retrieval_ok": rec["stage_ok"]})
        out.append(rec)
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(RESULTS, f"qa_pipeline_stages{tag}.csv"), index=False)
    json.dump(contexts, open(os.path.join(RESULTS, f"qa_contexts{tag}.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    print(f"{len(df)} test conversations | retrieval stage correct: {df['stage_ok'].mean():.1%}")
    print(df.groupby("category")["stage_ok"].agg(["count", "mean"]).round(3).to_string())
    bad = df[~df["stage_ok"]]
    if len(bad):
        print("\nFailures by stage:\n", bad["failure_stage"].value_counts().to_string())
        print(bad[["id", "conversation", "expect", "got_kind", "pred_intent", "pred_template", "failure_stage"] + (["detail"] if "detail" in bad else [])].to_string(index=False))
    if "clarified_first" in df:
        print("ambiguous names -> clarification asked first:", df["clarified_first"].dropna().tolist())
    if "cache_kept_after_oos" in df:
        print("entity cache kept after an out-of-scope question:", df["cache_kept_after_oos"].dropna().tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", default=None, help="default: eval/qa_testset.json")
    main(ap.parse_args().testset)
