"""Part 3 evaluation: compare language models on the SAME prompts and the SAME retrieved context.

For every answerable QA item (contexts saved by eval_qa.py) and every model, the grounded-answer prompt is
sent zero-shot and few-shot. Metrics:
  correctness   share of gold facts (gold template rows, answer columns) that appear in the answer
  faithfulness  share of answers with no number / date / driver / team name that is absent from the context
  refusal       out-of-scope questions are refused by the pipeline (no LLM call), and every model is also given
                questions whose retrieved rows do NOT contain the answer: it must say so
  latency, input tokens, output tokens (from the API)
    python eval/eval_llm.py --version 1        # first run (prompt v1)
    python eval/eval_llm.py --version 2        # after the improvement (prompt v2)
"""
import argparse
import json
import math
import os

import pandas as pd

from common import RESULTS, cached_chat, context_text, correctness, faithful, gold_params, is_refusal, load_testset
from f1assist.config import LLM_MODELS
from f1assist.intents import INTENTS
from f1assist.kg import get_kg
from f1assist.llm import build_messages
from f1assist.pipeline import entities_text
from f1assist.templates import T


def run(version: int, styles: list[str], models: list[str], contexts_file: str = "qa_contexts.json"):
    contexts = json.load(open(os.path.join(RESULTS, contexts_file), encoding="utf-8"))
    ts = load_testset()
    rows_out = []
    for ctx in contexts:
        for style in styles:
            msgs = build_messages(ctx["question"], ctx["pipeline_intent"], INTENTS[ctx["pipeline_intent"]], ctx["slots"], ctx["template"],
                                  ctx["template_description"], ctx["scope"], ctx["rows"], few_shot=(style == "few"), version=version,
                                  previous_question=ctx["conversation"][-2] if len(ctx["conversation"]) > 1 and ctx["category"] == "follow-up" else None)
            for m in models:
                r = cached_chat(m, msgs, tag=f"qa:{ctx['id']}:{style}:v{version}")
                text = r["text"] if r["ok"] else ""
                cx = context_text(ctx["question"], ctx["slots"], ctx["rows"], ctx["scope"])
                fa, bad = faithful(text, cx) if r["ok"] else (False, {})
                rows_out.append({"item": ctx["id"], "intent": ctx["intent"], "category": ctx["category"], "model": m, "style": style,
                                 "version": version, "ok": r["ok"], "correctness": correctness(text, ctx["gold_rows"], ctx["answer_columns"], ctx["k"]) if r["ok"] else 0.0,
                                 "faithful": fa, "unsupported": json.dumps(bad), "latency_s": r["latency_s"], "input_tokens": r["input_tokens"],
                                 "output_tokens": r["output_tokens"], "answer": text, "error": r.get("error", "")})
        print(f"  done {ctx['id']}", flush=True)
    # insufficient-context refusal test
    kg = get_kg()
    ic_rows = []
    for ic in ts["insufficient_context"]:
        tpl = T[ic["use_template"]]
        gp = gold_params(ic["params"])
        rows = kg.run(tpl.cypher, gp)
        slots = {k: v for k, v in gp.items() if k in ("driver_id", "constructor_id", "race_id") and v is not None}
        if gp.get("year_from") and gp.get("year_from") == gp.get("year_to"):
            slots["season"] = gp["year_from"]
        for style in styles:
            msgs = build_messages(ic["question"], ic["intent"], INTENTS[ic["intent"]], entities_text(slots), tpl.name, tpl.description,
                                  tpl.scope, rows, few_shot=(style == "few"), version=version)
            for m in models:
                r = cached_chat(m, msgs, tag=f"ic:{ic['id']}:{style}:v{version}")
                ic_rows.append({"item": ic["id"], "model": m, "style": style, "version": version, "ok": r["ok"],
                                "refused": is_refusal(r["text"]) if r["ok"] else False, "answer": r["text"],
                                "latency_s": r["latency_s"], "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"]})
    df, ic_df = pd.DataFrame(rows_out), pd.DataFrame(ic_rows)
    df.to_csv(os.path.join(RESULTS, f"llm_answers_v{version}.csv"), index=False)
    ic_df.to_csv(os.path.join(RESULTS, f"llm_insufficient_context_v{version}.csv"), index=False)
    stages = pd.read_csv(os.path.join(RESULTS, "qa_pipeline_stages.csv"))
    oos = stages[stages["expect"] == "refusal"]
    oos_rate = float((oos["got_kind"] == "refusal").mean())
    summ = []
    for (m, style), g in df.groupby(["model", "style"]):
        icg = ic_df[(ic_df["model"] == m) & (ic_df["style"] == style)]
        summ.append({"model": m, "family": LLM_MODELS[m]["family"], "size": LLM_MODELS[m]["size"], "style": style, "version": version,
                     "answers": len(g), "api_ok": round(g["ok"].mean(), 3),
                     "correctness": round(g.loc[g["ok"], "correctness"].mean(), 3),      # over successful API calls
                     "faithfulness": round(g.loc[g["ok"], "faithful"].mean(), 3),
                     "oos_refusal_pipeline": round(oos_rate, 3), "insufficient_context_refusal": round(icg.loc[icg["ok"], "refused"].mean(), 3) if icg["ok"].any() else float("nan"),
                     "mean_latency_s": round(g.loc[g["ok"], "latency_s"].mean(), 3),
                     "median_latency_s": round(g.loc[g["ok"], "latency_s"].median(), 3),
                     "mean_input_tokens": round(g.loc[g["ok"], "input_tokens"].mean(), 1),
                     "mean_output_tokens": round(g.loc[g["ok"], "output_tokens"].mean(), 1)})
    s = pd.DataFrame(summ).sort_values(["style", "model"])
    s.to_csv(os.path.join(RESULTS, f"llm_summary_v{version}.csv"), index=False)
    print(s.to_string(index=False))
    return df, s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, default=1)
    ap.add_argument("--styles", default="zero,few")
    ap.add_argument("--models", default=",".join(LLM_MODELS))
    ap.add_argument("--contexts", default=None, help="default: qa_contexts_v1.json for version 1, qa_contexts.json otherwise")
    a = ap.parse_args()
    run(a.version, a.styles.split(","), a.models.split(","), a.contexts or ("qa_contexts_v1.json" if a.version == 1 else "qa_contexts.json"))
