"""Section 4 / Part 3 evaluation: explanation fidelity of every model on the driver-and-race cases.
Fidelity = do the features named in the explanation match the strongest LOCAL SHAP contributions
(recall of the top-3 up + top-3 down, and precision = named features that are among the 6 largest |SHAP|).
Also flags causal language, and records latency / tokens. Runs prompt v1 and v2 (plain-language).
    python eval/eval_explanations.py
"""
import json
import os

import pandas as pd

from common import RESULTS, ROOT, cached_chat, gold_params
from f1assist import entities as E
from f1assist.config import LLM_MODELS
from f1assist.prediction import model as M
from f1assist.prediction.explain import build_messages, fidelity, graph_facts
from f1assist.prediction.features import prefill


def main(models=None, versions=(1, 2, 3)):
    models = models or list(LLM_MODELS)
    cases = json.load(open(os.path.join(ROOT, "eval", "explain_cases.json")))["cases"]
    out, case_rows = [], []
    for c in cases:
        gp = gold_params({"driver": c["driver"], "race": c["race"]})
        race = E.race_by_id(gp["race_id"])
        values, source, flags, info = prefill(gp["driver_id"], race)
        pred, shap = M.predict(values), M.shap_local(values)
        facts = graph_facts(gp["driver_id"], race, info["constructor_id"])
        case_rows.append({"case": c["id"], "driver": c["driver"], "race": E.race_label(race["id"]),
                          "probability": round(pred["probability"], 4), "predicted": "podium" if pred["podium"] else "no podium",
                          "actual_finish": info["actual"]["finish_position"] if info["actual"] else None,
                          "graph_facts": len(facts)})
        for version in versions:
            msgs = build_messages(c["driver"], E.race_label(race["id"]), values, pred, shap, facts, M.global_importance(), version=version)
            for m in models:
                r = cached_chat(m, msgs, max_tokens=500, tag=f"explain:{c['id']}:v{version}")
                fid = fidelity(r["text"], shap["contributions"]) if r["ok"] else {}
                out.append({"case": c["id"], "model": m, "version": version, "ok": r["ok"], "recall_top": fid.get("recall_top", 0),
                            "precision": fid.get("precision", 0), "causal_flag": fid.get("causal_flag", False),
                            "named": ",".join(fid.get("named", [])), "top_local": ",".join(fid.get("top_local", [])),
                            "prob_quoted": (f"{pred['probability'] * 100:.1f}" in r["text"]) if r["ok"] else False,
                            "latency_s": r["latency_s"], "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"],
                            "explanation": r["text"]})
        print("done", c["id"], flush=True)
    cases_df, df = pd.DataFrame(case_rows), pd.DataFrame(out)
    cases_df.to_csv(os.path.join(RESULTS, "explain_cases_results.csv"), index=False)
    df.to_csv(os.path.join(RESULTS, "explanations.csv"), index=False)
    print(cases_df.to_string(index=False))
    api = df.groupby(["version", "model"])["ok"].mean().rename("api_ok")
    df_ok = df[df["ok"]]                          # quality metrics over successful API calls only
    summ = df_ok.groupby(["version", "model"]).agg(fidelity_recall=("recall_top", "mean"), fidelity_precision=("precision", "mean"),
                                                causal_language_rate=("causal_flag", "mean"), probability_quoted=("prob_quoted", "mean"),
                                                mean_latency_s=("latency_s", "mean"), mean_input_tokens=("input_tokens", "mean"),
                                                mean_output_tokens=("output_tokens", "mean")).round(3)
    summ = summ.join(api).reset_index()
    summ.to_csv(os.path.join(RESULTS, "explanations_summary.csv"), index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(LLM_MODELS))
    ap.add_argument("--versions", default="1,2,3")
    a = ap.parse_args()
    main(a.models.split(","), tuple(int(v) for v in a.versions.split(",")))
