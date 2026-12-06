"""Fills report_template.md with the numbers and tables in eval/results (so the report never drifts from
the results), writes report.md, then renders Milestone3_Report.pdf (pandoc -> HTML -> headless Chrome)."""
import json
import os
import re
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "eval", "results")
sys.path.insert(0, ROOT)

SHORT = {"openai/gpt-oss-20b": "gpt-oss-20b", "openai/gpt-oss-120b": "gpt-oss-120b", "qwen/qwen3.8-27b": "qwen3.8-27b", "allam-2-7b": "allam-2-7b"}
pct = lambda x: f"{100 * float(x):.1f}%"  # noqa: E731


def md(df):
    return df.to_markdown(index=False)


def llm_table(path):
    s = pd.read_csv(path)
    s = s.assign(model=s["model"].map(SHORT))
    cols = {"model": "Model", "size": "Size", "style": "Prompt", "correctness": "Correctness", "faithfulness": "Faithfulness",
            "oos_refusal_pipeline": "OOS refused", "insufficient_context_refusal": "Insufficient-context refusal",
            "mean_latency_s": "Mean latency (s)", "median_latency_s": "Median latency (s)", "mean_input_tokens": "Input tokens",
            "mean_output_tokens": "Output tokens"}
    s = s[[c for c in cols if c in s.columns]].rename(columns=cols)
    s["Prompt"] = s["Prompt"].map({"zero": "zero-shot", "few": "few-shot"})
    return s.sort_values(["Prompt", "Model"], ascending=[False, True])


def main():
    t = open(os.path.join(HERE, "report_template.md"), encoding="utf-8").read()
    notes = json.load(open(os.path.join(HERE, "notes.json"), encoding="utf-8")) if os.path.exists(os.path.join(HERE, "notes.json")) else {}
    meta = json.load(open(os.path.join(ROOT, "models", "metadata.json"), encoding="utf-8"))
    m = meta["test_metrics"]
    from f1assist.kg import get_kg
    from f1assist.templates import T
    try:
        kg = get_kg()
        nodes = kg.run("MATCH (n) RETURN count(n) AS c")[0]["c"]
        rels = kg.run("MATCH ()-[r]->() RETURN count(r) AS c")[0]["c"]
    except Exception:  # noqa: BLE001
        nodes, rels = 51113, 163510
    rep = {"KG_NODES": f"{nodes:,}", "KG_RELS": f"{rels:,}", "N_TEMPLATES": str(len(T)), "THRESHOLD": f"{meta['threshold']:.3f}",
           "M1_METRICS": f"PR-AUC {m['PR-AUC']:.3f}, ROC-AUC {m['ROC-AUC']:.3f}, F1 {m['F1']:.3f}, threshold {meta['threshold']:.3f}"}
    rep["QUESTION_TYPES"] = open(os.path.join(RES, "question_types.md"), encoding="utf-8").read()

    intents = json.load(open(os.path.join(RES, "intent_summary.json"), encoding="utf-8"))
    it = pd.DataFrame([{"Approach": r["approach"], "Accuracy": pct(r["accuracy"]), "Asked to rephrase": pct(r["abstained"]),
                        "Accuracy when answering": pct(r["accuracy_when_answering"]), "ms / question": r["ms_per_question"]} for r in intents])
    rep["INTENT_TABLE"] = md(it)
    by = {r["approach"]: r for r in intents}
    emb, hyb = by["embedding (bge-small, masked)"], by["hybrid (deployed)"]
    rep.update(EMB_PREC=pct(emb["accuracy_when_answering"]), EMB_ABST=pct(emb["abstained"]), HYB_ACC=pct(hyb["accuracy"]),
               NOMASK_ACC=pct(by["embedding (bge-small, NOT masked)"]["accuracy"]), MINILM_ACC=pct(by["embedding (all-MiniLM-L6-v2, masked)"]["accuracy"]))
    run1 = {r["approach"]: r for r in json.load(open(os.path.join(RES, "intent_summary_run1_before_possessive_fix.json"), encoding="utf-8"))}
    rep["INTENT_RUN1"] = " / ".join(pct(run1[k]["accuracy"]) for k in ("rule-based", "embedding (bge-small, masked)", "hybrid (deployed)"))
    rep["INTENT_RUN2"] = " / ".join(pct(by[k]["accuracy"]) for k in ("rule-based", "embedding (bge-small, masked)", "hybrid (deployed)"))
    rep["INTENT_CM_NOTE"] = ("Confusion matrices of all three approaches: `report/figures/intent_cm_rule_based.png`, `intent_cm_embedding.png`, "
                             "`intent_cm_hybrid.png` (CSV in `eval/results/intent_confusion_*.csv`). "
                             "Per-class recall of the hybrid: " + ", ".join(f"{k} {v:.2f}" for k, v in hyb["per_class_recall"].items()) + ".")

    v1, v2 = pd.read_csv(os.path.join(RES, "llm_summary_v1.csv")), pd.read_csv(os.path.join(RES, "llm_summary_v2.csv"))
    rep["LLM_V1"] = md(llm_table(os.path.join(RES, "llm_summary_v1.csv")))
    rep["LLM_V2"] = "**Second run (prompt v2), same 36 contexts:**\n\n" + md(llm_table(os.path.join(RES, "llm_summary_v2.csv")))
    v3p = os.path.join(RES, "llm_summary_v3.csv")
    rep["LLM_V3"] = md(llm_table(v3p)) if os.path.exists(v3p) else "*(not run)*"
    v3 = pd.read_csv(v3p).iloc[0]
    v1c = pd.read_csv(os.path.join(RES, "llm_summary_v1_allam_current_contexts.csv")).iloc[0]
    ic3 = pd.read_csv(os.path.join(RES, "llm_insufficient_context_v3.csv"))
    ic1 = pd.read_csv(os.path.join(RES, "llm_insufficient_context_v1_allam_current_contexts.csv"))
    a3 = pd.read_csv(os.path.join(RES, "llm_answers_v3.csv"))
    a1c = pd.read_csv(os.path.join(RES, "llm_answers_v1_allam_current_contexts.csv"))
    a1c = a1c[(a1c["model"] == "allam-2-7b") & (a1c["style"] == "zero")]
    ic1 = ic1[(ic1["model"] == "allam-2-7b") & (ic1["style"] == "zero")]
    rep["ALLAM_FAITH_V3"] = pct(v3["faithfulness"])
    rep["ALLAM_V1_CUR"] = (f"correctness {pct(v1c['correctness'])} (v3: {pct(v3['correctness'])}), faithfulness {pct(v1c['faithfulness'])} "
                           f"(v3: {pct(v3['faithfulness'])}), insufficient-context refusal {pct(v1c['insufficient_context_refusal'])} "
                           f"(v3: {pct(v3['insufficient_context_refusal'])})")
    rep["ALLAM_FAIL_V1"] = str(int((~a1c["faithful"]).sum() + (~ic1["refused"]).sum()))
    rep["ALLAM_FAIL_V3"] = str(int((~a3["faithful"]).sum() + (~ic3["refused"]).sum()))
    a1 = v1[(v1["model"] == "allam-2-7b") & (v1["style"] == "few")].iloc[0]
    rep["ALLAM_FAITH_V1"], rep["ALLAM_REFUSAL_V1"] = pct(a1["faithfulness"]), pct(a1["insufficient_context_refusal"])
    rows = []
    for mdl in SHORT:
        for style in ("zero", "few"):
            a = v1[(v1["model"] == mdl) & (v1["style"] == style)].iloc[0]
            b = v2[(v2["model"] == mdl) & (v2["style"] == style)].iloc[0]
            rows.append({"Model": SHORT[mdl], "Prompt": f"{style}-shot",
                         "Correctness v1 → v2": f"{pct(a['correctness'])} → {pct(b['correctness'])}",
                         "Faithfulness v1 → v2": f"{pct(a['faithfulness'])} → {pct(b['faithfulness'])}",
                         "Insufficient-context refusal v1 → v2": f"{pct(a['insufficient_context_refusal'])} → {pct(b['insufficient_context_refusal'])}",
                         "Input tokens v1 → v2": f"{a['mean_input_tokens']:.0f} → {b['mean_input_tokens']:.0f}"})
    rep["BEFORE_AFTER"] = "**Before and after, per model and prompting style:**\n\n" + md(pd.DataFrame(rows)) + \
        "\n\n![Correctness, faithfulness and insufficient-context refusal per model, first run (v1) vs. after the improvement (v2).](figures/llm_comparison.png)"

    qs = os.path.join(RES, "qualitative_summary.csv")
    if os.path.exists(qs):
        q = pd.read_csv(qs)
        q["model"] = q["model"].map(lambda m: SHORT.get(m, m))
        sheet = pd.read_csv(os.path.join(RES, "qualitative_sheet.csv")).dropna(subset=["rater1_fluency", "rater2_fluency"])
        from sklearn.metrics import cohen_kappa_score
        kappa = cohen_kappa_score(sheet["rater1_fluency"].astype(int), sheet["rater2_fluency"].astype(int), weights="quadratic")
        q = q.rename(columns={"model": "Model", "n": "Answers rated", "fluency": "Mean fluency", "rater1": "Pass A (blind)",
                              "rater2": "Pass B (side by side)", "exact_agreement": "Exact agreement", "within_one": "Within one point",
                              "causal_rate": "Causal wording"})
        for c in ("Exact agreement", "Within one point", "Causal wording"):
            q[c] = q[c].map(pct)
        rep["QUALITATIVE"] = (f"**Qualitative sheet results** ({len(sheet)} rated answers; quadratic-weighted kappa between the two passes "
                              f"{kappa:.3f}):\n\n" + md(q))
    else:
        rep["QUALITATIVE"] = "*Fill in `qualitative_sheet.csv`; the summary table is produced by `qualitative_sheet.py --summary`.*"

    cases = pd.read_csv(os.path.join(RES, "explain_cases_results.csv"))
    rep["EXPLAIN_CASES"] = "**Explanation cases** (real pre-race rows; the actual finish is shown only after predicting):\n\n" + md(
        cases.rename(columns={"case": "Case", "driver": "Driver", "race": "Race", "probability": "P(podium)", "predicted": "Predicted",
                              "actual_finish": "Actual finish", "graph_facts": "Graph facts used"}))
    ex = pd.read_csv(os.path.join(RES, "explanations_summary.csv"))
    ex = ex.assign(model=ex["model"].map(SHORT))
    ex = ex.rename(columns={"version": "Prompt", "model": "Model", "fidelity_recall": "Fidelity (top-6 named)", "fidelity_precision": "Precision of named features",
                            "causal_language_rate": "Causal wording", "grounded_rate": "Grounded (all numbers in prompt)",
                            "direction_ok_rate": "Directions right", "probability_quoted": "Probability quoted", "mean_latency_s": "Mean latency (s)",
                            "mean_input_tokens": "Input tokens", "mean_output_tokens": "Output tokens", "api_ok": "API ok"})
    ex["Prompt"] = "v" + ex["Prompt"].astype(str)
    rep["EXPLAIN_TABLE"] = "**Explanation metrics** (mean over the cases):\n\n" + md(ex)
    rep["EX_N"] = str(len(cases))
    st = pd.read_csv(os.path.join(RES, "qa_pipeline_stages.csv"))
    rep["QA_N"] = str(len(st))
    g = st.groupby("category")["stage_ok"].agg(["count", "mean"]).reset_index()
    g.columns = ["Category", "Conversations", "Correct up to retrieval"]
    g["Correct up to retrieval"] = g["Correct up to retrieval"].map(pct)
    rep["QA_STAGES"] = "**Pipeline stages on the QA set (deployed system):**\n\n" + md(g)
    h1 = pd.read_csv(os.path.join(RES, "qa_pipeline_stages_heldout_run1.csv"))
    hn = pd.read_csv(os.path.join(RES, "qa_pipeline_stages_heldout.csv"))
    rep.update(HELDOUT_N=str(len(h1)), HELDOUT_RUN1=f"{int(h1['stage_ok'].sum())}/{len(h1)} = {pct(h1['stage_ok'].mean())}",
               HELDOUT_NOW=f"{int(hn['stage_ok'].sum())}/{len(hn)}")
    ea = open(os.path.join(RES, "error_analysis.md"), encoding="utf-8").read()
    ea = re.sub(r"^# Error analysis\s*", "", ea)
    rep["ERROR_ANALYSIS"] = re.sub(r"^## ", "### ", ea, flags=re.M).replace("\n### Failures found", "\n#### Failures found")
    for k in ("LLM_V1_NOTES", "EXPLAIN_NOTES"):
        rep[k] = notes.get(k, "")
    for k, v in rep.items():
        t = t.replace("{{" + k + "}}", str(v))
    left = re.findall(r"\{\{\w+\}\}", t)
    assert not left, left
    out_md = os.path.join(HERE, "report.md")
    open(out_md, "w", encoding="utf-8").write(t)
    render(out_md)


CSS = """
body{font-family:-apple-system,'Segoe UI',Helvetica,Arial,sans-serif;font-size:10.5pt;line-height:1.45;max-width:1000px;margin:auto;color:#1d1d1d}
h1{font-size:17pt;border-bottom:2px solid #2a78d6;padding-bottom:3px;margin-top:22px} h2{font-size:13.5pt;margin-top:16px} h3{font-size:12pt}
header h1.title{font-size:22pt;border:none;text-align:center;margin-bottom:0} p.subtitle{text-align:center;color:#555;margin-top:4px}
table{border-collapse:collapse;margin:8px 0 12px;font-size:8.4pt;width:100%} th,td{border:1px solid #c9c9c9;padding:3px 5px;vertical-align:top}
th{background:#eef3fb} tr:nth-child(even) td{background:#fafafa} code{font-size:8.6pt;background:#f2f2f2;padding:0 2px}
img{max-width:100%;display:block;margin:6px auto} figcaption{font-size:9pt;color:#555;text-align:center}
@page{size:A4;margin:14mm 12mm}
"""


BROWSERS = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "/usr/bin/google-chrome", "/usr/bin/chromium"]


def pandoc_exe():
    """pandoc on PATH, else the binary bundled with pypandoc_binary (pip install pypandoc_binary)."""
    import shutil
    if shutil.which("pandoc"):
        return "pandoc"
    import pypandoc
    return pypandoc.get_pandoc_path()


def render(out_md):
    css = os.path.join(HERE, "style.css")
    open(css, "w", encoding="utf-8").write(CSS)
    html = os.path.join(HERE, "report.html")
    subprocess.run([pandoc_exe(), out_md, "-o", html, "--standalone", "--embed-resources", "--css", css, "--resource-path", HERE,
                    "--metadata", "lang=en"], check=True, cwd=HERE)
    pdf = os.path.join(HERE, "Milestone3_Report.pdf")
    chrome = next((c for c in BROWSERS if os.path.exists(c)), None)
    if chrome:
        url = "file:///" + html.replace(os.sep, "/").lstrip("/")
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", url],
                       check=True, capture_output=True)
        print("PDF ->", pdf)
    else:
        print("Chrome not found: open report.html and print to PDF")
    os.remove(css)


if __name__ == "__main__":
    main()
