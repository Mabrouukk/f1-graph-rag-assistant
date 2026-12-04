"""Part 1 evaluation: rule-based vs embedding-similarity (vs the deployed hybrid) intent classification.

Prints and saves accuracy, abstention ("please rephrase") rate, per-class recall and a confusion matrix
for each approach on eval/intent_testset.csv (66 questions, 6 per intent, phrased differently from the
examples in f1assist/intents.py). Also compares embedding models and the entity-masking choice.
    python eval/eval_intents.py
"""
import json
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from f1assist.entities import extract  # noqa: E402
from f1assist.intents import INTENTS, classify_embedding, classify_hybrid, classify_rules  # noqa: E402

OUT = os.path.join(ROOT, "eval", "results")
FIG = os.path.join(ROOT, "report", "figures")
LABELS = list(INTENTS) + ["rephrase"]


def run(df, fn):
    preds, t0 = [], time.time()
    for q in df["question"]:
        r = fn(q, extract(q))
        preds.append(r.intent or "rephrase")
    return preds, (time.time() - t0) / len(df)


def summarise(name, df, preds, latency):
    y = df["intent"].tolist()
    acc = float(np.mean([a == b for a, b in zip(y, preds)]))
    abst = float(np.mean([p == "rephrase" for p in preds]))
    answered = [(a, b) for a, b in zip(y, preds) if b != "rephrase"]
    sel_acc = float(np.mean([a == b for a, b in answered])) if answered else 0.0
    cm = pd.crosstab(pd.Series(y, name="true"), pd.Series(preds, name="predicted")).reindex(index=list(INTENTS), columns=LABELS, fill_value=0)
    recall = {k: float(cm.loc[k, k] / cm.loc[k].sum()) for k in INTENTS}
    return {"approach": name, "accuracy": round(acc, 4), "abstained": round(abst, 4), "accuracy_when_answering": round(sel_acc, 4),
            "ms_per_question": round(latency * 1000, 1), "per_class_recall": recall}, cm


def plot_cm(cm, title, path):
    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks(range(cm.shape[1]))
    ax.set_xticklabels(cm.columns, rotation=50, ha="right", fontsize=8)
    ax.set_yticks(range(cm.shape[0]))
    ax.set_yticklabels(cm.index, fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm.values[i, j]
            if v:
                ax.text(j, i, v, ha="center", va="center", fontsize=8, color="white" if v > 3 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    df = pd.read_csv(os.path.join(ROOT, "eval", "intent_testset.csv"))
    print(f"{len(df)} labelled questions, {df['intent'].nunique()} intents, min per intent {df['intent'].value_counts().min()}")
    approaches = {
        "rule-based": lambda q, ex: classify_rules(q, ex),
        "embedding (bge-small, masked)": lambda q, ex: classify_embedding(q, ex),
        "hybrid (deployed)": lambda q, ex: classify_hybrid(q, ex),
    }
    ablations = {
        "embedding (bge-small, NOT masked)": lambda q, ex: classify_embedding(q, ex, mask=False),
        "embedding (all-MiniLM-L6-v2, masked)": lambda q, ex: classify_embedding(q, ex, model="sentence-transformers/all-MiniLM-L6-v2"),
        "embedding (bge-small, masked, no margin)": lambda q, ex: classify_embedding(q, ex, margin=0.0),
    }
    rows, details = [], {"question": df["question"], "true": df["intent"]}
    for name, fn in {**approaches, **ablations}.items():
        preds, lat = run(df, fn)
        s, cm = summarise(name, df, preds, lat)
        rows.append(s)
        details[name] = preds
        if name in approaches:
            slug = name.split(" ")[0].replace("-", "_")
            cm.to_csv(os.path.join(OUT, f"intent_confusion_{slug}.csv"))
            plot_cm(cm, f"Intent confusion matrix – {name} (accuracy {s['accuracy']:.1%})", os.path.join(FIG, f"intent_cm_{slug}.png"))
        print(f"{name:42s} accuracy {s['accuracy']:.3f} | abstained {s['abstained']:.3f} | acc. when answering "
              f"{s['accuracy_when_answering']:.3f} | {s['ms_per_question']} ms/question")
    pd.DataFrame(details).to_csv(os.path.join(OUT, "intent_predictions.csv"), index=False)
    json.dump(rows, open(os.path.join(OUT, "intent_summary.json"), "w", encoding="utf-8"), indent=2)
    errs = pd.DataFrame(details)
    for name in approaches:
        wrong = errs[errs[name] != errs["true"]][["question", "true", name]]
        print(f"\n--- {name}: {len(wrong)} errors")
        print(wrong.to_string(index=False))


if __name__ == "__main__":
    main()
