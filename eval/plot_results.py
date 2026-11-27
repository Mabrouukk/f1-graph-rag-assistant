"""Figures for the report: LLM comparison (v1 zero / v1 few / v2 few) and explanation fidelity."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import RESULTS, ROOT

FIG = os.path.join(ROOT, "report", "figures")
C = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]
SHORT = {"openai/gpt-oss-20b": "gpt-oss-20b", "openai/gpt-oss-120b": "gpt-oss-120b", "qwen/qwen3.8-27b": "qwen3.8-27b", "allam-2-7b": "allam-2-7b"}


def main():
    v1 = pd.read_csv(os.path.join(RESULTS, "llm_summary_v1.csv"))
    v2 = pd.read_csv(os.path.join(RESULTS, "llm_summary_v2.csv"))
    runs = [("v1 zero-shot", v1[v1["style"] == "zero"]), ("v1 few-shot", v1[v1["style"] == "few"]),
            ("v2 zero-shot", v2[v2["style"] == "zero"]), ("v2 few-shot (deployed)", v2[v2["style"] == "few"])]
    models = list(SHORT)
    metrics = [("correctness", "Answer correctness"), ("faithfulness", "Faithfulness (no unsupported facts)"),
               ("insufficient_context_refusal", "Says 'not in the data' when rows lack the answer")]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), sharey=True)
    x = np.arange(len(models))
    for ax, (col, title) in zip(axes, metrics):
        for i, (name, d) in enumerate(runs):
            vals = [float(d.loc[d["model"] == m, col].iloc[0]) if (d["model"] == m).any() else np.nan for m in models]
            ax.bar(x + (i - 1.5) * 0.2, vals, width=0.19, color=C[i], label=name)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[m] for m in models], fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", color="#e1e0d9")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=8, loc="lower left")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "llm_comparison.png"), dpi=140)
    plt.close()

    ex = pd.read_csv(os.path.join(RESULTS, "explanations_summary.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col, title in [(axes[0], "fidelity_recall", "Explanation fidelity: top local features named"),
                           (axes[1], "causal_language_rate", "Explanations flagged for causal wording")]:
        for i, v in enumerate(sorted(ex["version"].unique())):
            d = ex[ex["version"] == v]
            vals = [float(d.loc[d["model"] == m, col].iloc[0]) if (d["model"] == m).any() else np.nan for m in models]
            n = len(ex["version"].unique())
            ax.bar(x + (i - (n - 1) / 2) * (0.8 / n), vals, width=0.78 / n, color=C[i], label=f"prompt v{v}")
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[m] for m in models], fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", color="#e1e0d9")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "explanation_fidelity.png"), dpi=140)
    print("figures saved")


if __name__ == "__main__":
    main()
