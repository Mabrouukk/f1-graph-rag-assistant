"""Draws report/figures/architecture.png – the system pipeline (QA path and prediction path share one graph)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = {"pre": "#d6e6fb", "ret": "#d4f1e4", "llm": "#fde3d4", "ui": "#eee8fb", "kg": "#fff1c7", "pred": "#fbd9e6", "edge": "#52514e"}


def box(ax, x, y, w, h, title, lines, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02", fc=color, ec="#52514e", lw=1.1))
    ax.text(x + w / 2, y + h - 0.035, title, ha="center", va="top", fontsize=10.5, fontweight="bold", color="#0b0b0b")
    ax.text(x + w / 2, y + h - 0.085, "\n".join(lines), ha="center", va="top", fontsize=7.6, color="#2b2b2b", linespacing=1.35)


def arrow(ax, a, b, text="", rad=0.0, at=None, ha="center"):
    """at = where the label goes (default: just above the middle of a straight arrow)."""
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color=C["edge"], lw=1.2,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        x, y = at or ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.018)
        ax.text(x, y, text, ha=ha, fontsize=7, color="#52514e", style="italic",
                bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))


def main():
    fig, ax = plt.subplots(figsize=(17.5, 8.6))
    ax.set_xlim(0, 1.75)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.02, 0.97, "PitWall – Graph-RAG Formula 1 assistant (Milestone 3)", fontsize=15, fontweight="bold")
    box(ax, 0.01, 0.55, 0.28, 0.33, "1  Streamlit UI", ["Chat view: history, clarifications,", "2 models side by side,", "retrieval trace + subgraph,",
                                                       "entity cache panel", "", "Prediction view: form with", "validated ranges, SHAP / LIME plot,", "LLM explanation"], C["ui"])
    box(ax, 0.36, 0.55, 0.30, 0.33, "2  Input preprocessing", ["Entity extraction (gazetteer from the KG):", "drivers, teams, circuits, GP + year,",
                                                              "seasons / ranges; ambiguity -> ask", "", "Intent classification (11 labels):",
                                                              "rule-based | embedding similarity", "(bge-small, masked, min score + margin)",
                                                              "deployed: hybrid"], C["pre"])
    box(ax, 0.72, 0.55, 0.28, 0.33, "3  Session state", ["entity cache (last entities)", "cached intent / template", "follow-ups replace only the named slot",
                                                         "pending clarification turns", "out-of-scope keeps the cache", "", "context resolves ambiguous names", "every turn logged (logs/turns.jsonl)"], C["ui"])
    box(ax, 1.06, 0.55, 0.31, 0.33, "4  Graph retrieval layer", ["33 parameterised Cypher templates", "router: intent + slots + wording", "-> template + $parameters",
                                                                 "no user text in Cypher; LIMIT / aggregation", "empty result -> 'no data' (no LLM)",
                                                                 "graph-shaped rows -> subgraph"], C["ret"])
    box(ax, 1.43, 0.55, 0.31, 0.33, "5  LLM layer", ["persona / context / task prompt", "zero-shot | few-shot", "4 models on Groq (gpt-oss 20B/120B,",
                                                    "Qwen 27B, ALLaM 7B)", "answer only from retrieved rows", "API failure -> 'API connection error'",
                                                    "+ direct reading of the rows",
                                                    "grounding check: numbers not in", "the rows are flagged in the UI"], C["llm"])
    box(ax, 0.74, 0.06, 0.58, 0.33, "Neo4j knowledge graph (Milestone 2, unchanged)", ["Driver, Constructor, Circuit, Season, Race,", "Result, Qualifying, PitStop, Status",
                                                                                         "(Result)-[:FOR_RACE]->(Race)-[:IN_SEASON]->(Season)", "(Race)-[:AT_CIRCUIT]->(Circuit) ...",
                                                                                         "built by milestone2_kg/Create_kg.py", "51,113 nodes · 163,510 relationships"], C["kg"])
    box(ax, 0.10, 0.06, 0.55, 0.33, "Prediction path (separate)", ["chat 'Predict X at Y' or manual form -> one pre-race row",
                                                                   "features: grid & qualifying from the user / data; form & standings",
                                                                   "from the M1 CSV tables (only races strictly before the race)",
                                                                   "saved M1 model (joblib: imputer + scaler + logistic regression)",
                                                                   "-> probability, class at the M1 threshold 0.217",
                                                                   "live SHAP (permutation, M1 background) + LIME",
                                                                   "+ pre-race graph facts (Cypher, date < race date)",
                                                                   "-> LLM explanation (no causal language)"], C["pred"])
    arrow(ax, (0.29, 0.585), (0.36, 0.585), "message")
    arrow(ax, (0.66, 0.585), (0.72, 0.585), "intent+entities")
    arrow(ax, (1.00, 0.585), (1.06, 0.585), "slots")
    arrow(ax, (1.37, 0.585), (1.43, 0.585), "rows")
    arrow(ax, (1.58, 0.55), (0.20, 0.55), "two answers + retrieval trace", rad=-0.12, at=(0.89, 0.43))
    arrow(ax, (1.18, 0.55), (1.10, 0.39), "Cypher($params) down,\nrows back up", at=(1.255, 0.44), ha="left")
    arrow(ax, (1.14, 0.39), (1.24, 0.55), "", rad=0.25)
    arrow(ax, (0.50, 0.55), (0.42, 0.39), "podium_prediction\nintent", at=(0.445, 0.455), ha="right")
    arrow(ax, (0.65, 0.22), (0.74, 0.22), "pre-race facts")
    arrow(ax, (0.10, 0.30), (0.06, 0.55), "prob., SHAP/LIME,\nexplanation", rad=-0.25)
    plt.savefig(os.path.join(ROOT, "report", "figures", "architecture.png"), dpi=150, bbox_inches="tight")
    print("saved")


if __name__ == "__main__":
    main()
