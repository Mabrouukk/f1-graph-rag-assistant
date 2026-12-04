# PitWall – Graph-RAG Formula 1 Assistant (Milestone 3)

An end-to-end Graph-RAG assistant. The **Neo4j knowledge graph from Milestone 2** grounds every answer.
The **podium model from Milestone 1** predicts whether a driver finishes in the top 3 and a language model
explains that prediction. The graph and the podium model supply the facts; the language model only turns
those facts into sentences.

**Report:** [`report/Milestone3_Report.pdf`](report/Milestone3_Report.pdf) (source: [`report/report.md`](report/report.md))

## Team and task allocation

| Member | ID | Part owned |
|---|---|---|
| Mahmoud Ahmed Mabrouk Ghobashy | 58-2432 | 1 – Intent classification and entity extraction (`f1assist/intents.py`, `f1assist/entities.py`, `f1assist/gazetteer.py`, `eval/intent_testset.csv`, `eval/eval_intents.py`) |
| Marawan Lasheen | 58-6465 | 2 – Graph retrieval (`f1assist/templates.py`), podium prediction and explanation (`f1assist/prediction/`), QA test set and error analysis (`eval/qa_testset.json`, `eval/eval_qa.py`) |
| Zain Abdullah | 58-0726 | 3 – LLM layer: grounded-answer prompt, model comparison, zero- vs few-shot, metrics, before/after improvement (`f1assist/llm.py`, `eval/eval_llm.py`, `eval/eval_explanations.py`, `eval/common.py`, `eval/qualitative_sheet.py`) |
| Omar Salah | 58-6370 | 4 – Session state and integration: entity cache, follow-ups, clarification turns, logging and retrieval trace (`f1assist/pipeline.py`), Streamlit app and manual-input validation (`app/streamlit_app.py`, `f1assist/prediction/features.py`) |

## How a question flows through the system

![architecture](report/figures/architecture.png)

1. **Entity extraction** (`entities.py`). Drivers (full name, surname, nickname, 3-letter code, typo-tolerant), constructors (name or compact alias, e.g. `redbull`, `mercedes amg`), circuits (name or city), races (Grand Prix name + year, or circuit + year), seasons and year ranges (`before 2020`, `2014-2021`, `the 2010s`). Every value comes from a gazetteer loaded from the graph. When a name fits several drivers (e.g. "Schumacher"), the season in the question or the other driver named may narrow it to one; otherwise the assistant **asks** which one.
2. **Intent classification** (`intents.py`). There are 11 labels: 9 graph question types, `podium_prediction` and `out_of_scope`. Two approaches are implemented and compared:
   * a rule-based classifier with keyword and paraphrase patterns plus entity cues;
   * an embedding-similarity classifier (`BAAI/bge-small-en-v1.5`). Entities are masked to `DRIVER`/`TEAM`/`YEAR` first. It has a minimum score and a margin: below either, it asks the user to rephrase. A message is never marked out of scope by similarity alone.

   The deployed **hybrid** uses the embedding decision and falls back to a confident rule match when the embedding abstains (see results).
3. **Session state** (`pipeline.py`). The entity cache stores the last entities. A follow-up keeps the cached intent and replaces only the slot it names ("And in 2020?", "What about Norris?", "How many points did *he* score in 2019?"). An out-of-scope question does not clear the cache. Clarifying questions wait for the user's answer in the same thread.
4. **Graph retrieval** (`templates.py`). 33 deterministic Cypher templates, selected by intent, slots and wording. Entities are passed **only as query parameters**, and every template ends with `LIMIT` or an aggregation. If the result is empty, the reply is "The knowledge graph has no data for that question" and the LLM is not called.
5. **LLM layer** (`llm.py`). The prompt has three parts: persona (PitWall), context (question, intent, entities, template, data scope, rows) and task (use only the rows, quote numbers exactly, say when the context is insufficient, end with a scope sentence). The chat shows two chosen models side by side. If a call fails or no key is set, the UI shows only **"API connection error"** and a direct reading of the retrieved rows. Every number in an answer or explanation is checked against what the model was given (`verify.py`); unsupported numbers are flagged under the answer.
6. **Prediction path** (`prediction/`). The saved Milestone 1 pipeline (median imputer + missing indicators + scaler + logistic regression) is **loaded from file**; no model is fitted in the app. It returns the probability and the class at the Milestone 1 threshold (0.217). Live SHAP (the same permutation explainer and background as M1) and LIME are computed for the row. The explanation prompt gets the strongest local contributions, the M1 global SHAP ranking, and pre-race graph facts (Cypher, races dated strictly before the scored race).

Every turn is logged to `logs/turns.jsonl`: user message, intent, entities, template, Cypher, parameters, results, prompt, answers, model, latency and token counts. [`logs/sample_turns.jsonl`](logs/sample_turns.jsonl) is a recorded demo session.

## Question types (intents)

| Intent | Example | Templates |
|---|---|---|
| driver_performance | How many wins did Hamilton have at Silverstone before 2020? | driver_stats, driver_by_season, driver_leaderboard |
| constructor_performance | How reliable was Williams between 2014 and 2021? | constructor_stats, constructor_leaderboard |
| head_to_head | Who finished ahead more often, Norris or Ricciardo at McLaren? | head_to_head |
| race_facts | Who won the 2019 German Grand Prix? / Who set the fastest lap? | race_results, race_fastest_lap, race_retirements, race_info |
| circuit_facts *(new 10th type)* | Where is Suzuka? / Who has won the most races at Monaco? | circuit_info, circuit_races, circuit_top_winners |
| qualifying_grid | Which driver gained the most places from the grid at Monza in 2021? | driver_qualifying_stats, race_qualifying, grid_gains, poles_leaderboard |
| pit_stops | What was the fastest pit stop at the 2023 Qatar Grand Prix? | race_fastest_stops, race_stops_per_driver, driver_pit_summary, team_pit_leaderboard |
| season_history | Which drivers changed teams between 2020 and 2021? | driver_points_table, constructor_points_table, season_overview, team_changes |
| driver_profile | Which teams has Alonso driven for? | driver_profile |
| podium_prediction | Predict Norris at the 2024 Miami Grand Prix starting from P3 | opens the prediction view (+ 3 pre-race fact templates and `actual_result`) |
| out_of_scope | What tyres did Hamilton use in Abu Dhabi 2021? | refusal, no retrieval |

The full table with entities, hops and template results is in [`eval/results/question_types.md`](eval/results/question_types.md); the template catalogue is in [`eval/results/templates.md`](eval/results/templates.md).

### Which questions are refused

The assistant replies *"I don't have the knowledge to answer that…"* (no retrieval trace, cache kept) to:
* questions outside Formula 1 (weather, football, recipes, general knowledge…);
* Formula 1 questions the graph cannot answer: tyres and strategy compounds, weather, salaries and contracts, sprint races (not in the M2 schema), lap-by-lap data (laps led, overtakes – `lap_times` is not in the graph), penalties, team principals, news and rumours, lap records.

A question the graph covers in principle but has no rows for (e.g. the 2025 Monaco GP, pit stops before 2011, qualifying before 1994) gets "The knowledge graph has no data for that question." The LLM never fills the gap.

## The graph schema is unchanged

`milestone2_kg/Create_kg.py` and `queries.txt` are the Milestone 2 files, copied byte-for-byte. Labels (`Driver, Constructor, Circuit, Season, Race, Result, Qualifying, PitStop, Status`), relationships (`FOR_RACE, BY_DRIVER, FOR_CONSTRUCTOR, HAS_STATUS, AT_CIRCUIT, IN_SEASON`) and their directions are not renamed, removed or extended. `scripts/build_kg.py` only writes the loader's `config.txt` from `.env` and copies the Kaggle CSVs next to it. The M2 CSVs are byte-identical to the Kaggle version 24 files Milestone 1 used.

## How the pre-race features are computed

The model needs 20 features (grid, qualifying, driver form, constructor form, standings, field size). Standings and rolling form are **not** in the M2 schema, so the graph is **not** extended. They are computed from the Milestone 1 CSV tables with the Milestone 1 leakage rules:
* `scripts/export_m1_model.py` executes the original Milestone 1 notebook (`milestone1/f1_podium_prediction.ipynb`) unchanged. It then saves the fitted pipeline, the threshold, the SHAP background rows, the LIME training rows, the global SHAP importance and the leakage-safe feature tables to `models/`. It reproduces the M1 test results exactly: PR-AUC 0.726, ROC-AUC 0.937, F1 0.665, threshold 0.217.
* If the driver started that race, the form features are the real pre-race row of the M1 modeling table (form uses only earlier races via `shift(1)`; standings are taken after the **previous** round).
* Otherwise (or for a future race) form is recomputed from the driver's and team's races dated strictly before the race; standings come from the previous round of that season. Anything unknown gets the training median. Every value the user did not supply is shown in **grey** with a `[data]` or `[default]` tag.
* Grid and qualifying position come from the user's message ("starting from P3", "from pole", "qualified 4th") or from the data. `front_row` and `grid_vs_quali` are derived exactly as in M1.
* Manual input: every feature has a type, unit, help text and a valid range taken from the 1994–2024 data (e.g. grid 1–27, gap to pole 0–46 %, career starts 0–401). There are cross-field checks too (grid ≤ field size, pole ⇒ 0 % gap, round 1 ⇒ no points). Explicit "not applicable" boxes cover debut, team debut and round 1, where M1 deliberately used missing values. A missing or out-of-range value is refused with a message, and no probability is returned.

## Setup and running

Requirements: Python 3.13 (the versions in `requirements.txt` are the ones the app and evaluation were run with), Docker (or any Neo4j 5 instance), and a free [Groq](https://console.groq.com/keys) API key.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # put your GROQ_API_KEY and a Neo4j password in .env (never committed)

# 1) Neo4j 5 (local Docker) – use the same password as in .env
docker run -d --name f1-neo4j -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/<password> neo4j:5.26

# 2) Build the Milestone 2 graph with the unchanged M2 loader (downloads the Kaggle data the first time)
python scripts/build_kg.py
python -m f1assist.gazetteer           # refresh the entity dictionary from the graph (models/gazetteer.json)

# 3) (already done, files are in models/) export the Milestone 1 model from the M1 notebook
python scripts/export_m1_model.py

# 4) Run the app
streamlit run app/streamlit_app.py
```

Without an API key the app still works: both answer columns show "API connection error" and the facts read from the retrieved rows.

### Tests and evaluation

```bash
pytest -q                              # 42 checks on the real graph: entities, intents, routing regressions, follow-ups, clarifications,
                                       # templates, fallback, graph-down message, grounding check, model + validation, prediction view
cd eval
python eval_intents.py                 # Part 1: rule-based vs embedding vs hybrid, accuracy + confusion matrices
python eval_qa.py                      # Part 2: QA test set through the pipeline, stage-level error analysis
python eval_qa.py --testset qa_heldout.json   # held-out set (26 new wordings, written after the fixes)
python eval_llm.py --version 1         # Part 3: 4 models x zero/few-shot, first prompt
python eval_llm.py --version 2         # Part 3: after the improvement
python eval_llm.py --version 3 --styles zero --models allam-2-7b   # deployed prompt v3 for the 7B model
python eval_explanations.py            # explanation fidelity, grounding, directions, causal wording (7 cases x prompts v1-v4)
python qualitative_sheet.py            # prints the 40 items and writes the sheet for two raters
python qualitative_sheet.py --summary  # after the raters filled it in
python make_tables.py                  # question-type table for the report
python error_analysis.py && python plot_results.py
python ../report/build_report.py       # fills report_template.md -> report.md + Milestone3_Report.pdf
                                       # (needs pandoc, or `pip install pypandoc_binary`, and Chrome or Edge)
```

LLM calls are cached in `eval/results/llm_cache.jsonl`, so re-running the scripts gives the same numbers without new API calls (`EVAL_CACHE_ONLY=1` guarantees no call is made).

## Results (details and discussion in the report)

| What | Result |
|---|---|
| Intent classification, 66 labelled questions | rule-based 81.8% · embedding 81.8% (100% when it answers, 18% asks to rephrase) · **hybrid (deployed) 98.5%** (one wrong answer; the gain from 97.0% comes from a rule that also covers one labelled item, see the report) |
| QA pipeline, 46 conversations (follow-ups, 3 ambiguous names, out-of-scope, empty results) | intent + entities + template + rows correct in **100%** |
| Held-out QA set, 26 conversations written after the fixes | **88.5% on the first run** (3 failures, then fixed: 100%) |
| Grounded answers, 36 answerable items × 4 models | gpt-oss-20b, gpt-oss-120b, Qwen 27B: **faithfulness 100%**, correctness 93–99%, say "not in the data" for 4/4 insufficient-context questions; ALLaM-7B is the least faithful (72% with the deployed prompt v3, zero-shot) |
| Zero- vs few-shot | v1 few-shot hurt the gpt-oss models (copied an example on follow-ups); the v2 fixes made few-shot the best setting for them (gpt-oss-20b 98.6%); the 7B model copies example entities, so it is prompted zero-shot |
| Explanations, 7 driver-race cases × 4 models | probability and class always quoted correctly; no causal wording from the three larger models; the plain-language prompts are shorter and more precise but name fewer contributors; v4 (facts as sentences, signed values spelled out, direction rules) is deployed for the three larger models (every number grounded, all directions right), v3 for ALLaM |
| Qualitative sheet, 40 questions, 148 rated answers, 2 raters | mean fluency: Qwen 4.82 · gpt-oss-120b 4.58 · gpt-oss-20b 4.51 · refusals 4.00 · ALLaM-7B 2.04; no causal wording (see the note below on the LLM-suggested scores) |
| Podium model (loaded from file) | identical to Milestone 1: test PR-AUC 0.726, ROC-AUC 0.937, F1 0.665, threshold 0.217 |

Result files: `eval/results/` (`intent_summary.json`, `qa_pipeline_stages.csv`, `qa_pipeline_stages_heldout*.csv`, `llm_summary_v1/v2/v3.csv`, `llm_answers_*.csv`, `explanations*.csv`, `error_analysis.md`, `qualitative_sheet.csv`, `qualitative_summary.csv`).

**Qualitative sheet:** two team members (Mahmoud Ghobashy, Omar Salah) rated all 148 answers in `eval/results/qualitative_sheet.csv` in separate passes. With the instructor's permission, both were shown LLM-suggested scores (`qualitative_sheet_suggestions.csv`) and accepted or changed them, so the agreement figures (kappa 0.994) mostly reflect the shared suggestions, not independent inter-rater reliability. Summary: `eval/results/qualitative_summary.csv`.


## Repository layout

```
app/streamlit_app.py        Streamlit UI (chat view + prediction view)
f1assist/                   the assistant: entities, intents, templates, llm, verify, pipeline, kg, prediction/
milestone1/                 Milestone 1 notebook (unchanged) – source of the saved model
milestone2_kg/              Milestone 2 graph loader + verification queries (unchanged)
models/                     saved M1 model, explainer data, feature tables, gazetteer
eval/                       test sets, evaluation scripts, results/
scripts/                    build_kg, export_m1_model, demo_session, architecture diagram
report/                     report.md, the PDF and figures
tests/                      pytest checks
```

The repository is private; it is made public during the first 5 minutes of the evaluation.
