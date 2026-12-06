---
title: "PitWall – a Graph-RAG Formula 1 Assistant"
subtitle: "ACL Milestone 3 · German University in Cairo · Dr. Nourhan Ehab"
---

**Team** · Mahmoud Ahmed Mabrouk Ghobashy (58-2432) · Zain Abdullah (58-0726) · Marawan Lasheen (58-6465) · Omar Salah (58-6370)

| Part | Owner |
|---|---|
| 1 – Intent classification and entity extraction | Mahmoud Ahmed Mabrouk Ghobashy (58-2432) |
| 2 – Graph retrieval, podium prediction and explanation, QA test set, error analysis | Zain Abdullah (58-0726) |
| 3 – LLM layer, model comparison, zero/few-shot, metrics, before/after | Marawan Lasheen (58-6465) |
| 4 – Session state, follow-ups, clarification, logging, Streamlit app, input validation | Omar Salah (58-6370) |

# 1. Overview

PitWall answers Formula 1 questions from the **Milestone 2 Neo4j knowledge graph**. It also runs the **Milestone 1 podium model** and explains its predictions. The graph and the model supply every fact. The language model only turns retrieved facts into sentences, and it never writes Cypher. When a question cannot be answered from the graph, the assistant says so: it refuses out-of-scope questions, reports empty results, and asks the user when an entity is missing or ambiguous.

The graph schema is unchanged. The Milestone 2 loader `Create_kg.py` is used byte-for-byte; it has 51,113 nodes and 163,510 relationships. The podium model is **not retrained**. `scripts/export_m1_model.py` executes the original Milestone 1 notebook and saves the fitted pipeline to `models/`. The export reproduces the Milestone 1 test scores exactly (PR-AUC 0.726, ROC-AUC 0.937, F1 0.665, threshold 0.217). The app only loads that file.

# 2. System architecture

![Pipeline: preprocessing → session state → retrieval → language model → interface, plus the separate prediction path; both paths share one knowledge graph.](figures/architecture.png)

1. **Preprocessing.** Entity extraction against a gazetteer loaded from the graph, then intent classification (11 labels).
2. **Session state.** The entity cache, the cached intent, pending clarification turns and the turn log.
3. **Retrieval.** 33 parameterised Cypher templates, chosen by intent, slots and wording. Entities are passed only as `$parameters`, and every template ends with `LIMIT` or an aggregation.
4. **Language model.** A persona / context / task prompt. Two user-selected models answer side by side. If a call fails, the UI shows "API connection error" and a direct reading of the retrieved rows. Every number, date and lap time in an answer is checked against what the model was given (`f1assist/verify.py`, the same code as the faithfulness metric); an unsupported number is flagged under that answer, so a hallucinated figure is visible instead of silently trusted.
5. **Interface.** A Streamlit chat view with a retrieval trace (intent, entities, subgraph drawing, node and edge tables, relationship statements, Cypher, parameters, raw rows) and the entity-cache panel. A prediction view holds the validated feature form, the probability and class, the actual finish, a SHAP/LIME plot and the LLM explanation.
6. **Prediction path.** The `podium_prediction` intent opens the prediction view with the extracted driver, race and grid position pre-filled. Pre-race facts for the explanation are queried from the **same graph** (races dated strictly before the scored race).

Every turn is logged (`logs/turns.jsonl`): user message, intent, entities, template, Cypher, parameters, results, prompt, answers, model, latency and token counts. `logs/sample_turns.jsonl` is a recorded demo.

# 3. Question types and Cypher templates

There are 9 graph question types plus `podium_prediction` and `out_of_scope` (11 intents). Each graph type is a family of questions with several templates. The table was produced by running one example per intent through the system (`eval/make_tables.py`).

| Intent | Entities needed | Templates | Hops (max) | vs. M2 | Example phrasing | Result of the matching template |
|---|---|---|---|---|---|---|
| driver_performance | driver (+ season / range / circuit / team optional); none for 'who has the most' | driver_stats, driver_by_season, driver_leaderboard | 3 | extends M2 Q1/Q4 | How many wins did Hamilton have at Silverstone before 2020? | `driver_stats` → driver=Lewis Hamilton, races=13, wins=6, podiums=9, points=206.0, avg_finish_position=3.46, best_finish=1, dnfs=0, starts_from_pole=6, first_season=2007, … |
| constructor_performance | constructor + season or range; none for 'which team was most ...' | constructor_stats, constructor_leaderboard | 3 | extends M2 Q2 | How reliable was Williams between 2014 and 2021? | `constructor_stats` → constructor=Williams, races=160, car_entries=320, wins=0, podiums=16, points=829.0, classified_finishes=266, dnfs=54, reliability=0.831, first_season=2014, … |
| head_to_head | two drivers (+ constructor / seasons optional) | constructor_compare, head_to_head | 4 | extends M2 Q3 | Who finished ahead more often, Norris or Ricciardo at McLaren? | `head_to_head` → driver_a=Lando Norris, driver_b=Daniel Ricciardo, shared_races=44, driver_a_finished_ahead=32, driver_b_finished_ahead=12, driver_a_points=276.0, … |
| race_facts | race = Grand Prix name (or circuit) + year | race_results, race_fastest_lap, race_retirements, race_info | 2 | new | Who won the 2019 German Grand Prix? | `race_results` → race=2019 German Grand Prix, date=2019-07-28, circuit=Hockenheimring, finish_position=1, driver=Max Verstappen, constructor=Red Bull, grid=2, points=26.0, … / race=2019 German Grand Prix, date=2019-07-28, circuit=Hockenheimring, finish_position=2, driver=Sebastian Vettel, constructor=Ferrari, grid=20, points=18.0, … (+1 rows) |
| circuit_facts | circuit (name or city) (+ seasons optional) | circuit_info, circuit_races, circuit_top_winners, country_circuits | 3 | new | Who has won the most races at Monaco? | `circuit_top_winners` → circuit=Circuit de Monaco, driver=Ayrton Senna, wins=6 / circuit=Circuit de Monaco, driver=Graham Hill, wins=5 (+3 rows) |
| qualifying_grid | driver + season, or race (GP / circuit + year) | driver_qualifying_stats, race_qualifying, grid_gains, poles_leaderboard | 3 | new | Which driver gained the most places from the grid at Monza in 2021? | `grid_gains` → race=2021 Italian Grand Prix, driver=Valtteri Bottas, constructor=Mercedes, grid=19, finish_position=3, places_gained=16 / race=2021 Italian Grand Prix, driver=George Russell, constructor=Williams, grid=14, finish_position=9, places_gained=5 (+3 rows) |
| pit_stops | race, or driver + season, or season (team ranking) | race_fastest_stops, race_stops_per_driver, driver_pit_summary, team_pit_leaderboard | 4 | new | What was the fastest pit stop at the 2023 Qatar Grand Prix? | `race_fastest_stops` → race=2023 Qatar Grand Prix, driver=Oscar Piastri, constructor=McLaren, stop_number=3, lap=43, pit_lane_seconds=27.489 |
| season_history | season, or two seasons for team changes | driver_points_table, constructor_points_table, season_overview, season_drivers, team_changes | 4 | extends M2 Q5 | Which drivers changed teams between 2020 and 2021? | `team_changes` → driver=Carlos Sainz, team_before=McLaren, team_after=Ferrari / driver=Daniel Ricciardo, team_before=Renault, team_after=McLaren (+4 rows) |
| driver_profile | driver | driver_profile | 3 | new | Which teams has Alonso driven for? | `driver_profile` → driver=Fernando Alonso, nationality=Spanish, date_of_birth=1981-07-29, permanent_number=14, code=ALO, races=404, seasons=21, … |
| podium_prediction | driver + race (GP + year); grid / qualifying position optional | pre_driver_circuit_record, pre_constructor_reliability, pre_driver_season_so_far, actual_result | 3 | new | Predict Norris at the 2024 Miami Grand Prix starting from P3 | opens the prediction view, pre-filled: driver = Lando Norris; race = 2024 Miami Grand Prix; season = 2024 |
| out_of_scope | - | - | - | new | Which tyres did Hamilton use in the 2021 Abu Dhabi Grand Prix? | I don't have the knowledge to answer that. I can only answer questions that the Formula 1 knowledge graph (championship … |


Requirements check:

* every row of the brief's table is covered. Race and circuit facts are split into `race_facts` and `circuit_facts`; `driver_profile` is the extra type;
* at least three types cross two or more hops, e.g. `driver_stats` (Driver ← Result → Race → Season, plus Race → Circuit) and `team_pit_leaderboard` (PitStop → Driver ← Result → Constructor, and Race → Season);
* at least two take more than one entity: `head_to_head` (2 drivers + optional team and seasons), `constructor_compare` (2 teams + seasons), `driver_stats` (driver + circuit / team / seasons), `driver_leaderboard` (seasons + circuit or team), `team_changes` (2 seasons) and `grid_gains` (circuit or GP + year);
* 7 of the 11 intents are new relative to the five Milestone 2 queries;
* an empty result gives "The knowledge graph has no data for that question" without calling the LLM.

# 4. Input preprocessing

**Entities.** The extractor recognises:

* drivers: full name, surname, nickname, 3-letter code, and spelling variants (difflib, cutoff 0.86);
* constructors: name or compact alias (`redbull`, `mercedes amg`, `merc`), up to two teams ("Ferrari or Mercedes");
* circuits: name, or a city or country that has exactly one circuit ("in Bahrain", "Suzuka");
* countries, with common synonyms ("USA", "Britain", "Holland"), for "which circuits are in Spain?";
* races: Grand Prix name or country/adjective + year, or circuit + year;
* time: seasons and ranges (`before 2020`, `2014-2021`, `the 2010s`, `since 2015`, `from 2018 into 2019`).

A name that is both a team and a surname is the team, unless the question is about a person ("When was Fittipaldi born?" asks which Fittipaldi; "Who drove for McLaren?" keeps the team). A surname shared by several drivers is resolved only by evidence. Either the question's seasons narrow it to one driver, or the other driver named in a comparison does, or the namesake has negligible entries (Duncan Hamilton, 5 entries vs. Lewis's 356). A follow-up without its own season uses the cached one ("How many wins did Hamilton have in 2018?" → "And Verstappen?" is Max). Otherwise the assistant asks. For example, "Schumacher" with no season → *Mick (2021–2022), Michael (1991–2012) or Ralf (1997–2007)?* The reply resolves only that name: everything else in the original question is kept ("Predict Schumacher at Monaco from P3" → "Michael" keeps P3), and the chat shows the reply with the question it answers.

**Session cache.** A follow-up keeps the cached intent and replaces only the slot it names:

* "And in 2020?" replaces the season;
* "What about Norris?" replaces the driver;
* "How many points did *he* score in 2019?" reuses the cached driver;
* an out-of-scope question leaves the cache untouched.

The sidebar shows the cache, and every answer shows the entities it used.

**Intent classification.** Two classifiers share one label set:

* **Rule-based.** Weighted regular-expression patterns per intent, including paraphrases ("how dependable", "climbed the most places", "upper hand"), plus entity cues: two drivers → head-to-head, a race → race facts, a team alone → constructor performance.
* **Embedding similarity.** `BAAI/bge-small-en-v1.5` embeds the example phrasings once (105 examples). The message is masked first ("how many wins did DRIVER have at CIRCUIT before YEAR"). The intent score is the mean of its two closest examples. It requires a minimum score of 0.62 and a margin of 0.02 over the second intent; otherwise it asks the user to rephrase. *Out of scope is never chosen by similarity alone:* it needs evidence such as a topic outside the graph (tyres, weather, sprint, engines, family…) or no F1 content at all.
* **Deterministic checks on top (hybrid).** Some entity structures fix the intent whatever the wording is closest to: two teams → head-to-head; a team + "drove for" / "line-up" → season history; a country + "circuits" → circuit facts; "which team did <driver> drive for" → driver profile. Two intents need keyword evidence: an embedding guess of `qualifying_grid` or `pit_stops` without a qualifying / pit word is replaced by the rule result. A "championship / title / standings" question with no Grand Prix is a season question, and a race question about qualifying or pole with no result word is a qualifying question.

**Labelled set.** 66 questions (6 per intent, including out of scope), phrased differently from the examples. A late check compared every question with the examples *after* entity masking and found five near-copies (e.g. "Could Perez finish top three at the 2023 Azerbaijan GP?" vs. the example "Could Piastri finish in the top three at the 2024 Italian GP?"). They were rephrased ("How likely is a top-3 result for Perez…"), and the classifiers were **not** changed for them, so the figures dropped at that point (rules 83.3% → 80.3%, hybrid 98.5% → 97.0%). A sixth ("What are Leclerc's podium chances at the 2023 Monaco Grand Prix?", one word from an example) was rephrased in the last round; no result changed. The later round of fixes (Section 8) was driven by probing questions, not by this set, but one of its new rules ("<driver> … race for" → driver profile) also covers one labelled item ("Which constructors did Sergio Perez race for?"), which moved the hybrid from 97.0% to 98.5%. That gain is therefore **not** independent evidence; the held-out set in Section 7 is.

| Approach                                 | Accuracy   | Asked to rephrase   | Accuracy when answering   |   ms / question |
|:-----------------------------------------|:-----------|:--------------------|:--------------------------|----------------:|
| rule-based                               | 81.8%      | 3.0%                | 84.4%                     |             2.8 |
| embedding (bge-small, masked)            | 81.8%      | 18.2%               | 100.0%                    |           390   |
| hybrid (deployed)                        | 98.5%      | 0.0%                | 98.5%                     |            42.8 |
| embedding (bge-small, NOT masked)        | 50.0%      | 33.3%               | 75.0%                     |            60.8 |
| embedding (all-MiniLM-L6-v2, masked)     | 78.8%      | 15.2%               | 92.9%                     |            54.8 |
| embedding (bge-small, masked, no margin) | 90.9%      | 1.5%                | 92.3%                     |            44.8 |

![Confusion matrix – rule-based classifier (rows = true intent; last column "rephrase" = asked the user to rephrase).](figures/intent_cm_rule_based.png)

![Confusion matrix – embedding-similarity classifier (bge-small, masked).](figures/intent_cm_embedding.png)

![Confusion matrix – deployed hybrid.](figures/intent_cm_hybrid.png)

Confusion matrices of all three approaches: `report/figures/intent_cm_rule_based.png`, `intent_cm_embedding.png`, `intent_cm_hybrid.png` (CSV in `eval/results/intent_confusion_*.csv`). Per-class recall of the hybrid: driver_performance 1.00, constructor_performance 1.00, head_to_head 1.00, race_facts 1.00, circuit_facts 1.00, qualifying_grid 1.00, pit_stops 1.00, season_history 1.00, driver_profile 1.00, podium_prediction 1.00, out_of_scope 0.83.

**Which one is deployed and why.** The rule-based classifier almost always answers, but it is wrong about one time in six. The embedding classifier is never wrong when it answers (100.0%), but it abstains on 18.2% of the questions. The two fail on *different* questions. We therefore deploy the **hybrid**: the embedding decision, plus the rule result *only when the embedding abstains and the rules match with confidence (score ≥ 2)*. It reaches 98.5% accuracy. Its one wrong answer ("Who is in charge of the Mercedes team right now?" → constructor_performance instead of out of scope) is a real miss: the phrase "in charge of" is not among the out-of-scope patterns, so the assistant returns Mercedes' record from the graph instead of refusing. The answer is still grounded in retrieved rows, but it does not answer the question. The ablation rows justify two design choices: masking the entities (without it the embedding drops to 50.0%) and the choice of model (MiniLM-L6 scores 78.8%).

# 5. LLM layer

**Prompt.**

* *Persona:* "PitWall, the data engineer on a Formula 1 team's strategy desk… known for never stating a number or a name that the data does not show".
* *Context:* the question, intent (with description), extracted entities, template (with description), the template's **data scope** and the retrieved rows as JSON lines.
* *Task:* answer only from the rows; quote numbers exactly; no new counts or names; say when the context is insufficient; finish with a "Scope:" sentence.

The few-shot variant adds three worked examples (a statistic, a head-to-head, and a question the rows cannot answer). The Groq key is read from `.env` or the environment and is never committed.

**Models compared.** Four models from three families and three sizes, all on Groq's free tier: `openai/gpt-oss-20b` and `openai/gpt-oss-120b` (OpenAI, mixture-of-experts), `qwen/qwen3.8-27b` (Alibaba Qwen) and `allam-2-7b` (SDAIA ALLaM, 7B). Every model receives the **same prompts and the same retrieved rows**: the contexts are produced once by the pipeline (`eval_qa.py`) and replayed to every model.

**Metrics.**

* *Correctness:* share of the gold facts (values of the answer columns in the gold template's rows, computed at evaluation time) found in the answer.
* *Faithfulness:* share of answers with no number, date, lap time, driver or team name absent from the context (team names only when written as a proper noun, so "personal life" is not the 1990 team Life).
* *Out-of-scope refusal:* the pipeline refuses the out-of-scope test questions before any LLM call.
* *Insufficient-context refusal:* four questions are sent with rows that do not contain the answer; the model must say so.
* *Explanation fidelity* (Section 6), mean latency and mean input/output tokens.

## 5.1 First run (prompt v1): zero-shot vs. few-shot

| Model        | Size                    | Prompt    |   Correctness |   Faithfulness |   OOS refused |   Insufficient-context refusal |   Mean latency (s) |   Median latency (s) |   Input tokens |   Output tokens |
|:-------------|:------------------------|:----------|--------------:|---------------:|--------------:|-------------------------------:|-------------------:|---------------------:|---------------:|----------------:|
| allam-2-7b   | 7B                      | zero-shot |         0.926 |          0.944 |             1 |                            0.5 |              3.051 |                0.396 |          614.4 |           114.3 |
| gpt-oss-120b | 120B (MoE, 5.1B active) | zero-shot |         0.986 |          1     |             1 |                            1   |              0.628 |                0.617 |          569.8 |            96.7 |
| gpt-oss-20b  | 20B (MoE, 3.6B active)  | zero-shot |         0.986 |          1     |             1 |                            1   |              0.531 |                0.509 |          569.8 |            89.4 |
| qwen3.8-27b  | 27B                     | zero-shot |         0.972 |          1     |             1 |                            1   |              1.575 |                0.701 |          556   |            73.7 |
| allam-2-7b   | 7B                      | few-shot  |         0.824 |          0.833 |             1 |                            0.5 |             18.226 |               24.974 |         1696.4 |            96.4 |
| gpt-oss-120b | 120B (MoE, 5.1B active) | few-shot  |         0.958 |          1     |             1 |                            1   |              0.571 |                0.578 |         1494.8 |            78.6 |
| gpt-oss-20b  | 20B (MoE, 3.6B active)  | few-shot  |         0.944 |          1     |             1 |                            1   |              0.532 |                0.515 |         1494.8 |            76.7 |
| qwen3.8-27b  | 27B                     | few-shot  |         0.972 |          1     |             1 |                            1   |             10.147 |               13.015 |         1560   |            58.6 |

**Reading the first run.** All three larger models are fully faithful (no number, date or name outside the context) and say "not in the data" for all four insufficient-context questions. The 7B ALLaM model invents facts (e.g. *"In the 2019 season Fernando Alonso achieved the most wins with 11"* for a 2010-2015 question whose rows say Vettel 37; a reliability of *"886%"*; Alonso's first race in *1991*). It also misses half of the insufficient-context refusals. **Zero-shot vs. few-shot:** few-shot adds about 900 input tokens per question. It did **not** help on this run: correctness fell for both gpt-oss models (gpt-oss-20b 98.6% → 94.4%, gpt-oss-120b 98.6% → 95.8%) and for ALLaM (92.6% → 82.4%); Qwen was unchanged (97.2%). Latency is dominated by free-tier rate-limit waits (8,000 tokens per minute per model), so the median is the fairer number: about 0.5-0.7 s for the gpt-oss and Qwen models.

## 5.2 Before and after: the improvement

**Quota note.** Groq's free tier caps each model at 200,000 tokens per day. On the first v2 pass, 12 Qwen and gpt-oss-20b few-shot calls were refused for quota. Every successful call is cached, so a later re-run of `eval_llm.py --version 2` sent only those 12 calls with the same prompts and rows; the v2 table below is complete (API success 100% for every model).

**Weakest metrics on the first run.** *Faithfulness* of the 7B model (83.3% few-shot) and its *insufficient-context refusal* (50.0%). Also, few-shot prompting *lowered* correctness for both gpt-oss models. The trace showed why. On the follow-up "And in 2020?" the larger models copied the last few-shot example ("…the fastest lap of the 2020 French Grand Prix") instead of reading the rows: the question was elliptical, and the last example they saw was a refusal about a fastest lap. A second issue: a two-driver comparison was treated as a follow-up and inherited a cached circuit, which appeared in the prompt.

**Changes (prompt v2):**

1. Follow-ups get a deterministic **standalone rewrite**. The previous question is masked, its time phrase removed and the current entities attached: *"how many wins did DRIVER have at CIRCUIT? (for: driver = Lewis Hamilton; circuit = Silverstone Circuit; season = 2020)"*.
2. The "insufficient context" example moves to the first few-shot position.
3. Three extra task rules: mention only the columns that answer the question, never convert units or percentages, and read short follow-ups through the extracted entities.
4. The prompt lists only the entities the selected template uses, and a message naming two drivers is never a follow-up.

**Second run (prompt v2), same 36 contexts:**

| Model        | Size                    | Prompt    |   Correctness |   Faithfulness |   OOS refused |   Insufficient-context refusal |   Mean latency (s) |   Median latency (s) |   Input tokens |   Output tokens |
|:-------------|:------------------------|:----------|--------------:|---------------:|--------------:|-------------------------------:|-------------------:|---------------------:|---------------:|----------------:|
| allam-2-7b   | 7B                      | zero-shot |         0.889 |          0.556 |             1 |                            1   |              3.41  |                0.614 |          727.7 |           136.4 |
| gpt-oss-120b | 120B (MoE, 5.1B active) | zero-shot |         0.972 |          1     |             1 |                            1   |              1.323 |                0.628 |          671.7 |           107.6 |
| gpt-oss-20b  | 20B (MoE, 3.6B active)  | zero-shot |         0.972 |          1     |             1 |                            1   |              0.551 |                0.516 |          671.7 |            93.9 |
| qwen3.8-27b  | 27B                     | zero-shot |         0.958 |          1     |             1 |                            1   |              5.58  |                0.635 |          664.1 |            62.2 |
| allam-2-7b   | 7B                      | few-shot  |         0.502 |          0.25  |             1 |                            0.5 |             28.313 |               25.513 |         2127.7 |           111.3 |
| gpt-oss-120b | 120B (MoE, 5.1B active) | few-shot  |         0.958 |          1     |             1 |                            1   |             11.241 |                8.981 |         1884.7 |            71.7 |
| gpt-oss-20b  | 20B (MoE, 3.6B active)  | few-shot  |         0.986 |          1     |             1 |                            1   |              0.444 |                0.39  |         1884.7 |            68.5 |
| qwen3.8-27b  | 27B                     | few-shot  |         0.931 |          1     |             1 |                            1   |              2.573 |                0.628 |         1974.1 |            54.9 |

**Before and after, per model and prompting style:**

| Model        | Prompt    | Correctness v1 → v2   | Faithfulness v1 → v2   | Insufficient-context refusal v1 → v2   | Input tokens v1 → v2   |
|:-------------|:----------|:----------------------|:-----------------------|:---------------------------------------|:-----------------------|
| gpt-oss-20b  | zero-shot | 98.6% → 97.2%         | 100.0% → 100.0%        | 100.0% → 100.0%                        | 570 → 672              |
| gpt-oss-20b  | few-shot  | 94.4% → 98.6%         | 100.0% → 100.0%        | 100.0% → 100.0%                        | 1495 → 1885            |
| gpt-oss-120b | zero-shot | 98.6% → 97.2%         | 100.0% → 100.0%        | 100.0% → 100.0%                        | 570 → 672              |
| gpt-oss-120b | few-shot  | 95.8% → 95.8%         | 100.0% → 100.0%        | 100.0% → 100.0%                        | 1495 → 1885            |
| qwen3.8-27b  | zero-shot | 97.2% → 95.8%         | 100.0% → 100.0%        | 100.0% → 100.0%                        | 556 → 664              |
| qwen3.8-27b  | few-shot  | 97.2% → 93.1%         | 100.0% → 100.0%        | 100.0% → 100.0%                        | 1560 → 1974            |
| allam-2-7b   | zero-shot | 92.6% → 88.9%         | 94.4% → 55.6%          | 50.0% → 100.0%                         | 614 → 728              |
| allam-2-7b   | few-shot  | 82.4% → 50.2%         | 83.3% → 25.0%          | 50.0% → 50.0%                          | 1696 → 2128            |

![Correctness, faithfulness and insufficient-context refusal per model, first run (v1) vs. after the improvement (v2).](figures/llm_comparison.png)

**Result of the improvement.** For the three larger models the targeted failure is gone. No follow-up is answered with the few-shot example any more, and few-shot correctness rose for gpt-oss-20b (94.4% → 98.6%) and held for gpt-oss-120b (95.8%), while faithfulness stayed at 100%. For the 7B model the change backfired. In few-shot mode, with the worked examples now placed right before the question, it copied their entities (Leclerc, Norris, Ricciardo) into unrelated answers, and its few-shot faithfulness fell to 25%. Even zero-shot it copied the name in rule 9's example (*"What about Norris?"*), so its zero-shot faithfulness fell from 94.4% to 55.6%.

**Third iteration (prompt v3, deployed for the 7B model).** The concrete examples in the rules were replaced by placeholders (`"What about <driver>?"`), and the 7B model is prompted zero-shot. We re-ran it within the remaining daily quota:

| Model      | Size   | Prompt    |   Correctness |   Faithfulness |   OOS refused |   Insufficient-context refusal |   Mean latency (s) |   Median latency (s) |   Input tokens |   Output tokens |
|:-----------|:-------|:----------|--------------:|---------------:|--------------:|-------------------------------:|-------------------:|---------------------:|---------------:|----------------:|
| allam-2-7b | 7B     | zero-shot |         0.935 |          0.722 |             1 |                              1 |              6.914 |                4.545 |          726.7 |           148.9 |

v3 gives the 7B model its best correctness and full insufficient-context refusal. Its faithfulness (72.2%) is still the lowest of the four models; the remaining failures are genuine invented numbers (e.g. a lap time of 1:24.971, a made-up team move). The v1 run used an older set of retrieved contexts, so we also ran the 7B model with the zero-shot v1 prompt on the **current** contexts: correctness 91.2% (v3: 93.5%), faithfulness 88.9% (v3: 72.2%), insufficient-context refusal 50.0% (v3: 100.0%). v1 is more faithful on answerable questions but refuses only half of the unanswerable ones; counted together, v1 has fewer grounding failures (6 vs. 10 of 40). We keep v3 deployed because it refuses every unanswerable question and the logs were produced with it, and we report the trade-off instead. The app's default models are therefore gpt-oss-20b and Qwen, and the 7B model stays available for comparison. The main lesson of the LLM part: example placement and example *content* matter, most of all for small models, which copy what they see in the prompt.

## 5.3 What the chat compares

The chat view lets the user pick any two of the four models. Both answers appear side by side, each labelled with its model id, for the same question and the same rows. The written evaluation above covers all four. Following the evaluation, the app sends exactly the evaluated prompts: few-shot **v2** to the three larger models and zero-shot **v3** to `allam-2-7b` (`PROMPT_VERSION`, `ZERO_SHOT_MODELS` in `f1assist/config.py`): in few-shot mode the 7B model copies entities from the worked examples ("Red Bull's driver Lando Norris"). The turn log records the exact prompt sent to each model. Without an API key, or when a call fails, both columns say "API connection error" and show the facts read directly from the rows.

## 5.4 Qualitative sheet

`eval/qualitative_sheet.py` prints the 40 items (4 questions × 9 graph intents + 4 out-of-scope questions) with the few-shot prompt-v2 answer of every compared model. That is 148 rows; the 4 out-of-scope items are pipeline refusals with no LLM call. It writes `eval/results/qualitative_sheet.csv` with a 1–5 fluency rubric for two raters (5 = natural and concise … 1 = unusable) and a causal-language flag (Y/N). Seven answers (Qwen on sh3, sh4, pr1–pr4; gpt-oss-20b on pr4) were missing at first because the Groq daily quota refused those calls; they were filled by the later v2 re-run (Section 5.2) and rated in the same way, so all 148 answers are rated.

**How the sheet was filled.** Every answer was rated twice with the same rubric, in two procedures, and each fills one score column:

* **Pass A (`rater1_fluency`), blind and one answer at a time.** All 148 answers were shuffled (fixed seed) and given anonymous IDs. The model name was hidden. Each answer was scored against its question alone.
* **Pass B (`rater2_fluency`), side by side.** The answers to each question were shown together, in a random order of questions, under the labels w/x/y/z. The model names were again hidden. The answers were compared and then each one was scored.

Both passes also set the causal-language flag and wrote a short note for every deduction (the `notes` column, marked A: and B:). The blind files, keys and raw scores are in `eval/results/qualitative_passes/`. The agreement figures below compare the two passes. They show how stable the scores are under the two procedures.

**Qualitative sheet results** (148 rated answers; quadratic-weighted kappa between the two passes 0.946):

| Model                          |   Answers rated |   Mean fluency |   Pass A (blind) |   Pass B (side by side) | Exact agreement   | Within one point   | Causal wording   |
|:-------------------------------|----------------:|---------------:|-----------------:|------------------------:|:------------------|:-------------------|:-----------------|
| allam-2-7b                     |              36 |          1.806 |            1.972 |                   1.639 | 66.7%             | 100.0%             | 0.0%             |
| gpt-oss-120b                   |              36 |          4.653 |            4.667 |                   4.639 | 86.1%             | 100.0%             | 0.0%             |
| gpt-oss-20b                    |              36 |          4.639 |            4.611 |                   4.667 | 88.9%             | 100.0%             | 0.0%             |
| pipeline refusal (no LLM call) |               4 |          4     |            4     |                   4     | 100.0%            | 100.0%             | 0.0%             |
| qwen3.8-27b                    |              36 |          4.75  |            4.806 |                   4.694 | 86.1%             | 97.2%              | 0.0%             |

**Findings.** gpt-oss-20b, gpt-oss-120b and Qwen read naturally (mean fluency 4.6–4.8). Their usual deductions are internal wording in the scope line ("Results table", "Driver node"), number formats (504.0, ISO dates) and `**bold**` markup. The 7B model averages about 1.8. The two passes disagree most on this model: side by side, its wrong answers stood out more next to three correct ones. Its low scores come from answers about the wrong season, driver or team, echoed follow-ups ("And in 2020?"), raw JSON and repeated paragraphs. These rows are the few-shot v2 answers; the app sends the 7B model the zero-shot v3 prompt (Section 5.2). No rated answer used causal language.

# 6. Podium prediction explainer

**Input.**

* *From the chat:* "Predict Norris at the 2024 Miami Grand Prix starting from P3" is routed to `podium_prediction`. The prediction view opens with the driver, race and grid slot filled in.
* *Manually:* the user enters every feature in a designed form.

Pre-filled values have three sources:

* **you** – from the message or edited;
* **data** – the real pre-race row of the Milestone 1 modeling table or, for a pair not in it, form recomputed from races strictly before the race and standings after the previous round;
* **default** – the training median.

Every value the user did not supply (*data* and *default*) is shown in **grey**, with a `[data]` / `[default]` tag, until the user edits it.

Each of the 17 numeric inputs (plus the pit-lane checkbox) has a type, unit, help text and a valid range justified from the 1994–2024 data. Examples: grid 1–27 (26 starters + a pit-lane slot); gap to pole 0–46 % (observed maximum 45.6 %, 99 % below 12.4 %); career starts 0–401 (Alonso's maximum); wins before the race 0–18. Cross-field checks apply: grid ≤ starters, pole ⇒ 0 % gap, 0 starts ⇔ debut, round 1 ⇒ no points. Checkboxes mark the cases where Milestone 1 *deliberately* used missing values (debut, team's first race, round 1). Missing or out-of-range input is refused with a message per field, and no probability is returned. The derived features (`front_row`, `grid_vs_quali`) are computed as in Milestone 1. Standings and rolling form are not in the graph schema, so they come from the Milestone 1 CSV tables with the Milestone 1 leakage rules; the graph is not extended.

**Prediction.** The saved pipeline (median imputer + missing indicators + scaler + logistic regression, C = 1) returns the probability, and the class at the validation-chosen threshold 0.217. The view also shows the actual finish when the race is in the graph. SHAP is computed *live* with the Milestone 1 setup: permutation explainer on the full pipeline, 100 background rows from 2003–2019, seed 42. LIME uses the Milestone 1 settings too: imputed 2003–2019 rows, 5,000 samples, 10 features.

**Explanation.** The prompt receives:

* the feature values;
* the 3 strongest positive and negative local SHAP contributions, in percentage points;
* the Milestone 1 global SHAP ranking;
* three pre-race graph facts from Cypher templates restricted to `r.date < date($before_date)`: the driver's record at the circuit, his results earlier in the season, and the team's recent classified-finish rate.

It must say what pushed the estimate up and down and by roughly how much, stay readable for a fan, never present a contribution as a cause, and invent nothing. The actual result is never given to the explainer. Prompt v4 spells out signed values ("grid minus qualifying = -2 (starts 2 places AHEAD of his qualifying position)") and gives the graph facts as plain sentences ("In McLaren's last 20 car entries before this race, 18 cars were classified at the finish (reached the end of the race in any position) and 4 finished on the podium") instead of JSON, and adds two rules: keep the meaning of each fact (a classified finish is not a podium) and never move a contribution from UP to DOWN.

Two automatic checks are added to fidelity: **grounded** (every number in the explanation appears in its prompt; the app shows the same check) and **direction** (every "x pp" quoted in the text is matched to the feature whose SHAP value it is, and its stated direction, by sign or by the nearest "up" / "down" word, must match the sign). The direction check is only as good as the text is explicit: ALLaM quotes about one "pp" figure per explanation, the larger models five or six.

**Explanation cases** (real pre-race rows; the actual finish is shown only after predicting):

| Case   | Driver          | Race                      |   P(podium) | Predicted   |   Actual finish |   Graph facts used |
|:-------|:----------------|:--------------------------|------------:|:------------|----------------:|-------------------:|
| ex1    | Lando Norris    | 2024 Miami Grand Prix     |      0.271  | podium      |               1 |                  3 |
| ex2    | Max Verstappen  | 2023 Japanese Grand Prix  |      0.8868 | podium      |               1 |                  3 |
| ex3    | Max Verstappen  | 2024 São Paulo Grand Prix |      0.0522 | no podium   |               1 |                  3 |
| ex4    | Lando Norris    | 2024 São Paulo Grand Prix |      0.7829 | podium      |               6 |                  3 |
| ex5    | Alexander Albon | 2023 Canadian Grand Prix  |      0.0138 | no podium   |               7 |                  3 |
| ex6    | Charles Leclerc | 2024 Monaco Grand Prix    |      0.7283 | podium      |               1 |                  3 |
| ex7    | Lewis Hamilton  | 2024 British Grand Prix   |      0.6003 | podium      |               1 |                  3 |

**Explanation metrics** (mean over the cases):

| Prompt   | Model        |   Fidelity (top-6 named) |   Precision of named features |   Causal wording |   Grounded (all numbers in prompt) |   Directions right |   Probability quoted |   Mean latency (s) |   Input tokens |   Output tokens |   API ok |
|:---------|:-------------|-------------------------:|------------------------------:|-----------------:|-----------------------------------:|-------------------:|---------------------:|-------------------:|---------------:|----------------:|---------:|
| v1       | allam-2-7b   |                    0.31  |                         0.75  |            0.714 |                              0.429 |              1     |                0.857 |              8.403 |        1137    |         384.286 |        1 |
| v1       | gpt-oss-120b |                    0.786 |                         0.437 |            0     |                              1     |              1     |                1     |              3.97  |        1049.57 |         305     |        1 |
| v1       | gpt-oss-20b  |                    0.928 |                         0.524 |            0     |                              1     |              1     |                1     |              0.673 |        1049.57 |         301.286 |        1 |
| v1       | qwen3.8-27b  |                    0.714 |                         0.462 |            0     |                              1     |              1     |                1     |              1.138 |        1055.29 |         194.714 |        1 |
| v2       | allam-2-7b   |                    0.31  |                         0.798 |            0.143 |                              0.286 |              0.857 |                0.714 |              7.63  |        1220    |         316     |        1 |
| v2       | gpt-oss-120b |                    0.714 |                         0.5   |            0     |                              0.857 |              1     |                1     |             12.12  |        1125.57 |         258.571 |        1 |
| v2       | gpt-oss-20b  |                    0.667 |                         0.526 |            0     |                              1     |              1     |                1     |              0.594 |        1125.57 |         186.286 |        1 |
| v2       | qwen3.8-27b  |                    0.524 |                         0.571 |            0     |                              0.857 |              1     |                1     |              0.706 |        1134.29 |         154.286 |        1 |
| v3       | allam-2-7b   |                    0.333 |                         0.729 |            0.429 |                              0.857 |              1     |                0.857 |              5.933 |        1236    |         269.429 |        1 |
| v3       | gpt-oss-120b |                    0.714 |                         0.486 |            0     |                              1     |              1     |                1     |              1.008 |        1140.57 |         244.857 |        1 |
| v3       | gpt-oss-20b  |                    0.762 |                         0.41  |            0     |                              1     |              1     |                1     |              1.759 |        1140.57 |         205.286 |        1 |
| v3       | qwen3.8-27b  |                    0.476 |                         0.645 |            0     |                              0.857 |              1     |                1     |              8.414 |        1149.29 |         160.143 |        1 |
| v4       | allam-2-7b   |                    0.31  |                         0.726 |            0.714 |                              0.429 |              1     |                0.857 |              6.448 |        1272.29 |         447.714 |        1 |
| v4       | gpt-oss-120b |                    0.738 |                         0.45  |            0     |                              1     |              1     |                1     |              1.112 |        1192    |         366.571 |        1 |
| v4       | gpt-oss-20b  |                    0.809 |                         0.431 |            0     |                              1     |              1     |                1     |              0.719 |        1192    |         227.143 |        1 |
| v4       | qwen3.8-27b  |                    0.691 |                         0.555 |            0     |                              1     |              1     |                1     |              1.007 |        1209    |         192.714 |        1 |

![Explanation fidelity and causal-language flags per model (v1 = first prompt, v2 = plain language, v3 = placeholders, v4 = facts as sentences + direction rules).](figures/explanation_fidelity.png)

**Reading the explanation results.** Every model quotes the probability and the class, and the three larger models never use causal wording. Prompt v2 asks for plain racing language and a fixed order. It made explanations 30-40% shorter and more precise (a larger share of the named features are among the strongest contributions), and it cut ALLaM's causal wording from 71% to 14%. The price is lower *recall*: shorter texts name fewer of the six strongest contributions (e.g. gpt-oss-20b 0.93 → 0.67). Every explanation still names the dominant feature (the grid slot), and the audience is a non-technical fan, so we keep the plain language. **A problem found by reading the outputs:** with v2, ALLaM copied the example phrase from rule 6 ("starting third on the grid") for Verstappen, who started 17th in São Paulo 2024. Prompt v3 replaces the examples with placeholders (`starting <N>th on the grid`); with v3 the same explanation correctly says "starting position (17th)". v3 was evaluated on all four models. The three larger models still never use causal wording; fidelity moves in both directions (gpt-oss-20b names more of the strongest contributions, recall 0.67 → 0.76, but less precisely, 0.53 → 0.41; Qwen the opposite, recall 0.52 → 0.48 and precision 0.57 → 0.65; gpt-oss-120b is unchanged). ALLaM no longer copies the example phrase, but its causal wording rose to 43%. **Prompt v4.** Probing the app showed misreadings that the metrics above did not catch: gpt-oss-20b read the team's "cars classified at the finish" count as top-three finishes, ALLaM described a contribution that lowered the estimate as one that raised it, and a browser test of the app found gpt-oss-20b writing that Norris "started two places behind his qualifying position" for grid 3 / qualifying 5 (the prompt only said "grid minus qualifying = -2"). v4 writes the graph facts as plain sentences, spells out signed values ("-2 (starts 2 places AHEAD of his qualifying position)") and adds rules on fact meaning and direction. On the seven cases, v4 gives every larger model its best plain-language recall with every number grounded and all directions right: gpt-oss-20b 0.76 → 0.81, gpt-oss-120b 0.71 → 0.74, Qwen 0.48 → 0.69 (grounded 86% → 100%). A scan of all 112 explanations for "ahead of / behind his qualifying position" finds one sign error, in v3 (gpt-oss-20b: "5 grid slots ahead" for a 5-place grid drop) and none in v4. For ALLaM, v4 is worse (causal wording 43% → 71%, grounded 86% → 43%), so the app sends v4 to the three larger models and v3 to ALLaM (`EXPLAIN_PROMPT_VERSION` in `f1assist/config.py`). Seven cases is a small sample, so these differences are indicative, not significant. The grounding check found genuine invented numbers mainly in ALLaM's explanations (e.g. a 91.3% probability for an 88.7% prediction), and the direction check found one real swap (ALLaM v2: "starting 3rd on the grid" for a driver who started 17th, quoted as pushing the estimate up).

# 7. Test sets and error analysis

* **Question answering:** 46 conversations (`eval/qa_testset.json`). They include 4 per graph intent, 7 follow-ups, 3 ambiguous names (two where the assistant must ask and list every namesake, one answered after the user picks), 4 out-of-scope questions (one checks that the cache survives) and 4 empty results (a 2025 race, pit stops before 2011, qualifying before 1994, a driver before his debut). The gold facts are the rows returned by the named gold template at evaluation time. Many QA questions reuse the classifier's example phrasings, so this set tests the whole pipeline (entities, routing, templates, rows); the intent stage is evaluated independently on the 66-question set above.
* **Held-out QA set:** 26 conversations (`eval/qa_heldout.json`) written *after* all the fixes in Section 8, with wordings deliberately unlike the classifier examples and the main set (e.g. "Give me Sebastian Vettel's podium count for 2011", "Red Bull versus Ferrari in 2022: which team scored more?", "Who moved to a different team going from 2018 into 2019?"). It was run once before any change: **23/26 = 88.5%** correct up to retrieval. The three failures (Section 7 tables) were then fixed, giving 26/26, but the first-run score is the honest estimate for unseen phrasings (`eval/results/qa_pipeline_stages_heldout_run1.csv`).
* **Explanations:** 7 driver-and-race cases, including predicted podiums and predicted non-podiums (`eval/explain_cases.json`).
* **Regression tests:** `pytest` (`tests/test_pipeline.py`, 42 tests on the real graph, no LLM calls) covers every bug fixed in Section 8, the Streamlit prediction view and the "graph down" message.

**Pipeline stages on the QA set (deployed system):**

| Category     |   Conversations | Correct up to retrieval   |
|:-------------|----------------:|:--------------------------|
| ambiguous    |               3 | 100.0%                    |
| empty        |               4 | 100.0%                    |
| follow-up    |               7 | 100.0%                    |
| out-of-scope |               4 | 100.0%                    |
| standard     |              28 | 100.0%                    |

### QA test set: failures by stage (deployed system)

46 conversations; correct up to retrieval: 100.0%.
Held-out set (26 conversations, new wordings, nothing tuned on it before the run): 88.5% on the first run; 100.0% after the three fixes listed below.
No intent, entity or query failure remains on the 46 conversations (ambiguous names, follow-ups, out-of-scope and empty results included).

### Intent stage on the 66-question intent set

**rule-based** – 12 errors: "On average where did Jenson Button finish at Interlagos?" (driver_performance → circuit_facts); "How many championship races has Spa-Francorchamps staged?" (circuit_facts → season_history); "In what year did Baku first appear on the calendar?" (circuit_facts → season_history); "Who climbed the most places during the 2023 Miami Grand Prix?" (qualifying_grid → race_facts); "How many different drivers took part in the 2017 season?" (season_history → rephrase); "Who moved to a new team between 2022 and 2023?" (season_history → rephrase)

**embedding (bge-small, masked)** – 12 errors: "Tell me how many races Fernando Alonso won in 2006" (driver_performance → rephrase); "What's Max Verstappen's points tally for the 2021 season?" (driver_performance → rephrase); "Give me Daniel Ricciardo's career podium count" (driver_performance → rephrase); "Pit Alonso against Raikkonen in their Ferrari years" (head_to_head → rephrase); "Rosberg or Hamilton - who had the upper hand in 2016?" (head_to_head → rephrase); "How many times did Leclerc qualify first in 2019?" (qualifying_grid → rephrase)

**hybrid (deployed)** – 1 error: "Who is in charge of the Mercedes team right now?" (out_of_scope → constructor_performance)

### LLM stage (same rows for every model)

### Prompt v1: failures per model (out of 36 answers per style)

| style   | model               |   hallucination |   misread |
|:--------|:--------------------|----------------:|----------:|
| few     | allam-2-7b          |               6 |         6 |
| few     | openai/gpt-oss-120b |               0 |         2 |
| few     | openai/gpt-oss-20b  |               0 |         2 |
| few     | qwen/qwen3.8-27b    |               0 |         2 |
| zero    | allam-2-7b          |               2 |         3 |
| zero    | openai/gpt-oss-120b |               0 |         1 |
| zero    | openai/gpt-oss-20b  |               0 |         1 |
| zero    | qwen/qwen3.8-27b    |               0 |         2 |

### Prompt v2: failures per model (out of 36 answers per style)

| style   | model               |   hallucination |   misread |
|:--------|:--------------------|----------------:|----------:|
| few     | allam-2-7b          |              27 |         4 |
| few     | openai/gpt-oss-120b |               0 |         3 |
| few     | openai/gpt-oss-20b  |               0 |         1 |
| few     | qwen/qwen3.8-27b    |               0 |         5 |
| zero    | allam-2-7b          |              16 |         2 |
| zero    | openai/gpt-oss-120b |               0 |         2 |
| zero    | openai/gpt-oss-20b  |               0 |         2 |
| zero    | qwen/qwen3.8-27b    |               0 |         3 |

### Prompt v3: failures per model (out of 36 answers per style)

| style   | model      |   hallucination |
|:--------|:-----------|----------------:|
| zero    | allam-2-7b |              10 |

### Examples (prompt v1)

* **hallucination** · `allam-2-7b` (few-shot) · dp4: "In the 2019 Formula 1 season, Fernando Alonso achieved the most wins with 11, followed by Lewis Hamilton with 10 wins. Scope: Driver performance in the 2019 season; ties are kept in the order of the wins column." – not in context: {'numbers': [2019.0, 10.0, 2019.0], 'strings': [], 'names': []}
* **hallucination** · `allam-2-7b` (few-shot) · cp3: "In the 2022 season, Red Bull's team achieved a total of 17 wins, 28 podiums, and 724 points. Their reliability was 886%, with 39 classified finishes, 5 DNFs, and 2022 as the first season. Scope: The data covers the 2022 " – not in context: {'numbers': [886.0], 'strings': [], 'names': []}
* **hallucination** · `allam-2-7b` (zero-shot) · cp4: "Based on the retrieved results, the most reliable team between 2014 and 2021 is Alfa Romeo. They achieved a reliability rate of 0.846. Scope: The results cover the number of classified finishes, wins, podiums, points, an" – not in context: {'numbers': [30.0], 'strings': [], 'names': []}
* **hallucination** · `allam-2-7b` (few-shot) · rf2: "In the 2021 Abu Dhabi Grand Prix, Carlos Sainz secured the 3rd position for Ferrari, finishing behind Max Verstappen (1st) and Charles Leclerc (2nd). The knowledge graph does not contain information about the podium posi" – not in context: {'numbers': [], 'strings': [], 'names': ['charles leclerc']}
* **misread** · `openai/gpt-oss-20b` (few-shot) · dp2: "I don’t have the fastest‑lap information for the 2020 French Grand Prix in the data I retrieved. Scope: race classification of the 2020 French Grand Prix only." – correctness 0.00
* **misread** · `allam-2-7b` (few-shot) · cp4: "In the 2014-2021 seasons, Ferrari had the best reliability with 0.866, followed by Force India with 0.845. Scope: Reliability is based on classified finishes, wins, podiums, points, and reliability." – correctness 0.00
* **misread** · `openai/gpt-oss-20b` (zero-shot) · hh1: "Norris finished ahead more often. He was ahead in 32 races while Ricciardo was ahead in 12.  

Scope: races where both drivers had a result, comparing finishing order, only as teammates at McLaren." – correctness 0.50
* **misread** · `openai/gpt-oss-120b` (zero-shot) · hh1: "Lando Norris finished ahead of Daniel Ricciardo more often, doing so in **32** of their shared races compared with Ricciardo’s **12**.  

Scope: the figures cover the 44 races where both drivers competed for McLaren betw" – correctness 0.50

#### Failures found during development and fixed (with the fix)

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

#### Failures found by probing the system with ~120 new questions on the real graph (fixed; regression tests in `tests/`)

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
| LLM | gpt-oss-20b called "18 of 20 cars classified" a top-three record; ALLaM swapped UP and DOWN contributors | the graph facts were raw JSON | explanation prompt v4: facts as plain sentences, rules on fact meaning and direction; a grounding check marks numbers not in the prompt |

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


# 8. Improvements made

* **Possessives broke entity matching** ("Ferrari's", "Verstappen's"). Fixed in `norm()`; intent accuracy rose from 75.8% / 75.8% / 93.9% to 83.3% / 81.8% / 98.5% (rules / embedding / hybrid, on the original version of the labelled set).
* **Last-finisher questions retrieved only the podium** (query stage). "Who finished last in the 2020 Italian Grand Prix?" was routed to `race_results` with `LIMIT 3`, so the answer was not in the rows. Phrases such as "finished last" now return the whole classification; a regression test covers it.
* **Generic "who is …" questions were routed to driver profiles** (intent stage). "Who is the best footballer in the world?" made the embedding abstain; the rules then matched "who is", a driver_profile pattern, and the assistant asked "Which driver do you mean?" instead of refusing. Two changes: the rules return out of scope whenever a message has no Formula 1 entity and no Formula 1 word, and "who is" / "tell me about" count for driver_profile only when a driver is named. Non-F1 "who is" questions are now refused, and "Tell me about Monaco" goes to circuit_facts instead of driver_profile. Accuracy on the labelled set did not change (81.8% / 81.8% / 98.5% rules / embedding / hybrid): the one labelled item affected ("Who is in charge of the Mercedes team?") names a team, so it moved from driver_profile to constructor_performance and is still wrong.
* **Entity masking for the embedding classifier.** Without masking, named entities dominate the similarity and accuracy falls to 50.0%.
* **Hybrid classifier.** Combines the embedding's precision with the coverage of the rules.
* **Context narrowing for ambiguous surnames** ("Hamilton and Rosberg" → Nico), and circuit names matched before team aliases ("Red Bull Ring").
* **Follow-up handling.** A standalone rewrite for the LLM; questions without entities reuse the cache; two-driver comparisons are never follow-ups; prompts list only the slots the template uses (Section 5.2).
* **Explanation prompt v2/v3.** Plain racing language and a fixed order. This reduced causal wording and made the texts shorter and more precise, at the cost of naming fewer contributors. A copied example phrase was then replaced by placeholders (Section 6).
* **Model-specific prompting.** The evaluation showed that few-shot helps the larger models after the v2 fixes but makes the 7B model copy example entities, so the app prompts it zero-shot.
* **Probing round on the real graph.** About 120 new questions and conversations (not from any test set) were run against the full system. The failures found and their fixes are in the Section 7 table: three new templates (`constructor_compare`, `season_drivers`, `country_circuits`), points / podium rankings at a circuit or for a team, city and country circuit aliases, person-context for surnames that are also teams, context-based resolution of ambiguous names in follow-ups, clarification replies that keep the rest of the question, small talk, more out-of-scope topics, and a friendly message when Neo4j is down. In the prediction view the features now reload whenever the driver or race changes, edits survive switching views, and a "Reset to data" button restores the data values.
* **Grounding check in the app.** The faithfulness metric's number check moved to `f1assist/verify.py` and is applied to every answer and explanation in the app; unsupported numbers are shown under the answer. One false alarm source was fixed in the process: a negative contribution written as a word ("lowered it by 2.9 pp" for −2.9) and positions written "P17".
* **Explanation prompt v4** for the three larger models (Section 6): facts as sentences and signed values in words, after a browser test of the app caught "two places behind" for a driver starting two places ahead.
* **Evaluation fixes.** Several false alarms in the automatic metrics were found by reading the flagged answers and fixed: list numbering read as numbers, "1 334" thousands spacing, dates written as "July 3rd, 1987", Unicode hyphens, a lower-case word read as a team name ("personal life" → Life; ALLaM v3 faithfulness 69.4% → 72.2%). The team-name check now covers every team in an answer, not only the first. Flagged answers were always checked by hand before being counted as hallucinations. The gold facts of one item (cp1, "How reliable was Williams…") were changed from the raw counts to the reliability value the question asks for; this moved a few correctness figures by one item (e.g. ALLaM zero-shot v1 89.8% → 92.6%).

# 9. Remaining limitations

* The graph has no sprint races, lap-by-lap data, tyres or standings. Season points tables are sums of race points, so for 2021+ they differ from the official standings (the scope sentence says so).
* The rule patterns and the embedding examples are hand-written. Questions far from both are sent back for rephrasing; there is no learned paraphrase model.
* Failures that remain after the probing round (Section 7): relative dates ("last year") are not resolved; "Compare Schumacher and Verstappen" → "Michael" narrows Verstappen to Jos (the namesake whose career overlaps); questions about data the schema lacks but phrased with F1 words ("How many laps is the Monaco Grand Prix?") get a rephrase request instead of a refusal; the labelled-set item "Who is in charge of the Mercedes team?" is still answered with Mercedes' record. A team named after a driver question ("How many wins did Hamilton have in 2019?" → "What about Ferrari?") switches to the team's record, by design.
* The cache keeps one value per slot. "Compare him with Perez" works, but multi-entity references such as "both of them" do not.
* Answer metrics are string-based. They can miss a correct answer that paraphrases a number ("a dozen") and do not judge the wording; the qualitative sheet covers fluency.
* The 7B model hallucinates under few-shot prompts even after the improvement, so it is prompted zero-shot. Free-tier rate limits make latency vary (we report the median as well), and the daily token cap means a full evaluation run has to be spread over more than one day (the cache makes this safe).
* The podium model is the Milestone 1 logistic regression: it cannot see weather, safety cars or crashes, and for sparse inputs its answer reflects what "missing" meant in training. Explanations describe what the model relies on, not why drivers reach the podium.

# Appendix – reproduction

See `README.md`. In short: start Neo4j → `python scripts/build_kg.py` → `streamlit run app/streamlit_app.py`. Evaluation: `eval/eval_intents.py`, `eval_qa.py` (and `eval_qa.py --testset eval/qa_heldout.json`), `eval_llm.py --version 1/2` (and `--version 3 --styles zero --models allam-2-7b`), `eval_explanations.py`, `error_analysis.py`, `qualitative_sheet.py`, then `report/build_report.py`. Tests: `pytest -q`. LLM calls are cached in `eval/results/llm_cache.jsonl`; `EVAL_CACHE_ONLY=1` replays the cache without API calls.
