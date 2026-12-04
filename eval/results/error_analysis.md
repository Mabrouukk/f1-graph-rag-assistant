# Error analysis

## QA test set: failures by stage (deployed system)

46 conversations; correct up to retrieval: 100.0%.
Held-out set (26 conversations, new wordings, nothing tuned on it before the run): 88.5% on the first run; 100.0% after the three fixes listed below.
No intent, entity or query failure remains on the 46 conversations (ambiguous names, follow-ups, out-of-scope and empty results included).

## Intent stage on the 66-question intent set

**rule-based** – 12 errors: "On average where did Jenson Button finish at Interlagos?" (driver_performance → circuit_facts); "How many championship races has Spa-Francorchamps staged?" (circuit_facts → season_history); "In what year did Baku first appear on the calendar?" (circuit_facts → season_history); "Who climbed the most places during the 2023 Miami Grand Prix?" (qualifying_grid → race_facts); "How many different drivers took part in the 2017 season?" (season_history → rephrase); "Who moved to a new team between 2022 and 2023?" (season_history → rephrase)

**embedding (bge-small, masked)** – 12 errors: "Tell me how many races Fernando Alonso won in 2006" (driver_performance → rephrase); "What's Max Verstappen's points tally for the 2021 season?" (driver_performance → rephrase); "Give me Daniel Ricciardo's career podium count" (driver_performance → rephrase); "Pit Alonso against Raikkonen in their Ferrari years" (head_to_head → rephrase); "Rosberg or Hamilton - who had the upper hand in 2016?" (head_to_head → rephrase); "How many times did Leclerc qualify first in 2019?" (qualifying_grid → rephrase)

**hybrid (deployed)** – 1 error: "Who is in charge of the Mercedes team right now?" (out_of_scope → constructor_performance)

## LLM stage (same rows for every model)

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

### Failures found during development and fixed (with the fix)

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

### Failures found by probing the system with ~120 new questions on the real graph (fixed; regression tests in `tests/`)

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
