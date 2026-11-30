# Error analysis

## QA test set: failures by stage (deployed system)

46 conversations; correct up to retrieval: 100.0%.
No intent, entity or query failure remains on the 46 conversations (ambiguous names, follow-ups, out-of-scope and empty results included).

## Intent stage on the 66-question intent set

**rule-based** – 13 errors: "On average where did Jenson Button finish at Interlagos?" (driver_performance → circuit_facts); "How many championship races has Spa-Francorchamps staged?" (circuit_facts → season_history); "In what year did Baku first appear on the calendar?" (circuit_facts → season_history); "Who climbed the most places during the 2023 Miami Grand Prix?" (qualifying_grid → race_facts); "How many different drivers took part in the 2017 season?" (season_history → rephrase); "Who moved to a new team between 2022 and 2023?" (season_history → rephrase)

**embedding (bge-small, masked)** – 12 errors: "Tell me how many races Fernando Alonso won in 2006" (driver_performance → rephrase); "What's Max Verstappen's points tally for the 2021 season?" (driver_performance → rephrase); "Give me Daniel Ricciardo's career podium count" (driver_performance → rephrase); "Pit Alonso against Raikkonen in their Ferrari years" (head_to_head → rephrase); "Rosberg or Hamilton - who had the upper hand in 2016?" (head_to_head → rephrase); "How many times did Leclerc qualify first in 2019?" (qualifying_grid → rephrase)

**hybrid (deployed)** – 2 errors: "Which constructors did Sergio Perez race for?" (driver_profile → rephrase); "Who is in charge of the Mercedes team right now?" (out_of_scope → constructor_performance)

## LLM stage (same rows for every model)

### Prompt v1: failures per model (out of 36 answers per style)

| style   | model               |   hallucination |   misread |
|:--------|:--------------------|----------------:|----------:|
| few     | allam-2-7b          |               6 |         6 |
| few     | openai/gpt-oss-120b |               0 |         3 |
| few     | openai/gpt-oss-20b  |               0 |         2 |
| few     | qwen/qwen3.8-27b    |               0 |         2 |
| zero    | allam-2-7b          |               2 |         4 |
| zero    | openai/gpt-oss-120b |               0 |         1 |
| zero    | openai/gpt-oss-20b  |               0 |         1 |
| zero    | qwen/qwen3.8-27b    |               0 |         3 |

### Prompt v2: failures per model (out of 36 answers per style)

| style   | model               |   hallucination |   misread |
|:--------|:--------------------|----------------:|----------:|
| few     | allam-2-7b          |              27 |         5 |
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
| zero    | allam-2-7b |              11 |

### Examples (prompt v1)

* **hallucination** · `allam-2-7b` (few-shot) · dp4: "In the 2019 Formula 1 season, Fernando Alonso achieved the most wins with 11, followed by Lewis Hamilton with 10 wins. Scope: Driver performance in the 2019 season; ties are kept in the order of the wins column." – not in context: {'numbers': [2019.0, 10.0, 2019.0], 'strings': [], 'names': []}
* **hallucination** · `allam-2-7b` (few-shot) · cp3: "In the 2022 season, Red Bull's team achieved a total of 17 wins, 28 podiums, and 724 points. Their reliability was 886%, with 39 classified finishes, 5 DNFs, and 2022 as the first season. Scope: The data covers the 2022 " – not in context: {'numbers': [886.0], 'strings': [], 'names': []}
* **hallucination** · `allam-2-7b` (zero-shot) · cp4: "Based on the retrieved results, the most reliable team between 2014 and 2021 is Alfa Romeo. They achieved a reliability rate of 0.846. Scope: The results cover the number of classified finishes, wins, podiums, points, an" – not in context: {'numbers': [30.0], 'strings': [], 'names': []}
* **hallucination** · `allam-2-7b` (few-shot) · rf2: "In the 2021 Abu Dhabi Grand Prix, Carlos Sainz secured the 3rd position for Ferrari, finishing behind Max Verstappen (1st) and Charles Leclerc (2nd). The knowledge graph does not contain information about the podium posi" – not in context: {'numbers': [], 'strings': [], 'names': ['charles leclerc']}
* **misread** · `openai/gpt-oss-20b` (few-shot) · dp2: "I don’t have the fastest‑lap information for the 2020 French Grand Prix in the data I retrieved. Scope: race classification of the 2020 French Grand Prix only." – correctness 0.00
* **misread** · `qwen/qwen3.8-27b` (zero-shot) · cp1: "Williams finished 83.1% of their 320 car entries between 2014 and 2021, recording 54 DNFs out of 160 races. They accumulated 829.0 points and 16 podiums during this period, with no wins. Scope: Figures cover every car en" – correctness 0.50
* **misread** · `allam-2-7b` (zero-shot) · cp1: "Between 2014 and 2021, Williams achieved a total of 16 podiums, 829 points, and a reliability of 0.831. They had 54 DNFs during that time. Scope: This covers Williams' performance in terms of wins, podiums, points, relia" – correctness 0.00
* **misread** · `openai/gpt-oss-120b` (few-shot) · cp1: "Williams had a reliability of 0.831 between 2014 and 2021, meaning about 83.1 % of its 320 car entries finished the races. Scope: all Williams car entries in the Results table for seasons 2014‑2021; includes all retireme" – correctness 0.50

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

### Failures found by probing the final system (not fixed, listed under the limitations)

| Stage | Example | Cause |
|---|---|---|
| query | "Which driver scored the most points at Monza?" → `circuit_info` (location, races held) | the intent is right, but there is no points-at-a-circuit ranking template; `circuit_top_winners` ranks by wins, and the router falls back to `circuit_info` |
| intent | "What was Verstappen's average finishing position in 2023?" → qualifying_grid | "average … position" is closer to the qualifying patterns and examples than to "finish" |
| entity | "When was Fittipaldi born?" → the constructor Fittipaldi's record | "Fittipaldi" is a team name and the surname of four drivers; team names are matched first, so no driver is extracted and no clarification is asked |
| intent | "Who won the 2021 championship?" → race_facts, then asks "which race?" | "who won" + a year looks like a race question; the season patterns expect "led the championship" or "points leader" |
