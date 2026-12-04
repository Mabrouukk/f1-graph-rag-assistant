"""Intent classification: a rule-based classifier and an embedding-similarity classifier.

Both return the same label set (9 graph question types + podium_prediction + out_of_scope),
or the special decision ``rephrase`` when they cannot decide.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .entities import Extraction, extract

# ---------------------------------------------------------------- label set
INTENTS = {
    "driver_performance": "Statistics of one driver (wins, podiums, points, starts, average finish, DNFs) for a season, "
                          "a range of seasons, a circuit or a team; or which driver has the most wins/podiums over a period.",
    "constructor_performance": "Statistics of one constructor/team (points, wins, podiums, reliability / finish rate, DNFs) "
                               "over a season or a period; or which team was the most reliable / most successful.",
    "head_to_head": "Compare two drivers in the races they both entered (or as teammates at one team): who finished ahead more often, points, wins.",
    "race_facts": "Facts about one race (Grand Prix + year): winner, podium, top-10 results, fastest lap, retirements, date and venue.",
    "circuit_facts": "Facts about one circuit: where it is, how many Grands Prix it hosted and when, which races it held, who won most there.",
    "qualifying_grid": "Qualifying and the starting grid: pole positions, pole-sitter of a race, Q3 appearances, places gained from grid to finish.",
    "pit_stops": "Pit stops: fastest stops in a race, stops per driver in a race, a driver's pit-stop summary, team pit-stop averages in a season.",
    "season_history": "Season-level history: championship points table / leader of a season, constructors' points table, "
                      "number of drivers or races in a season, drivers who changed teams between two seasons.",
    "driver_profile": "Biographical facts about a driver from the graph: nationality, date of birth, car number/code, debut and last race, teams driven for.",
    "podium_prediction": "Asks the podium model to predict / estimate whether a driver will finish in the top 3 of a race.",
    "out_of_scope": "Anything the knowledge graph cannot answer: non-F1 topics, or F1 data that is not in the graph "
                    "(weather, tyres, salaries, sprint races, lap-by-lap data, penalties, team principals, news).",
}
GRAPH_INTENTS = [i for i in INTENTS if i not in ("podium_prediction", "out_of_scope")]

# Example phrasings used to BUILD the classifiers (the evaluation set in eval/ is phrased differently).
EXAMPLES = {
    "driver_performance": [
        "How many podiums did Leclerc get in 2022?", "How many races has Alonso won?",
        "What was Hamilton's average finishing position at Monza?", "How many points did Norris score in 2023?",
        "How many wins did Vettel have with Red Bull?", "What are Bottas's career statistics?",
        "How many times did Perez retire in 2021?", "Which driver won the most races in the 2010s?",
        "Who has the most podiums since 2014?", "How did Sainz perform between 2019 and 2022?",
        "How many Grands Prix has Russell started?", "What is Raikkonen's best finish at Spa?",
    ],
    "constructor_performance": [
        "How reliable was Williams between 2014 and 2021?", "How many points did Ferrari score in 2019?",
        "How many wins did Red Bull get in 2023?", "How many podiums did McLaren take from 2021 to 2024?",
        "Which team was the most reliable in the hybrid era?", "What was Haas's finishing rate in 2018?",
        "How many races did Mercedes win in 2016?", "How many DNFs did Alpine have in 2022?",
        "Which constructor won the most races between 2010 and 2013?", "How did Aston Martin perform in 2023?",
    ],
    "head_to_head": [
        "Who finished ahead more often, Norris or Ricciardo at McLaren?", "Compare Hamilton and Rosberg at Mercedes",
        "Verstappen vs Perez in 2023", "How did Alonso do against Massa as teammates?",
        "Head to head between Leclerc and Sainz", "Was Button better than Hamilton when they were teammates?",
        "Who beat whom more often, Vettel or Webber?", "Russell versus Albon in 2019 and 2020",
        "Did McLaren or Williams score more points in 1990?",
    ],
    "race_facts": [
        "Who won the 2019 German Grand Prix?", "Who was on the podium at the 2021 Abu Dhabi Grand Prix?",
        "Who set the fastest lap in the 2020 British Grand Prix?", "Who retired from the 2022 Bahrain Grand Prix?",
        "When and where was the 2023 Las Vegas Grand Prix held?", "Give me the top 10 of the 2016 Spanish Grand Prix",
        "Who finished third in the 2012 Brazilian Grand Prix?", "Results of the 2008 Singapore Grand Prix",
        "Which drivers did not finish the 2018 Australian Grand Prix?", "Who won the race at Monza in 2020?",
    ],
    "circuit_facts": [
        "Where is Suzuka?", "How many Grands Prix have been held at Monza?", "Who has won the most races at Monaco?",
        "Which races took place at the Red Bull Ring in 2020?", "When was the first race at the Circuit of the Americas?",
        "In which country is the Hungaroring?", "List the races held at Silverstone since 2015",
        "Which driver has the most wins at Spa?",
        "Which circuits in Spain have hosted a Grand Prix?", "Who scored the most points at Suzuka?",
    ],
    "qualifying_grid": [
        "How many pole positions did Hamilton get in 2015?", "Who was on pole at the 2021 Monaco Grand Prix?",
        "Which driver gained the most places from the grid at Monza in 2021?", "How many Q3 appearances did Albon have in 2022?",
        "Who took the most poles in 2023?", "What was Verstappen's average qualifying position in 2020?",
        "Who started on the front row at the 2019 Italian Grand Prix?", "Who made up the most positions in the 2022 Hungarian Grand Prix?",
    ],
    "pit_stops": [
        "What was the fastest pit stop at the 2023 Qatar Grand Prix?", "How many pit stops did each driver make at the 2022 Monaco Grand Prix?",
        "What was Hamilton's average pit stop time in 2021?", "Which team had the quickest average pit stops in 2019?",
        "How many times did Verstappen pit at the 2021 Abu Dhabi Grand Prix?", "Who had the slowest stops at Silverstone in 2020?",
        "What is the average number of stops per driver in the 2019 Hungarian Grand Prix?",
    ],
    "season_history": [
        "Who led the championship points in 2021?", "How many drivers raced in 2010?",
        "Which drivers changed teams between 2020 and 2021?", "Which constructor scored the most points in 2014?",
        "How many races were held in the 2021 season?", "Show the 2016 drivers' points table",
        "Who were the top five in the 2012 standings?", "Who switched teams from 2018 to 2019?",
        # added after probing: championship winners and team line-ups were read as race questions / driver profiles
        "Who won the 1998 drivers' championship?", "Who was world champion in 2011?",
        "Who drove for Williams in 2019?", "Which drivers raced for Renault in 2005?",
    ],
    "driver_profile": [
        "Which teams has Alonso driven for?", "When did Kimi Raikkonen make his debut?", "What nationality is Oscar Piastri?",
        "When was Sebastian Vettel born?", "How many seasons did Button race in Formula 1?",
        "What is Lando Norris's car number?", "When was Michael Schumacher's last race?", "Tell me about Charles Leclerc",
    ],
    "podium_prediction": [
        "Predict Norris at the 2024 Miami Grand Prix", "Will Leclerc finish on the podium at Monaco 2024 starting from pole?",
        "What are Verstappen's podium chances at the 2023 Japanese Grand Prix?",
        "What is the probability that Hamilton gets a podium at Silverstone in 2024 from P2?",
        "Could Piastri finish in the top three at the 2024 Italian Grand Prix?", "Run the podium model for Sainz at Monza 2023",
        "How likely is Russell to make the podium in Austria 2024?",
    ],
    "out_of_scope": [
        "What will the weather be at Spa this weekend?", "How much does Verstappen earn per year?",
        "Which tyres did Hamilton use in the 2021 Abu Dhabi Grand Prix?", "Who won the Champions League in 2023?",
        "Write me a poem about racing", "Who won the sprint race at Silverstone in 2021?",
        "How many laps did Leclerc lead in 2022?", "Who is the Red Bull team principal?",
        "What is the capital of France?", "Recommend a good restaurant in Monaco",
        "How many overtakes happened in the 2023 Dutch Grand Prix?", "What penalty did Alonso get in Saudi Arabia 2023?",
    ],
}

# ---------------------------------------------------------------- shared helpers
FOLLOWUP_RE = re.compile(r"^(and|what about|how about|same|what of|now|also|ok|okay|then|but)\b|^(in|for|at)\s+(year|driver|team|circuit)\b")
OOS_RE = re.compile(
    r"\b(weather|rain(ing|y)?|temperature|forecast for|tyres?|tires?|compounds?|salary|salaries|earns?|earning|net worth|paid|"
    r"contract|sponsors?|girlfriend|wife|married|instagram|twitter|tickets?|livery|horsepower|top speed|laps? led|led .* laps|"
    r"overtakes?|overtaking|sprint|laps? \w+ \w+ lead|laps? led|led the most laps|penalt(y|ies)|safety car|team principal|boss|interview|podcast|stream|tv|lap record|"
    r"telemetry|drs|setup|f2|formula 2|indycar|motogp|nascar|football\w*|soccer|champions league|nba|recipe|poem|joke|"
    r"stocks?|bitcoin|movie|song|capital of|restaurant|hotel|news|rumou?rs?|budget cap|cost cap|helmet|merch|"
    r"engines?|power units?|gearbox|tall|height|weighs?|weight|brother|sister|father|mother|son|daughter|family|"
    r"ceo|owner|owns|how many (world )?(championships|titles)|world titles)\b")
# greetings / help requests: answered with what the assistant can do (no retrieval, cache kept)
SMALLTALK_RE = re.compile(r"^\s*(hi|hello|hey|thanks?|thank you|thx|ok(ay)?|good (morning|evening)|bye|help|"
                          r"what can you do|who are you|how do(es)? (this|it|you) work)\b[\s!?.]*$", re.I)
F1_WORDS_RE = re.compile(
    r"\b(f1|formula ?1|formula one|grand prix|gp|race|races|raced|racing|driver|drivers|team|teams|constructor|constructors|"
    r"circuit|track|pole|poles|podium|podiums|pit|pits|qualif\w*|grid|championship|champion|season|win|wins|won|points|"
    r"lap|laps|dnf|retire\w*|finish\w*|teammates?)\b")


def is_followup(text: str, ex: Extraction) -> bool:
    t = text.lower().strip()
    if len(ex.drivers) >= 2:
        return False             # a comparison of two named drivers is a new, complete question
    if FOLLOWUP_RE.search(t):
        return True
    content = [w for w in re.findall(r"[a-zA-Z]+", ex.masked)
               if w not in {"DRIVER", "TEAM", "CIRCUIT", "RACE", "YEAR", "in", "the", "at", "for", "with", "and", "of"}]
    return len(content) <= 1 and bool(ex.named_slots())


def has_f1_signal(text: str, ex: Extraction) -> bool:
    return bool(ex.named_slots()) or bool(F1_WORDS_RE.search(text.lower()))


@dataclass
class IntentResult:
    intent: str | None                # None -> rephrase
    method: str
    confidence: float = 0.0
    scores: dict = field(default_factory=dict)
    reason: str = ""
    followup: bool = False


# ---------------------------------------------------------------- rule-based classifier
RULES = {
    "podium_prediction": [(r"\b(predict\w*|prediction|forecast|probabilit\w*|chances?|odds|likely|likelihood|podium model|run the model)\b", 3),
                          (r"\b(will|would|could|can)\b.*\b(podium|top ?3|top three|finish in the top)\b", 3),
                          (r"\b(expected to|going to)\b.*\b(podium|top three|top 3)\b", 3)],
    "pit_stops": [(r"\bpit ?stops?\b|\bpitstops?\b|\bpitted\b|\bpit(s|ting)?\b|\bstops?\b|\bpit crew\b|\btyre change\b|\bin the pits?\b", 3)],
    "qualifying_grid": [(r"\bpoles?\b|\bpole ?positions?\b|\bpole ?sitter\b|\bqualif\w*\b|\bq[123]\b", 3),
                        (r"\bfront row\b|\bgrid\b|\bplaces gained\b|\bgain(ed)?\b.*\b(places|positions)\b|\bmade up\b.*\bpositions\b|\bpositions? (gained|made up)\b|\bstarted (from|on)\b", 3)],
    "head_to_head": [(r"\b(vs\.?|versus|against|compare\w*|comparison|head ?to ?head|ahead more often|beat (whom|more)|who was better|better than|outperform\w*|teammate battle)\b", 3)],
    "driver_profile": [(r"\b(born|birthday|date of birth|how old|age|nationality|nationalities|where is \w+ from|debut|debuted|first (f1 )?race|last (f1 )?race|final race|car number|race number|driver code|which teams has|teams has|driven for|drove for|raced for)\b", 3),
                       (r"\bhow many seasons\b", 2)],
    "circuit_facts": [(r"\b(where is|located|location|which country|what country|in which city|held at|hosted|host(ed)? at|took place at|races? (held )?at|first race at|last race at|the circuit|the track)\b", 2),
                      (r"\bhow many (races|grands? prix|times)\b.*\b(held|hosted|at)\b", 2)],
    "race_facts": [(r"\b(who won|winner|won the|podium (of|at)|on the podium|results?|classification|fastest lap|retire\w*|dnfs?|did not finish|didn't finish|crashed out|when (was|is)|where (was|is)|finish(ed)? (first|second|third|1st|2nd|3rd|p1|p2|p3)|top (3|10|ten|three))\b", 1)],
    "season_history": [(r"\b(championship|champion|title|standings|points (table|leader)|led the (championship|standings|points)|leader of the championship|drivers' (championship|table)|constructors' (championship|table)|season overview|calendar)\b", 3),
                       (r"\b(how many drivers|how many races were|races were held in|races (in|were in) the \d{4}|changed teams|switch(ed)? teams|moved teams|team changes|changed constructors|who switched)\b", 3),
                       (r"\bmost points in\b", 2)],
    "constructor_performance": [(r"\b(reliab\w*|finish(ing)? rate|dnf rate|retirement rate|classified|mechanical)\b", 2),
                                (r"\b(which|what) (team|constructor)\b", 2)],
    "driver_performance": [(r"\b(wins?|won|victories|podiums?|points|scored|average finish\w*|avg finish|finishing position|career|statistics|stats|record|starts|started|best finish|perform\w*|how did|dnfs?|retire\w* \w+ times)\b", 1),
                           (r"\bhow many (times|races|grands? prix)\b", 1),
                           (r"\bwho (has|had|got|scored|took|won|collected)\b.*\b(most|fewest)\b.*\b(wins|victories|podiums|races)\b", 2)],
}
PRIORITY = ["podium_prediction", "out_of_scope", "pit_stops", "qualifying_grid", "head_to_head", "driver_profile",
            "season_history", "circuit_facts", "race_facts", "constructor_performance", "driver_performance"]


def rule_scores(text: str, ex: Extraction) -> dict:
    t = text.lower()
    s = {k: 0.0 for k in INTENTS}
    for intent, pats in RULES.items():
        for pat, w in pats:
            if re.search(pat, t):
                s[intent] += w
    if OOS_RE.search(t):
        s["out_of_scope"] += 4
    nd = len(ex.drivers)
    # entity cues (paraphrase-robust: the entities say what the question is about)
    if nd >= 2:
        s["head_to_head"] += 2
    if s["race_facts"] and (ex.race_names or ex.circuit is not None):
        s["race_facts"] += 1
    if ex.race_names or (ex.circuit is not None and ex.season is not None and not ex.drivers):
        s["race_facts"] += 1.5
        s["pit_stops"] += 0.5 if s["pit_stops"] else 0
        s["qualifying_grid"] += 0.5 if s["qualifying_grid"] else 0
    if ex.circuit is not None and not ex.race_names and ex.season is None:
        s["circuit_facts"] += 1.5
    if re.search(r"\b(most|more) (wins|victories|races won)\b.*\bat\b", t) and ex.circuit is not None:
        s["circuit_facts"] += 2
    if ex.constructor is not None and nd == 0:
        s["constructor_performance"] += 2
    if nd == 1 and not ex.race_names:
        s["driver_performance"] += 1
    if nd >= 1 and re.search(r"\b(tell me about|who is)\b", t):
        s["driver_profile"] += 3      # "who is ..." asks for a driver's profile only when a driver is named
    team_link = re.search(r"\b(drive|drove|driven|driving|race|raced|racing) for\b|\bteams? did\b", t)
    if team_link and nd >= 1:
        s["driver_profile"] += 3      # "What team did Hamilton drive for in 2012?"
    if team_link and nd == 0 and ex.constructor is not None:
        s["season_history"] += 4      # "Who drove for McLaren in 2020?" = a team's line-up, not a driver profile
        s["driver_profile"] = 0
    if ex.constructor2 is not None and nd == 0:
        s["head_to_head"] += 3        # "Did Ferrari or Mercedes score more points in 2018?"
    if ex.country is not None and ex.circuit is None and re.search(r"\b(circuits?|tracks?|venues?)\b", t):
        s["circuit_facts"] += 3       # "Which circuits are in Italy?"
    if re.search(r"\b(which|what) (driver|drivers)\b.*\b(most|fewest)\b", t) and nd == 0:
        s["driver_performance"] += 1
    if s["podium_prediction"] and nd == 0 and not re.search(r"predict|model", t):
        s["podium_prediction"] = 0
    if s["podium_prediction"] and nd >= 1:
        s["podium_prediction"] += 2
    if re.search(r"\b(most|fewest)\b", t) and not ex.race_names:
        s["race_facts"] = min(s["race_facts"], 0.5)
    if s["race_facts"] and s["season_history"] and not ex.race_names:
        s["race_facts"] -= 1
    return s


def classify_rules(text: str, ex: Extraction | None = None, cached_intent: str | None = None) -> IntentResult:
    ex = ex or extract(text)
    s = rule_scores(text, ex)
    best = max(s.values())
    followup = is_followup(text, ex)
    if not has_f1_signal(text, ex) and not (cached_intent and followup):
        # no F1 entity and no F1 word: outside Formula 1, whatever generic pattern matched ("who is ...")
        return IntentResult("out_of_scope", "rules", 1.0, s, "no Formula 1 entity or vocabulary in the message")
    if best <= 0:
        if cached_intent and followup:
            return IntentResult(cached_intent, "rules", 1.0, s, "follow-up without a new intent keeps the cached intent", True)
        return IntentResult(None, "rules", 0.0, s, "no intent pattern matched")
    if cached_intent and followup and s.get(cached_intent, 0) == best:
        return IntentResult(cached_intent, "rules", 1.0, s, "follow-up", True)
    top = [k for k, v in s.items() if v == best]
    intent = min(top, key=PRIORITY.index)
    return IntentResult(intent, "rules", best, s, f"pattern score {best}", followup)


# ---------------------------------------------------------------- embedding classifier
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
MIN_SCORE = 0.62
MARGIN = 0.02


@lru_cache(maxsize=4)
def _encoder(name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, device="cpu")


@lru_cache(maxsize=4)
def _example_matrix(name: str, mask: bool):
    texts, labels = [], []
    for intent, exs in EXAMPLES.items():
        for e in exs:
            texts.append(extract(e).masked if mask else e)
            labels.append(intent)
    emb = _encoder(name).encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(emb), labels


def embedding_scores(text: str, ex: Extraction, model: str = EMBED_MODEL, mask: bool = True) -> dict:
    mat, labels = _example_matrix(model, mask)
    q = _encoder(model).encode([ex.masked if mask else text], normalize_embeddings=True, show_progress_bar=False)[0]
    sims = mat @ q
    per = {}
    for lab, sim in zip(labels, sims):
        per.setdefault(lab, []).append(float(sim))
    # intent score = mean of its two most similar examples (less noisy than the single nearest)
    return {lab: float(np.mean(sorted(v, reverse=True)[:2])) for lab, v in per.items()}


def classify_embedding(text: str, ex: Extraction | None = None, cached_intent: str | None = None,
                       model: str = EMBED_MODEL, mask: bool = True, min_score: float = MIN_SCORE,
                       margin: float = MARGIN) -> IntentResult:
    ex = ex or extract(text)
    followup = is_followup(text, ex)
    s = embedding_scores(text, ex, model, mask)
    ranked = sorted(s.items(), key=lambda kv: -kv[1])
    (best, b1), (second, b2) = ranked[0], ranked[1]
    # follow-up handling: a follow-up that does not name a new intent keeps the cached intent
    explicit = rule_scores(text, ex)
    names_new_intent = max(v for k, v in explicit.items() if k != "out_of_scope") >= 2
    if cached_intent and followup and not names_new_intent:
        return IntentResult(cached_intent, "embedding", b1, s, "follow-up without a new intent keeps the cached intent", True)
    oos_evidence = bool(OOS_RE.search(text.lower())) or not has_f1_signal(text, ex)
    if not has_f1_signal(text, ex):
        # evidence, not similarity: no Formula 1 entity and no Formula 1 word at all ("Who is the best footballer?")
        return IntentResult("out_of_scope", "embedding", b1, s, "no Formula 1 entity or vocabulary in the message")
    if b1 < min_score:
        if oos_evidence:
            return IntentResult("out_of_scope", "embedding", b1, s, "low similarity AND out-of-scope evidence (topic keyword / no F1 content)")
        return IntentResult(None, "embedding", b1, s, f"best score {b1:.2f} < minimum {min_score}")
    if best == "out_of_scope" and not oos_evidence:
        # never out of scope by similarity alone
        return IntentResult(None, "embedding", b1, s, "nearest intent is out_of_scope but the message has no out-of-scope evidence")
    if best != "out_of_scope" and oos_evidence and OOS_RE.search(text.lower()):
        return IntentResult("out_of_scope", "embedding", b1, s, "asks for data the graph does not hold")
    if b1 - b2 < margin:
        return IntentResult(None, "embedding", b1, s, f"too close: {best} {b1:.2f} vs {second} {b2:.2f} (margin {margin})")
    return IntentResult(best, "embedding", b1, s, f"nearest intent {best} ({b1:.2f}, next {second} {b2:.2f})", followup)


# Keyword evidence an intent cannot do without: a message routed to pit stops must mention a stop, one routed to
# qualifying must mention qualifying / pole / grid / places gained. Found by probing: "What was Verstappen's average
# finishing position in 2023?" is nearest to the qualifying example "...average qualifying position in 2020?".
EVIDENCE = {
    "qualifying_grid": re.compile(r"\b(qualif\w*|poles?|pole[- ]?sitter|grid|q[123]|front row|gain\w*|places|made up|climb\w*|"
                                  r"start(s|ed|ing)? (from|on|in)|line[sd]? up|positions? (gained|made))\b"),
    "pit_stops": re.compile(r"\b(pit\w*|stops?|crew|tyre change|in the pits)\b"),
}
CHAMPION_RE = re.compile(r"\b(championship|champion|title|standings)\b")


def structural_intent(text: str, ex: Extraction) -> str | None:
    """Entity structures that decide the intent whatever the wording is closest to."""
    t = text.lower()
    nd = len(ex.drivers)
    if ex.constructor2 is not None and nd == 0 and not re.search(r"chang|switch|mov", t):
        return "head_to_head"                                  # two teams compared
    if ex.constructor is not None and nd == 0 and re.search(r"\b(drive|drove|driven|race|raced|racing) for\b|\bline-?ups?\b", t):
        return "season_history"                                # a team's drivers in a season
    if nd == 1 and ex.constructor is None and re.search(r"\b(which|what) (teams?|constructors?)\b", t) and \
            re.search(r"\b(drive|drove|driven|driving|race|raced|racing)\b", t):
        return "driver_profile"                                # "What team did Hamilton drive for in 2012?"
    if ex.country is not None and ex.circuit is None and re.search(r"\b(circuits?|tracks?|venues?)\b", t):
        return "circuit_facts"
    return None


def classify_hybrid(text: str, ex: Extraction | None = None, cached_intent: str | None = None) -> IntentResult:
    """Embedding decision first; when it abstains, a confident rule match (score >= 2) is used instead.
    Two deterministic checks run on top: entity structures that fix the intent, and keyword evidence that an
    intent needs (an embedding guess without that evidence is replaced by the rules, or a rephrase request)."""
    ex = ex or extract(text)
    e = classify_embedding(text, ex, cached_intent)
    t = text.lower()
    if e.intent not in (None, "out_of_scope") and not e.followup:
        s = structural_intent(text, ex)
        if s and s != e.intent:
            return IntentResult(s, "hybrid(structure)", e.confidence, e.scores, f"entity structure overrides embedding {e.intent}")
        if e.intent == "race_facts" and re.search(r"\b(qualif\w*|pole|pole[- ]?sitter)\b", t) and \
                not re.search(r"\b(won|wins?|winner|finish\w*|podium|result\w*|retire\w*)\b", t):
            return IntentResult("qualifying_grid", "hybrid(evidence)", e.confidence, e.scores,
                                "asks about qualifying, not the race result")
        if e.intent == "race_facts" and CHAMPION_RE.search(t) and not ex.race_names and ex.circuit is None:
            return IntentResult("season_history", "hybrid(evidence)", e.confidence, e.scores,
                                "asks about a championship, not one race (no Grand Prix named)")
        if e.intent in EVIDENCE and not EVIDENCE[e.intent].search(t):
            r = classify_rules(text, ex, cached_intent)
            if r.intent not in (None, e.intent) and r.confidence >= 1:
                return IntentResult(r.intent, "hybrid(evidence)", r.confidence, r.scores,
                                    f"embedding chose {e.intent} but the message has no {e.intent} keyword; rules: {r.reason}")
            return IntentResult(None, "hybrid(evidence)", e.confidence, e.scores, f"no {e.intent} keyword in the message")
    if e.intent is not None:
        return e
    r = classify_rules(text, ex, cached_intent)
    if r.intent is not None and (r.confidence >= 2 or r.followup or r.intent == "out_of_scope"):
        return IntentResult(r.intent, "hybrid(rules)", r.confidence, r.scores, f"embedding abstained ({e.reason}); rules: {r.reason}", r.followup)
    return IntentResult(None, "hybrid", e.confidence, e.scores, e.reason)


DEPLOYED = "hybrid"   # justified in report §4 (eval/results/intent_summary.json)


def classify(text: str, ex: Extraction | None = None, cached_intent: str | None = None, method: str | None = None) -> IntentResult:
    method = method or DEPLOYED
    if method == "rules":
        return classify_rules(text, ex, cached_intent)
    if method == "embedding":
        return classify_embedding(text, ex, cached_intent)
    return classify_hybrid(text, ex, cached_intent)
