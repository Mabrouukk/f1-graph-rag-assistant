"""Entity extraction: drivers, constructors, circuits, races (GP name + year), seasons / year ranges,
plus the pre-race details used by the prediction intent (grid / qualifying position).

Every entity is resolved against the gazetteer loaded from the knowledge graph, so the ids passed
to the Cypher templates always exist in the graph. Ambiguous names are reported, never guessed.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from functools import lru_cache

from .gazetteer import (CIRCUIT_ALIASES, COMMON_WORD_SURNAMES, CONSTRUCTOR_ALIASES, DRIVER_NICKNAMES,
                        RACE_ALIASES, compact, gazetteer, norm)

MIN_YEAR, MAX_YEAR = 1950, 2024          # seasons covered by the knowledge graph
YEAR_RE = r"(19[5-9]\d|20[0-3]\d)"

ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
            "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14,
            "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20}
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
                "ten": 10, "fifteen": 15, "twenty": 20}

# GP aliases that are too ambiguous on their own (need "GP"/"Grand Prix" right after them)
RACE_ALIAS_NEEDS_GP = {"us", "usa", "american", "mexico", "pacific", "europe", "european", "india", "indian",
                       "monaco", "miami", "baku", "jeddah", "imola", "sochi", "austin", "cota", "mugello", "sakhir",
                       "las vegas", "vegas", "long beach", "detroit", "dallas", "pescara", "sao paulo", "mexico city",
                       "abu dhabi", "singapore", "bahrain", "qatar", "luxembourg", "san marino", "uk"}

PRONOUN_RE = re.compile(r"\b(he|his|him|she|her|they|their|them|the driver)\b")
TEAM_PRONOUN_RE = re.compile(r"\b(the team|that team|this team|the constructor|they|their)\b")
# words that make a name a PERSON: "When was Fittipaldi born?" is the driver, not the Fittipaldi team
PERSON_CONTEXT_RE = re.compile(r"\b(born|birthday|date of birth|how old|age|nationality|debut|debuted|first race|last race|"
                               r"car number|race number|driver code|teams has|driven for|drove for|raced for)\b")
# extra spellings of the country names used in the graph (Circuit.circuit_country)
COUNTRY_SYNONYMS = {"united states": "USA", "america": "USA", "usa": "USA", "united kingdom": "UK",
                    "great britain": "UK", "britain": "UK", "england": "UK", "uk": "UK", "uae": "UAE",
                    "united arab emirates": "UAE", "holland": "Netherlands", "south korea": "Korea"}


@dataclass
class DriverMention:
    text: str
    candidates: list[int]
    resolved: int | None = None
    note: str = ""


@dataclass
class Extraction:
    drivers: list[DriverMention] = field(default_factory=list)
    constructor: int | None = None
    constructor_candidates: list[int] = field(default_factory=list)
    constructor2: int | None = None                           # second team named ("Ferrari or Mercedes")
    constructors: list[int] = field(default_factory=list)     # every team named, in order (used by the grounding check)
    circuit: int | None = None
    country: str | None = None                                # country as written in the graph ("Italy", "UK")
    race_names: list[str] = field(default_factory=list)       # canonical GP names mentioned
    season: int | None = None
    year_from: int | None = None
    year_to: int | None = None
    grid: int | None = None
    quali: int | None = None
    pit_lane: bool = False
    limit: int | None = None
    pronoun: bool = False
    team_pronoun: bool = False
    notes: list[str] = field(default_factory=list)
    masked: str = ""

    @property
    def resolved_drivers(self) -> list[int]:
        return [d.resolved for d in self.drivers if d.resolved is not None]

    @property
    def ambiguous_drivers(self) -> list[DriverMention]:
        return [d for d in self.drivers if d.resolved is None and len(d.candidates) > 1]

    def named_slots(self) -> set[str]:
        s = set()
        if self.drivers:
            s.add("driver")
        if len(self.drivers) > 1:
            s.add("driver2")
        if self.constructor is not None:
            s.add("constructor")
        if self.constructor2 is not None:
            s.add("constructor2")
        if self.circuit is not None:
            s.add("circuit")
        if self.country is not None and self.circuit is None:
            s.add("country")
        if self.race_names:
            s.add("race_name")
        if self.season is not None or self.year_from is not None or self.year_to is not None:
            s.add("time")
        return s


# ------------------------------------------------------------------ lookup tables
@lru_cache(maxsize=1)
def _tables():
    g = gazetteer()
    drivers = {d["id"]: d for d in g["drivers"]}
    full, surname, codes, refs = {}, {}, {}, {}
    for d in g["drivers"]:
        full.setdefault(norm(f"{d['forename']} {d['surname']}"), []).append(d["id"])
        surname.setdefault(norm(d["surname"]), []).append(d["id"])
        if d.get("code") and d["entries"] > 0:
            codes.setdefault(d["code"].upper(), []).append(d["id"])
        refs[d["ref"]] = d["id"]
    nick = {}
    for k, ref in DRIVER_NICKNAMES.items():
        if ref in refs:
            nick[norm(k)] = [refs[ref]]
        else:  # surname form
            ids = surname.get(norm(ref), [])
            if ids:
                nick[norm(k)] = [max(ids, key=lambda i: drivers[i]["last_year"] or 0)]

    cons = {c["id"]: c for c in g["constructors"]}
    cons_by_ref = {c["ref"]: c["id"] for c in g["constructors"]}
    cons_alias = {}
    for c in g["constructors"]:
        if c["entries"] > 0:
            cons_alias.setdefault(norm(c["name"]), []).append(c["id"])
    for ref, aliases in CONSTRUCTOR_ALIASES.items():
        if ref in cons_by_ref:
            for a in aliases:
                cons_alias[norm(a)] = [cons_by_ref[ref]]
    cons_compact = {compact(k): v for k, v in cons_alias.items()}

    circ = {c["id"]: c for c in g["circuits"]}
    circ_by_ref = {c["ref"]: c["id"] for c in g["circuits"]}
    circ_alias = {}
    for c in g["circuits"]:
        circ_alias.setdefault(norm(c["name"]), []).append(c["id"])
    for ref, aliases in CIRCUIT_ALIASES.items():
        if ref in circ_by_ref:
            for a in aliases:
                circ_alias[norm(a)] = [circ_by_ref[ref]]
    race_alias = {}
    for r in g["races"]:
        base = norm(r["name"].replace("Grand Prix", ""))
        race_alias.setdefault(base, set()).add(r["name"])
    for name, aliases in RACE_ALIASES.items():
        for a in aliases:
            race_alias.setdefault(norm(a), set()).add(name)
    race_alias = {k: sorted(v) for k, v in race_alias.items() if k}

    # a city (Circuit.circuit_loc) or a country with only ONE circuit in the graph also names that circuit
    # ("Abu Dhabi", "Madrid", "Reims", "in Bahrain", "in Qatar"); shared cities/countries are left out, and so is
    # a place whose Grand Prix was held elsewhere ("Styria" is Zeltweg's region, the Styrian GP ran at the Red Bull Ring)
    by_country = {}
    for c in g["circuits"]:
        by_country.setdefault(norm(c["country"]), []).append(c["id"])
    countries = {k: next(c["country"] for c in g["circuits"] if norm(c["country"]) == k) for k in by_country if k}
    for syn, canon in COUNTRY_SYNONYMS.items():
        if norm(canon) in countries:
            countries[syn] = countries[norm(canon)]
    held_at = {}
    for r in g["races"]:
        held_at.setdefault(r["circuit_id"], set()).add(r["name"])
    for key in ("location", "country"):
        counts = {}
        for c in g["circuits"]:
            counts.setdefault(norm(c.get(key) or ""), []).append(c["id"])
        for k, ids in counts.items():
            if not k or len(ids) != 1 or k in circ_alias:
                continue
            if k in countries and len(by_country.get(norm(countries[k]), [])) > 1:
                continue                      # a city spelled like a multi-circuit country ("United States")
            if k in race_alias and not set(race_alias[k]) & held_at.get(ids[0], set()):
                continue
            circ_alias[k] = ids

    races = g["races"]
    return dict(drivers=drivers, full=full, surname=surname, codes=codes, nick=nick, cons=cons,
                cons_alias=cons_alias, cons_compact=cons_compact, circ=circ, circ_alias=circ_alias,
                race_alias=race_alias, races=races, countries=countries)


def driver_name(did: int) -> str:
    d = _tables()["drivers"].get(did)
    return f"{d['forename']} {d['surname']}" if d else str(did)


def constructor_name(cid: int) -> str:
    c = _tables()["cons"].get(cid)
    return c["name"] if c else str(cid)


def circuit_name(cid: int) -> str:
    c = _tables()["circ"].get(cid)
    return c["name"] if c else str(cid)


def race_label(race_id: int) -> str:
    for r in _tables()["races"]:
        if r["id"] == race_id:
            return f"{r['year']} {r['name']}"
    return str(race_id)


def race_by_id(race_id: int) -> dict | None:
    return next((r for r in _tables()["races"] if r["id"] == race_id), None)


# ------------------------------------------------------------------ time expressions
def extract_time(raw: str):
    t = raw.lower().replace("–", "-").replace("—", "-")
    m = re.search(rf"\b(?:between|from)\s+{YEAR_RE}\s*(?:and|to|into|until|till|through|-)\s*{YEAR_RE}\b", t) or \
        re.search(rf"\b{YEAR_RE}\s*(?:-|to|into|until|till|through)\s*{YEAR_RE}\b", t)
    if m:
        a, b = sorted((int(m.group(1)), int(m.group(2))))
        return None, a, b
    m = re.search(r"\b(19[5-9]0|20[0-2]0)s\b", t)
    if m:
        a = int(m.group(1))
        return None, a, a + 9
    m = re.search(rf"\b(?:before|prior to|earlier than)\s+{YEAR_RE}\b", t)
    if m:
        return None, None, int(m.group(1)) - 1
    m = re.search(rf"\b(?:after)\s+{YEAR_RE}\b", t)
    if m:
        return None, int(m.group(1)) + 1, None
    m = re.search(rf"\b(?:since|from)\s+{YEAR_RE}\b", t)
    if m:
        return None, int(m.group(1)), None
    m = re.search(rf"\b(?:until|up to|through|till|by)\s+{YEAR_RE}\b", t)
    if m:
        return None, None, int(m.group(1))
    years = [int(y) for y in re.findall(rf"\b{YEAR_RE}\b", t)]
    if len(years) >= 2 and re.search(rf"{years[0]}\s*(and|&|vs|,)\s*{years[1]}", t):
        a, b = sorted(years[:2])
        return None, a, b
    if years:
        return years[0], None, None
    return None, None, None


def _num(tok: str) -> int | None:
    tok = tok.lower()
    if tok.isdigit():
        return int(tok)
    if tok in ORDINALS:
        return ORDINALS[tok]
    if tok in NUMBER_WORDS:
        return NUMBER_WORDS[tok]
    m = re.fullmatch(r"(\d+)(st|nd|rd|th)", tok)
    return int(m.group(1)) if m else None


POS_TOKEN = r"(?:p|position\s+)?(\d{1,2}(?:st|nd|rd|th)?|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|twentieth)"


def extract_positions(raw: str):
    t = raw.lower()
    grid = quali = None
    pit_lane = bool(re.search(r"pit ?lane start|from the pit ?lane|starts? (?:from )?the pit ?lane", t))
    if re.search(r"\b(?:qualif\w*|qualifies|took|takes|on)\s+(?:on\s+)?pole\b", t):
        quali = 1
    if re.search(r"\b(?:from|starting on|starts on|start on|starting from|starts from)\s+pole\b", t) or \
            re.search(r"\bpole[- ]sitter\b", t):
        grid = 1
    m = re.search(rf"\b(?:start(?:s|ing)?|line[sd]? up|grid(?: position| slot)?|from)\s+(?:from\s+|in\s+|at\s+|on\s+)?(?:the\s+)?(?:grid\s+)?{POS_TOKEN}\b", t)
    if m:
        grid = _num(m.group(1)) or grid
    m = re.search(rf"\bqualif(?:ied|ies|ying)\s+(?:in\s+|at\s+|as\s+)?(?:the\s+)?{POS_TOKEN}\b", t)
    if m:
        quali = _num(m.group(1)) or quali
    if grid is None and quali is not None and not re.search(r"grid|start", t):
        grid = quali                                  # no penalty mentioned: starts where qualified
    if grid is not None and not (1 <= grid <= 30):
        grid = None
    if quali is not None and not (1 <= quali <= 30):
        quali = None
    return grid, quali, pit_lane


# ------------------------------------------------------------------ main extractor
def _ngrams(tokens, max_n=5):
    for n in range(max_n, 0, -1):
        for i in range(len(tokens) - n + 1):
            yield i, n, " ".join(tokens[i:i + n])


VOCAB_GUARD = set("""who what which when where how many much did does do the a an in at of for and or vs versus
than more most less fewest best worst win wins won winner winners podium podiums points point score scored race races
season seasons grand prix gp pole poles position positions grid fastest stop stops pit team teams driver drivers
constructor constructors reliable reliability finish finished finishing average avg career total circuit track
held hosted qualifying qualified retire retired retirements lap laps place places gained gain gains between before
after since predict prediction chance chances will would could about compare comparison ahead often teammate
teammates championship leader leading change changed changes born nationality debut first last rookie which
was were is are has have had get got take took there their his her him he she they them it this that with from
start starting started starts what's whats tell me show give list per each every year years time times number""".split())


def extract(raw: str) -> Extraction:
    tb = _tables()
    ex = Extraction()
    text = norm(raw)
    tokens = text.split()
    raw_tokens = re.findall(r"[A-Za-zÀ-ÿ'\-]+", raw)
    capitalised = {norm(t) for t in raw_tokens[1:] if t[:1].isupper()}   # first word is capitalised anyway
    used = [False] * len(tokens)
    spans = []                                     # (start, length, entity type) for masking

    ex.season, ex.year_from, ex.year_to = extract_time(raw)
    ex.grid, ex.quali, ex.pit_lane = extract_positions(raw)
    m = re.search(r"\btop\s+(\d{1,2}|three|five|ten)\b", raw.lower())
    if m:
        ex.limit = _num(m.group(1))
    ex.pronoun = bool(PRONOUN_RE.search(text))
    ex.team_pronoun = bool(TEAM_PRONOUN_RE.search(text))

    def take(i, n, kind="ENTITY"):
        if any(used[i:i + n]):
            return False
        for k in range(i, i + n):
            used[k] = True
        spans.append((i, n, kind))
        return True

    driver_hits = []    # (position, mention text, candidate ids, kind)
    race_hits = []
    # pass 1: full driver names
    for i, n, gram in _ngrams(tokens):
        if n >= 2 and gram in tb["full"] and take(i, n, "DRIVER"):
            driver_hits.append((i, gram, tb["full"][gram], "full name"))
    # pass 2: GP names followed by "grand prix"/"gp"
    for i, n, gram in _ngrams(tokens, 4):
        if gram in tb["race_alias"]:
            nxt = tokens[i + n:i + n + 2]
            if nxt[:2] == ["grand", "prix"] and take(i, n + 2, "RACE"):
                race_hits.append((i, tb["race_alias"][gram]))
            elif nxt[:1] == ["gp"] and take(i, n + 1, "RACE"):
                race_hits.append((i, tb["race_alias"][gram]))
    # pass 2b: multi-word circuit names first ("Red Bull Ring" is a circuit, not the Red Bull team)
    for i, n, gram in _ngrams(tokens, 5):
        ids = tb["circ_alias"].get(gram)
        if n >= 2 and ids and take(i, n, "CIRCUIT"):
            if ex.circuit is None:
                ex.circuit = ids[0]
    # pass 3: constructors (before surnames, so "McLaren" is the team, not Bruce McLaren),
    # unless the message asks about a person ("When was Fittipaldi born?")
    person_context = bool(PERSON_CONTEXT_RE.search(text))
    team_hits = []
    for i, n, gram in _ngrams(tokens, 4):
        ids = tb["cons_alias"].get(gram) or (tb["cons_compact"].get(gram.replace(" ", "")) if n == 1 else None)
        after_for = i > 0 and tokens[i - 1] in ("for", "with", "joined", "join", "joining")
        if ids and person_context and gram in tb["surname"] and not after_for:
            continue                                  # "drove for McLaren": a name after "for" is still the team
        if ids and take(i, n, "TEAM"):
            team_hits.append((i, ids))
    # pass 4: circuits
    for i, n, gram in _ngrams(tokens, 5):
        ids = tb["circ_alias"].get(gram)
        if ids and take(i, n, "CIRCUIT"):
            if ex.circuit is None:
                ex.circuit = ids[0]
    # pass 5: standalone GP adjectives / countries ("the British race", "in Italy")
    for i, n, gram in _ngrams(tokens, 3):
        if gram in tb["race_alias"] and gram not in RACE_ALIAS_NEEDS_GP and len(gram) > 2 and take(i, n, "RACE"):
            race_hits.append((i, tb["race_alias"][gram]))
    # pass 6: nicknames, surnames (single or multi-word), codes
    for i, n, gram in _ngrams(tokens, 3):
        if gram in tb["nick"] and take(i, n, "DRIVER"):
            driver_hits.append((i, gram, tb["nick"][gram], "nickname"))
            continue
        if gram in tb["surname"]:
            if n == 1 and (gram in COMMON_WORD_SURNAMES or gram in VOCAB_GUARD) and gram not in capitalised:
                continue
            if take(i, n, "DRIVER"):
                driver_hits.append((i, gram, tb["surname"][gram], "surname"))
    for tok in re.findall(r"\b[A-Z]{3}\b", raw):
        ids = tb["codes"].get(tok)
        if ids and norm(tok) in tokens:
            i = tokens.index(norm(tok))
            if take(i, 1, "DRIVER"):
                driver_hits.append((i, tok, ids, "driver code"))
    # pass 7: fuzzy surname match for typos ("verstapen", "raikonen")
    surnames = [s for s in tb["surname"] if len(s) >= 5]
    for i, tok in enumerate(tokens):
        if used[i] or len(tok) < 6 or tok in VOCAB_GUARD or tok.isdigit():
            continue
        close = difflib.get_close_matches(tok, surnames, n=1, cutoff=0.86)
        if close and close[0][0] == tok[0] and take(i, 1, "DRIVER"):
            driver_hits.append((i, tok, tb["surname"][close[0]], f"spelling '{tok}' -> '{close[0]}'"))

    # ---- masked text (entities -> type placeholders, years -> YEAR) for the embedding classifier
    out, k = [], 0
    starts = {i: (n, kind) for i, n, kind in spans}
    while k < len(tokens):
        if k in starts:
            n, kind = starts[k]
            out.append(kind)
            k += n
        else:
            tok = tokens[k]
            out.append("YEAR" if re.fullmatch(YEAR_RE, tok) else "DRIVER" if tok in ("he", "his", "him", "she", "her") else tok)
            k += 1
    ex.masked = " ".join(out)

    # ---- constructors (first and second named): choose by time context, else most recent
    picked = []
    for _, ids in sorted(team_hits):
        c = _pick_by_time(ids, tb["cons"], ex)
        if c not in picked:
            picked.append(c)
    ex.constructors = picked
    if picked:
        ex.constructor_candidates = sorted(team_hits)[0][1]
        ex.constructor = picked[0]
    if len(picked) > 1:
        ex.constructor2 = picked[1]

    # ---- country (only used when no single circuit is named: "Which circuits are in Italy?")
    for _, _, gram in _ngrams(tokens, 3):
        if gram in tb["countries"]:
            ex.country = tb["countries"][gram]
            break

    # ---- races
    for _, names in sorted(race_hits):
        for nm in names:
            if nm not in ex.race_names:
                ex.race_names.append(nm)

    # ---- drivers: de-duplicate, then resolve ambiguity
    seen = set()
    for _, mention, ids, kind in sorted(driver_hits):
        key = tuple(sorted(ids))
        if key in seen:
            continue
        seen.add(key)
        dm = DriverMention(text=mention, candidates=list(ids))
        _resolve_driver(dm, tb["drivers"], ex, kind)
        ex.drivers.append(dm)
    narrow_by_other_drivers(ex)
    return ex


def narrow_by_other_drivers(ex: Extraction, other_ids: list[int] | None = None, why: str = "the other driver named"):
    """In a comparison, a namesake must have raced in the same seasons as the other driver(s)."""
    drivers = _tables()["drivers"]
    ids = [d.resolved for d in ex.drivers if d.resolved is not None] + list(other_ids or [])
    resolved_years = [set(drivers[i]["years"]) for i in ids]
    for dm in ex.drivers:
        if dm.resolved is None and len(dm.candidates) > 1 and resolved_years:
            overlap = [c for c in dm.candidates if all(set(drivers[c]["years"]) & ys for ys in resolved_years)]
            if len(overlap) == 1:
                dm.resolved = overlap[0]
                dm.note = (f"'{dm.text}' matched {len(dm.candidates)} drivers; only {driver_name(overlap[0])} "
                           f"raced in the same seasons as {why}")


def resolve_with_context(ex: Extraction, season=None, year_from=None, year_to=None, other_ids=None, why="the cached driver"):
    """Second chance for ambiguous names, using the session context (cached seasons / cached driver),
    e.g. 'And Verstappen?' after a 2021 question means Max, not Jos."""
    if not ex.ambiguous_drivers:
        return ex
    if season or year_from or year_to:
        tmp = Extraction(season=season, year_from=year_from, year_to=year_to)
        for dm in ex.ambiguous_drivers:
            _resolve_driver(dm, _tables()["drivers"], tmp, "surname")
            if dm.resolved is not None:
                dm.note = dm.note.replace("the requested period", "the seasons of the previous question")
    if other_ids:
        narrow_by_other_drivers(ex, other_ids, why)
    return ex


def _active(rec, ex: Extraction) -> bool:
    lo = ex.season or ex.year_from
    hi = ex.season or ex.year_to
    if lo is None and hi is None:
        return True
    a, b = rec.get("first_year"), rec.get("last_year")
    if a is None:
        return False
    return (hi is None or a <= hi) and (lo is None or b >= lo)


def _pick_by_time(ids, table, ex):
    if len(ids) == 1:
        return ids[0]
    active = [i for i in ids if _active(table[i], ex)] or ids
    return max(active, key=lambda i: (table[i].get("last_year") or 0, table[i].get("entries") or 0))


def _resolve_driver(dm: DriverMention, drivers: dict, ex: Extraction, kind: str):
    cands = [c for c in dm.candidates if drivers[c]["entries"] > 0] or dm.candidates
    if len(cands) == 1:
        dm.resolved = cands[0]
        dm.note = kind if kind != "full name" else ""
        dm.candidates = cands
        return
    # 1) the time scope of the question narrows the namesakes
    lo, hi = ex.season or ex.year_from, ex.season or ex.year_to
    if lo or hi:
        active = []
        for c in cands:
            yrs = drivers[c]["years"]
            if any((lo is None or y >= lo) and (hi is None or y <= hi) for y in yrs):
                active.append(c)
        if len(active) == 1:
            dm.resolved, dm.candidates = active[0], cands
            dm.note = f"'{dm.text}' matched {len(cands)} drivers; only {driver_name(active[0])} raced in the requested period"
            return
        if active:
            cands = active
    # 2) a namesake with very few entries (<20 and <10% of the most active one) is negligible
    top = max(cands, key=lambda c: drivers[c]["entries"])
    others = [c for c in cands if c != top]
    if all(drivers[c]["entries"] < 20 and drivers[c]["entries"] * 10 < drivers[top]["entries"] for c in others):
        dm.resolved, dm.candidates = top, cands
        dm.note = (f"'{dm.text}' also matches " + ", ".join(f"{driver_name(c)} ({drivers[c]['entries']} entries)" for c in others)
                   + f"; using {driver_name(top)} ({drivers[top]['entries']} entries)")
        return
    dm.candidates = sorted(cands, key=lambda c: -(drivers[c]["last_year"] or 0))
    dm.resolved = None


def describe_driver(did: int) -> str:
    d = _tables()["drivers"][did]
    span = f"{d['first_year']}–{d['last_year']}" if d["first_year"] else "no race entries"
    return f"{d['forename']} {d['surname']} ({span})"


def resolve_reply_to_driver(raw: str, candidates: list[int]) -> int | None:
    """Interpret the user's answer to 'which driver did you mean?'."""
    text = norm(raw)
    m = re.search(r"\b(1|2|3|4|first|second|third|fourth|the first|the second|the third)\b", text)
    for c in candidates:
        d = _tables()["drivers"][c]
        if norm(d["forename"]) in text.split() or norm(f"{d['forename']} {d['surname']}") in text:
            return c
        if d.get("code") and d["code"].lower() in text.split():
            return c
    for c in candidates:
        d = _tables()["drivers"][c]
        if d["first_year"] and (str(d["first_year"]) in text or str(d["last_year"]) in text):
            return c
    if m:
        idx = _num(m.group(1).replace("the ", ""))
        if idx and 1 <= idx <= len(candidates):
            return candidates[idx - 1]
    return None


def find_races(race_names: list[str], season: int | None, circuit: int | None) -> list[dict]:
    races = _tables()["races"]
    out = []
    if race_names:
        out = [r for r in races if r["name"] in race_names and (season is None or r["year"] == season)]
    if not out and circuit is not None:
        out = [r for r in races if r["circuit_id"] == circuit and (season is None or r["year"] == season)]
    return out
