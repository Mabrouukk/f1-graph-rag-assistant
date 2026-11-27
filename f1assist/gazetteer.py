"""Entity dictionary (gazetteer) read from the knowledge graph itself.

Drivers, constructors, circuits and races are loaded once from Neo4j, so entity extraction
can only produce ids that exist in the graph. The result is cached in models/gazetteer.json
(regenerated with `python -m f1assist.gazetteer`).
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from functools import lru_cache

from .config import MODELS_DIR

CACHE = os.path.join(MODELS_DIR, "gazetteer.json")


def norm(text: str) -> str:
    """lower-case, strip accents, keep letters/digits/spaces."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().replace("’", "'").replace("`", "'")
    text = re.sub(r"(\w)'s\b", r"\1", text)            # possessive: "ferrari's" -> "ferrari"
    text = re.sub(r"(\w)s'(\s|$)", r"\1s\2", text)     # plural possessive: "drivers'" -> "drivers"
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def compact(text: str) -> str:
    return norm(text).replace(" ", "").replace("'", "")


# ---- hand-written aliases (compact or spaced forms are both accepted) -------------------
CONSTRUCTOR_ALIASES = {
    "red_bull": ["redbull", "red bull", "red bull racing", "rbr", "oracle red bull", "red bull honda"],
    "mercedes": ["mercedes", "mercedes amg", "mercedesamg", "merc", "silver arrows", "mercedes amg petronas", "amg"],
    "ferrari": ["ferrari", "scuderia ferrari", "scuderia", "the scuderia"],
    "mclaren": ["mclaren", "mclaren mercedes", "papaya"],
    "williams": ["williams", "williams racing"],
    "aston_martin": ["aston martin", "astonmartin", "aston", "amr"],
    "alpine": ["alpine", "alpine f1", "bwt alpine"],
    "haas": ["haas", "haas f1", "haas f1 team"],
    "rb": ["rb f1 team", "visa cash app rb", "vcarb", "racing bulls", "visa rb"],
    "alphatauri": ["alphatauri", "alpha tauri", "scuderia alphatauri"],
    "toro_rosso": ["toro rosso", "tororosso", "str", "scuderia toro rosso"],
    "alfa": ["alfa romeo", "alfaromeo", "alfa"],
    "sauber": ["sauber", "kick sauber", "stake"],
    "racing_point": ["racing point", "racingpoint"],
    "force_india": ["force india", "forceindia"],
    "renault": ["renault"],
    "lotus_f1": ["lotus f1", "lotus f1 team"],
    "brawn": ["brawn", "brawn gp"],
    "bmw_sauber": ["bmw sauber", "bmw"],
    "toyota": ["toyota"],
    "honda": ["honda"],
    "jordan": ["jordan"],
    "benetton": ["benetton"],
    "minardi": ["minardi"],
    "jaguar": ["jaguar"],
    "bar": ["bar", "british american racing", "bar honda"],
    "tyrrell": ["tyrrell"],
    "brabham": ["brabham"],
    "manor": ["manor", "manor marussia"],
    "marussia": ["marussia"],
    "caterham": ["caterham"],
    "hrt": ["hrt", "hispania"],
    "virgin": ["virgin"],
    "super_aguri": ["super aguri"],
    "lotus_racing": ["lotus racing"],
    "team_lotus": ["team lotus"],
}

CIRCUIT_ALIASES = {
    "silverstone": ["silverstone"], "monza": ["monza"], "monaco": ["monaco", "monte carlo", "montecarlo"],
    "spa": ["spa", "spa francorchamps", "francorchamps"], "suzuka": ["suzuka"],
    "interlagos": ["interlagos", "sao paulo"], "americas": ["cota", "circuit of the americas", "austin"],
    "red_bull_ring": ["red bull ring", "spielberg", "a1 ring", "osterreichring"],
    "hungaroring": ["hungaroring", "budapest"], "marina_bay": ["marina bay", "singapore street circuit"],
    "yas_marina": ["yas marina", "yas island"], "albert_park": ["albert park", "melbourne"],
    "villeneuve": ["circuit gilles villeneuve", "montreal"], "catalunya": ["catalunya", "barcelona", "montmelo"],
    "imola": ["imola"], "zandvoort": ["zandvoort"], "baku": ["baku"], "jeddah": ["jeddah"], "losail": ["losail", "lusail"],
    "miami": ["miami international autodrome", "miami"], "vegas": ["las vegas strip", "las vegas"],
    "rodriguez": ["hermanos rodriguez", "mexico city"], "bahrain": ["sakhir", "bahrain international circuit"],
    "shanghai": ["shanghai"], "sepang": ["sepang", "kuala lumpur"], "istanbul": ["istanbul park", "istanbul"],
    "sochi": ["sochi"], "portimao": ["portimao", "algarve"], "mugello": ["mugello"],
    "nurburgring": ["nurburgring"], "hockenheimring": ["hockenheim", "hockenheimring"],
    "magny_cours": ["magny cours"], "ricard": ["paul ricard", "le castellet"], "valencia": ["valencia"],
    "indianapolis": ["indianapolis"], "fuji": ["fuji"], "yeongam": ["yeongam"], "buddh": ["buddh"],
    "adelaide": ["adelaide"], "estoril": ["estoril"], "jerez": ["jerez"], "kyalami": ["kyalami"],
}

# GP names: adjective form used in the graph -> extra spellings people use
RACE_ALIASES = {
    "British Grand Prix": ["britain", "british", "uk"], "Italian Grand Prix": ["italy", "italian"],
    "German Grand Prix": ["germany", "german"], "Spanish Grand Prix": ["spain", "spanish"],
    "French Grand Prix": ["france", "french"], "Belgian Grand Prix": ["belgium", "belgian"],
    "Hungarian Grand Prix": ["hungary", "hungarian"], "Austrian Grand Prix": ["austria", "austrian"],
    "Dutch Grand Prix": ["dutch", "netherlands", "holland"], "Japanese Grand Prix": ["japan", "japanese"],
    "Chinese Grand Prix": ["china", "chinese"], "Brazilian Grand Prix": ["brazil", "brazilian"],
    "São Paulo Grand Prix": ["sao paulo", "são paulo"], "Mexican Grand Prix": ["mexican"],
    "Mexico City Grand Prix": ["mexico city", "mexico"], "Canadian Grand Prix": ["canada", "canadian"],
    "Australian Grand Prix": ["australia", "australian"], "Monaco Grand Prix": ["monaco"],
    "United States Grand Prix": ["united states", "us", "usa", "american", "austin", "cota"],
    "Abu Dhabi Grand Prix": ["abu dhabi"], "Bahrain Grand Prix": ["bahrain"], "Qatar Grand Prix": ["qatar"],
    "Saudi Arabian Grand Prix": ["saudi", "saudi arabia", "saudi arabian", "jeddah"],
    "Azerbaijan Grand Prix": ["azerbaijan", "baku"], "Singapore Grand Prix": ["singapore"],
    "Miami Grand Prix": ["miami"], "Las Vegas Grand Prix": ["las vegas", "vegas"],
    "Emilia Romagna Grand Prix": ["emilia romagna", "imola"], "Russian Grand Prix": ["russia", "russian", "sochi"],
    "Turkish Grand Prix": ["turkey", "turkish"], "Portuguese Grand Prix": ["portugal", "portuguese"],
    "Malaysian Grand Prix": ["malaysia", "malaysian"], "Korean Grand Prix": ["korea", "korean"],
    "Indian Grand Prix": ["india", "indian"], "European Grand Prix": ["european", "europe"],
    "Styrian Grand Prix": ["styria", "styrian"], "Tuscan Grand Prix": ["tuscany", "tuscan", "mugello"],
    "Eifel Grand Prix": ["eifel"], "Sakhir Grand Prix": ["sakhir"], "70th Anniversary Grand Prix": ["70th anniversary"],
    "San Marino Grand Prix": ["san marino"], "Pacific Grand Prix": ["pacific"], "Luxembourg Grand Prix": ["luxembourg"],
    "South African Grand Prix": ["south africa", "south african"], "Argentine Grand Prix": ["argentina", "argentine"],
    "Swedish Grand Prix": ["sweden", "swedish"], "Swiss Grand Prix": ["switzerland", "swiss"],
    "Detroit Grand Prix": ["detroit"], "Dallas Grand Prix": ["dallas"], "Moroccan Grand Prix": ["morocco", "moroccan"],
    "Caesars Palace Grand Prix": ["caesars palace"], "United States Grand Prix West": ["us west", "long beach"],
    "Pescara Grand Prix": ["pescara"],
}

# first names / nicknames that unambiguously mean one modern driver
DRIVER_NICKNAMES = {
    "lando": "norris", "checo": "perez", "kimi": "raikkonen", "seb": "vettel", "lewis": "hamilton",
    "fernando": "alonso", "charles": "leclerc", "oscar": "piastri", "valtteri": "bottas", "max": "max_verstappen",
    "carlos": "sainz", "danny ric": "ricciardo", "yuki": "tsunoda", "nando": "alonso", "kmag": "kevin_magnussen",
    "hulk": "hulkenberg", "mick": "mick_schumacher", "nico rosberg": "rosberg", "schumi": "michael_schumacher",
}

# surnames that are also common English words: only matched when capitalised in the message
COMMON_WORD_SURNAMES = {"will", "love", "hunt", "bell", "brown", "rose", "hill", "long", "may", "miles", "ward",
                        "field", "young", "bird", "king", "white", "black", "green", "wood", "march", "may", "price",
                        "moss", "walker", "taylor", "james", "allen", "parsons", "fry", "rush", "ruby", "case",
                        "law", "power", "gale", "lee", "best", "crook", "force", "speed", "small", "smith",
                        "stewart", "hart", "lane", "joy", "rest", "start", "most", "more", "points",}


def _load_from_kg():
    from .kg import get_kg
    kg = get_kg()
    drivers = kg.run("""
        MATCH (d:Driver)
        OPTIONAL MATCH (d)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)
        RETURN d.driverId AS id, d.driverRef AS ref, d.forename AS forename, d.surname AS surname, d.code AS code,
               count(res) AS entries, min(r.year) AS first_year, max(r.year) AS last_year,
               collect(DISTINCT r.year) AS years
    """)
    constructors = kg.run("""
        MATCH (c:Constructor)
        OPTIONAL MATCH (c)<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(r:Race)
        RETURN c.constructorId AS id, c.constructorRef AS ref, c.constructor_name AS name,
               count(res) AS entries, min(r.year) AS first_year, max(r.year) AS last_year
    """)
    circuits = kg.run("""
        MATCH (c:Circuit)
        RETURN c.circuitId AS id, c.circuitRef AS ref, c.circuit_name AS name, c.circuit_loc AS location,
               c.circuit_country AS country
    """)
    races = kg.run("""
        MATCH (r:Race)-[:AT_CIRCUIT]->(c:Circuit)
        RETURN r.raceId AS id, r.name AS name, r.year AS year, r.round AS round, r.date AS date, c.circuitId AS circuit_id
        ORDER BY r.year, r.round
    """)
    for d in drivers:
        d["years"] = sorted(y for y in d["years"] if y is not None)
    return {"drivers": drivers, "constructors": constructors, "circuits": circuits, "races": races}


@lru_cache(maxsize=1)
def gazetteer() -> dict:
    if os.path.exists(CACHE):
        return json.load(open(CACHE, encoding="utf-8"))
    data = _load_from_kg()
    os.makedirs(MODELS_DIR, exist_ok=True)
    json.dump(data, open(CACHE, "w", encoding="utf-8"))
    return data


if __name__ == "__main__":
    data = _load_from_kg()
    json.dump(data, open(CACHE, "w", encoding="utf-8"))
    print({k: len(v) for k, v in data.items()}, "->", CACHE)
