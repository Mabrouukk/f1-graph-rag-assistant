import csv
import os
from datetime import date

from neo4j import GraphDatabase

FOLDER = os.path.dirname(os.path.abspath(__file__))


def read_config():
    config = {}
    with open(os.path.join(FOLDER, "config.txt"), encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if "=" in line:
                key, value = line.split("=", 1)
                config[key.strip().upper()] = value.strip()
    return config


def clean(value):
    if value is None:
        return None
    value = value.strip()
    if value == "" or value == "\\N":
        return None
    return value


def to_int(value):
    value = clean(value)
    return int(value) if value is not None else None


def to_float(value):
    value = clean(value)
    return float(value) if value is not None else None


def to_str(value):
    return clean(value)


def to_date(value):
    value = clean(value)
    return date.fromisoformat(value) if value is not None else None


def read_csv(filename):
    with open(os.path.join(FOLDER, filename), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def make_props(row, fields):
    props = {}
    for name, column, convert in fields:
        value = convert(row[column])
        if value is not None:
            props[name] = value
    return props


DRIVER_FIELDS = [
    ("driverId", "driverId", to_int),
    ("driverRef", "driverRef", to_str),
    ("number", "number", to_int),
    ("code", "code", to_str),
    ("forename", "forename", to_str),
    ("surname", "surname", to_str),
    ("dob", "dob", to_date),
    ("nationality", "nationality", to_str),
]

CONSTRUCTOR_FIELDS = [
    ("constructorId", "constructorId", to_int),
    ("constructorRef", "constructorRef", to_str),
    ("constructor_name", "name", to_str),
    ("constructor_nationality", "nationality", to_str),
]

CIRCUIT_FIELDS = [
    ("circuitId", "circuitId", to_int),
    ("circuitRef", "circuitRef", to_str),
    ("circuit_name", "name", to_str),
    ("circuit_loc", "location", to_str),
    ("circuit_country", "country", to_str),
    ("lat", "lat", to_float),
    ("lng", "lng", to_float),
    ("alt", "alt", to_int),
]

SEASON_FIELDS = [
    ("year", "year", to_int),
]

STATUS_FIELDS = [
    ("statusId", "statusId", to_int),
    ("status", "status", to_str),
]

RACE_FIELDS = [
    ("raceId", "raceId", to_int),
    ("year", "year", to_int),
    ("round", "round", to_int),
    ("name", "name", to_str),
    ("date", "date", to_date),
    ("time", "time", to_str),
]

RESULT_FIELDS = [
    ("resultId", "resultId", to_int),
    ("number", "number", to_int),
    ("grid", "grid", to_int),
    ("position", "position", to_int),
    ("positionText", "positionText", to_str),
    ("positionOrder", "positionOrder", to_int),
    ("points", "points", to_float),
    ("laps", "laps", to_int),
    ("time", "time", to_str),
    ("milliseconds", "milliseconds", to_int),
    ("fastestLap", "fastestLap", to_int),
    ("rank", "rank", to_int),
    ("fastestLapTime", "fastestLapTime", to_str),
    ("fastestLapSpeed", "fastestLapSpeed", to_float),
]

QUALIFYING_FIELDS = [
    ("qualifyId", "qualifyId", to_int),
    ("number", "number", to_int),
    ("position", "position", to_int),
    ("q1", "q1", to_str),
    ("q2", "q2", to_str),
    ("q3", "q3", to_str),
]

PITSTOP_FIELDS = [
    ("stop", "stop", to_int),
    ("lap", "lap", to_int),
    ("time", "time", to_str),
    ("duration", "duration", to_str),
    ("milliseconds", "milliseconds", to_int),
]


def run_in_batches(session, query, rows, batch_size=1000):
    for i in range(0, len(rows), batch_size):
        session.run(query, rows=rows[i:i + batch_size]).consume()


def create_constraints(session):
    keys = [
        ("Driver", "driverId"),
        ("Constructor", "constructorId"),
        ("Circuit", "circuitId"),
        ("Season", "year"),
        ("Status", "statusId"),
        ("Race", "raceId"),
        ("Result", "resultId"),
        ("Qualifying", "qualifyId"),
        ("PitStop", "eventId"),
    ]
    for label, key in keys:
        session.run(
            f"CREATE CONSTRAINT {label.lower()}_{key} IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.{key} IS UNIQUE"
        ).consume()
    session.run("CALL db.awaitIndexes()").consume()


def load_drivers(session):
    rows = [make_props(r, DRIVER_FIELDS) for r in read_csv("drivers.csv")]
    run_in_batches(session, """
        UNWIND $rows AS row
        MERGE (d:Driver {driverId: row.driverId})
        SET d += row
    """, rows)
    print("Drivers:", len(rows))


def load_constructors(session):
    rows = [make_props(r, CONSTRUCTOR_FIELDS) for r in read_csv("constructors.csv")]
    run_in_batches(session, """
        UNWIND $rows AS row
        MERGE (c:Constructor {constructorId: row.constructorId})
        SET c += row
    """, rows)
    print("Constructors:", len(rows))


def load_circuits(session):
    rows = [make_props(r, CIRCUIT_FIELDS) for r in read_csv("circuits.csv")]
    run_in_batches(session, """
        UNWIND $rows AS row
        MERGE (c:Circuit {circuitId: row.circuitId})
        SET c += row
    """, rows)
    print("Circuits:", len(rows))


def load_seasons(session):
    rows = [make_props(r, SEASON_FIELDS) for r in read_csv("seasons.csv")]
    run_in_batches(session, """
        UNWIND $rows AS row
        MERGE (s:Season {year: row.year})
    """, rows)
    print("Seasons:", len(rows))


def load_status(session):
    rows = [make_props(r, STATUS_FIELDS) for r in read_csv("status.csv")]
    run_in_batches(session, """
        UNWIND $rows AS row
        MERGE (s:Status {statusId: row.statusId})
        SET s += row
    """, rows)
    print("Status:", len(rows))


def load_races(session):
    rows = []
    for r in read_csv("races.csv"):
        rows.append({
            "circuitId": to_int(r["circuitId"]),
            "props": make_props(r, RACE_FIELDS),
        })
    run_in_batches(session, """
        UNWIND $rows AS row
        MATCH (c:Circuit {circuitId: row.circuitId})
        MATCH (s:Season {year: row.props.year})
        MERGE (r:Race {raceId: row.props.raceId})
        SET r += row.props
        MERGE (r)-[:AT_CIRCUIT]->(c)
        MERGE (r)-[:IN_SEASON]->(s)
    """, rows)
    print("Races:", len(rows))


def load_results(session):
    rows = []
    for r in read_csv("results.csv"):
        rows.append({
            "raceId": to_int(r["raceId"]),
            "driverId": to_int(r["driverId"]),
            "constructorId": to_int(r["constructorId"]),
            "statusId": to_int(r["statusId"]),
            "props": make_props(r, RESULT_FIELDS),
        })
    run_in_batches(session, """
        UNWIND $rows AS row
        MATCH (r:Race {raceId: row.raceId})
        MATCH (d:Driver {driverId: row.driverId})
        MATCH (c:Constructor {constructorId: row.constructorId})
        MATCH (s:Status {statusId: row.statusId})
        MERGE (res:Result {resultId: row.props.resultId})
        SET res += row.props
        MERGE (res)-[:FOR_RACE]->(r)
        MERGE (res)-[:BY_DRIVER]->(d)
        MERGE (res)-[:FOR_CONSTRUCTOR]->(c)
        MERGE (res)-[:HAS_STATUS]->(s)
    """, rows)
    print("Results:", len(rows))


def load_qualifying(session):
    rows = []
    for r in read_csv("qualifying.csv"):
        rows.append({
            "raceId": to_int(r["raceId"]),
            "driverId": to_int(r["driverId"]),
            "constructorId": to_int(r["constructorId"]),
            "props": make_props(r, QUALIFYING_FIELDS),
        })
    run_in_batches(session, """
        UNWIND $rows AS row
        MATCH (r:Race {raceId: row.raceId})
        MATCH (d:Driver {driverId: row.driverId})
        MATCH (c:Constructor {constructorId: row.constructorId})
        MERGE (q:Qualifying {qualifyId: row.props.qualifyId})
        SET q += row.props
        MERGE (q)-[:FOR_RACE]->(r)
        MERGE (q)-[:BY_DRIVER]->(d)
        MERGE (q)-[:FOR_CONSTRUCTOR]->(c)
    """, rows)
    print("Qualifying:", len(rows))


def load_pit_stops(session):
    rows = []
    for r in read_csv("pit_stops.csv"):
        props = make_props(r, PITSTOP_FIELDS)
        props["eventId"] = f"{to_int(r['raceId'])}:{to_int(r['driverId'])}:{to_int(r['stop'])}"
        rows.append({
            "raceId": to_int(r["raceId"]),
            "driverId": to_int(r["driverId"]),
            "props": props,
        })
    run_in_batches(session, """
        UNWIND $rows AS row
        MATCH (r:Race {raceId: row.raceId})
        MATCH (d:Driver {driverId: row.driverId})
        MERGE (p:PitStop {eventId: row.props.eventId})
        SET p += row.props
        MERGE (p)-[:FOR_RACE]->(r)
        MERGE (p)-[:BY_DRIVER]->(d)
    """, rows)
    print("Pit stops:", len(rows))


def main():
    config = read_config()
    driver = GraphDatabase.driver(config["URI"], auth=(config["USERNAME"], config["PASSWORD"]))

    database = config.get("DATABASE") or None

    with driver.session(database=database) as session:
        create_constraints(session)

        load_drivers(session)
        load_constructors(session)
        load_circuits(session)
        load_seasons(session)
        load_status(session)
        load_races(session)

        load_results(session)
        load_qualifying(session)
        load_pit_stops(session)

        nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
        rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
        print("Nodes:", nodes, "Relationships:", rels)

    driver.close()


if __name__ == "__main__":
    main()
