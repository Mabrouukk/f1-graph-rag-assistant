"""Graph retrieval layer: a library of deterministic, parameterised Cypher templates.

Rules followed by every template
* The language model never writes Cypher. User text is never concatenated into a query:
  the extracted entity ids are passed as query parameters.
* Milestone 2 schema and directions are respected:
  (Result)-[:FOR_RACE]->(Race)-[:IN_SEASON]->(Season), (Race)-[:AT_CIRCUIT]->(Circuit),
  (Result)-[:BY_DRIVER]->(Driver), (Result)-[:FOR_CONSTRUCTOR]->(Constructor), (Result)-[:HAS_STATUS]->(Status),
  (Qualifying)-[:FOR_RACE|BY_DRIVER|FOR_CONSTRUCTOR]->(...), (PitStop)-[:FOR_RACE|BY_DRIVER]->(...).
* Columns are named; every template ends with LIMIT or an aggregation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

CLASSIFIED = "(st.status = 'Finished' OR st.status STARTS WITH '+')"
YEARS = "($year_from IS NULL OR s.year >= $year_from) AND ($year_to IS NULL OR s.year <= $year_to)"


@dataclass(frozen=True)
class Template:
    name: str
    intent: str
    description: str
    cypher: str
    required: tuple = ()
    graph: str | None = None          # key column used to draw the retrieved subgraph (None = value answer)
    scope: str = ""
    hops: int = 1


T: dict[str, Template] = {}


def _t(**kw):
    if "LIMIT" not in kw["cypher"].strip().splitlines()[-1]:
        kw["cypher"] = kw["cypher"].rstrip() + "\nLIMIT 1"        # single-row aggregation: make the bound explicit
    t = Template(**kw)
    T[t.name] = t
    return t


# ================================================================ driver performance
_t(name="driver_stats", intent="driver_performance", hops=3, required=("driver_id",),
   description="Aggregate record of one driver, optionally filtered by seasons, circuit and constructor.",
   scope="Counts every race entry in the Results table (race classification only; sprint races are not in the graph). "
         "Points are race points as recorded (they include fastest-lap bonus points, exclude sprint points and penalties applied later). "
         "A podium = classified 1st-3rd; average finish uses the official finishing order (positionOrder), retirements included.",
   cypher=f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)
MATCH (r)-[:AT_CIRCUIT]->(ci:Circuit)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (res)-[:HAS_STATUS]->(st:Status)
WHERE {YEARS}
  AND ($circuit_id IS NULL OR ci.circuitId = $circuit_id)
  AND ($constructor_id IS NULL OR c.constructorId = $constructor_id)
  AND ($race_name IS NULL OR r.name = $race_name)
WITH d, count(DISTINCT r) AS races, min(s.year) AS first_season, max(s.year) AS last_season,
     sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins,
     sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums,
     sum(coalesce(res.points, 0)) AS points,
     round(avg(res.positionOrder), 2) AS avg_finish_position,
     min(res.position) AS best_finish,
     sum(CASE WHEN {CLASSIFIED} THEN 0 ELSE 1 END) AS not_classified,
     sum(CASE WHEN res.grid = 1 THEN 1 ELSE 0 END) AS starts_from_pole
RETURN d.forename + ' ' + d.surname AS driver, races, wins, podiums, points, avg_finish_position, best_finish,
       not_classified AS dnfs, starts_from_pole, first_season, last_season""")

_t(name="driver_by_season", intent="driver_performance", hops=3, required=("driver_id",),
   description="One driver's record season by season.",
   scope="One row per season in the requested range; race results only (no sprints).",
   cypher=f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE {YEARS} AND ($constructor_id IS NULL OR c.constructorId = $constructor_id)
WITH s.year AS season, collect(DISTINCT c.constructor_name) AS teams, count(DISTINCT r) AS races,
     sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins,
     sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums, sum(coalesce(res.points, 0)) AS points
RETURN season, teams, races, wins, podiums, points ORDER BY season LIMIT 40""")

_t(name="driver_leaderboard", intent="driver_performance", hops=3,
   description="Drivers ranked by wins / podiums / points / races over a period, circuit or team.",
   scope="Ranks drivers by race results only (no sprints); ties keep the order of the secondary column.",
   cypher=f"""
MATCH (s:Season)<-[:IN_SEASON]-(r:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (r)-[:AT_CIRCUIT]->(ci:Circuit)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE {YEARS}
  AND ($circuit_id IS NULL OR ci.circuitId = $circuit_id)
  AND ($constructor_id IS NULL OR c.constructorId = $constructor_id)
  AND ($race_name IS NULL OR r.name = $race_name)
WITH d, count(DISTINCT r) AS races,
     sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins,
     sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums,
     sum(coalesce(res.points, 0)) AS points
WITH d, races, wins, podiums, points,
     CASE $metric WHEN 'podiums' THEN podiums WHEN 'points' THEN points WHEN 'races' THEN races ELSE wins END AS ranking_value
WHERE ranking_value > 0
RETURN d.forename + ' ' + d.surname AS driver, wins, podiums, points, races
ORDER BY ranking_value DESC, wins DESC, points DESC LIMIT $limit""")

# ================================================================ constructor performance
_t(name="constructor_stats", intent="constructor_performance", hops=3, required=("constructor_id",),
   description="Aggregate record and reliability of one constructor over a season / period.",
   scope="Every car entry of the team in the Results table. Reliability = share of entries classified at the finish "
         "(status 'Finished' or '+n Laps'); every retirement counts against it, crashes included. Points are race points "
         "summed from results (no sprints, no championship deductions such as McLaren 2007).",
   cypher=f"""
MATCH (c:Constructor {{constructorId: $constructor_id}})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)
MATCH (res)-[:HAS_STATUS]->(st:Status)
WHERE {YEARS}
WITH c, count(res) AS car_entries, count(DISTINCT r) AS races, min(s.year) AS first_season, max(s.year) AS last_season,
     sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins,
     sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums,
     sum(coalesce(res.points, 0)) AS points,
     sum(CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END) AS classified_finishes
RETURN c.constructor_name AS constructor, races, car_entries, wins, podiums, points, classified_finishes,
       car_entries - classified_finishes AS dnfs,
       round(toFloat(classified_finishes) / car_entries, 3) AS reliability, first_season, last_season""")

_t(name="constructor_leaderboard", intent="constructor_performance", hops=3,
   description="Constructors ranked by reliability / wins / points / podiums over a period.",
   scope="Reliability = classified finishes / car entries; teams with fewer than $min_entries entries in the period are excluded.",
   cypher=f"""
MATCH (s:Season)<-[:IN_SEASON]-(r:Race)<-[:FOR_RACE]-(res:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (res)-[:HAS_STATUS]->(st:Status)
WHERE {YEARS}
WITH c, count(res) AS car_entries,
     sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins,
     sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums,
     sum(coalesce(res.points, 0)) AS points,
     sum(CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END) AS classified_finishes
WHERE car_entries >= $min_entries
WITH c, car_entries, wins, podiums, points, classified_finishes,
     round(toFloat(classified_finishes) / car_entries, 3) AS reliability
RETURN c.constructor_name AS constructor, car_entries, classified_finishes, reliability, wins, podiums, points
ORDER BY CASE $metric WHEN 'reliability' THEN reliability WHEN 'points' THEN points WHEN 'podiums' THEN podiums ELSE wins END DESC,
         points DESC LIMIT $limit""")

_t(name="constructor_compare", intent="head_to_head", hops=3, required=("constructor_id", "constructor2_id"),
   description="Two constructors side by side over a season / period (points, wins, podiums, reliability).",
   scope="Every car entry of each team in the Results table; points are race points summed from results (no sprints, "
         "no championship deductions); reliability = classified finishes / car entries.",
   cypher=f"""
MATCH (c:Constructor)<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)
MATCH (res)-[:HAS_STATUS]->(st:Status)
WHERE c.constructorId IN [$constructor_id, $constructor2_id] AND {YEARS}
WITH c, count(res) AS car_entries, count(DISTINCT r) AS races,
     sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins,
     sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums,
     sum(coalesce(res.points, 0)) AS points,
     sum(CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END) AS classified_finishes
RETURN c.constructor_name AS constructor, races, car_entries, wins, podiums, points, classified_finishes,
       round(toFloat(classified_finishes) / car_entries, 3) AS reliability
ORDER BY points DESC LIMIT 2""")

# ================================================================ head to head
_t(name="head_to_head", intent="head_to_head", hops=4, required=("driver_id", "driver2_id"),
   description="Two drivers in the races they both entered (optionally only as teammates / at one team / in a period).",
   scope="Only races where BOTH drivers have a result. 'Ahead' compares the official finishing order (positionOrder), "
         "so a retirement counts as finishing behind. Teammate comparison = both in the same constructor's cars.",
   cypher=f"""
MATCH (a:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(ra:Result)-[:FOR_RACE]->(r:Race)<-[:FOR_RACE]-(rb:Result)-[:BY_DRIVER]->(b:Driver {{driverId: $driver2_id}})
MATCH (r)-[:IN_SEASON]->(s:Season)
MATCH (ra)-[:FOR_CONSTRUCTOR]->(ca:Constructor)
MATCH (rb)-[:FOR_CONSTRUCTOR]->(cb:Constructor)
WHERE {YEARS}
  AND ($constructor_id IS NULL OR (ca.constructorId = $constructor_id AND cb.constructorId = $constructor_id))
  AND (NOT $teammates_only OR ca = cb)
WITH a, b, count(DISTINCT r) AS shared_races, min(s.year) AS first_season, max(s.year) AS last_season,
     sum(CASE WHEN ra.positionOrder < rb.positionOrder THEN 1 ELSE 0 END) AS a_ahead,
     sum(CASE WHEN rb.positionOrder < ra.positionOrder THEN 1 ELSE 0 END) AS b_ahead,
     sum(coalesce(ra.points, 0)) AS a_points, sum(coalesce(rb.points, 0)) AS b_points,
     sum(CASE WHEN ra.position = 1 THEN 1 ELSE 0 END) AS a_wins, sum(CASE WHEN rb.position = 1 THEN 1 ELSE 0 END) AS b_wins,
     collect(DISTINCT ca.constructor_name) AS a_teams, collect(DISTINCT cb.constructor_name) AS b_teams
RETURN a.forename + ' ' + a.surname AS driver_a, b.forename + ' ' + b.surname AS driver_b, shared_races,
       a_ahead AS driver_a_finished_ahead, b_ahead AS driver_b_finished_ahead,
       a_points AS driver_a_points, b_points AS driver_b_points, a_wins AS driver_a_wins, b_wins AS driver_b_wins,
       a_teams AS driver_a_teams, b_teams AS driver_b_teams, first_season, last_season""")

# ================================================================ race facts
_t(name="race_results", intent="race_facts", hops=2, required=("race_id",), graph="result_id",
   description="Finishing order of one race (podium by default, top N on request).",
   scope="Official race classification of that Grand Prix (positionOrder); sprint races are not in the graph.",
   cypher="""
MATCH (r:Race {raceId: $race_id})<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
MATCH (res)-[:HAS_STATUS]->(st:Status)
MATCH (r)-[:AT_CIRCUIT]->(ci:Circuit)
RETURN r.year + ' ' + r.name AS race, r.date AS date, ci.circuit_name AS circuit, res.positionOrder AS finish_position,
       d.forename + ' ' + d.surname AS driver, c.constructor_name AS constructor, res.grid AS grid,
       res.points AS points, st.status AS status, res.resultId AS result_id
ORDER BY res.positionOrder LIMIT $limit""")

_t(name="race_fastest_lap", intent="race_facts", hops=2, required=("race_id",), graph="result_id",
   description="Fastest laps of one race (rank 1 = fastest lap of the race).",
   scope="Fastest-lap data exists in the graph only from 2004 onwards.",
   cypher="""
MATCH (r:Race {raceId: $race_id})<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE res.rank IS NOT NULL AND res.fastestLapTime IS NOT NULL
RETURN r.year + ' ' + r.name AS race, res.rank AS fastest_lap_rank, d.forename + ' ' + d.surname AS driver,
       c.constructor_name AS constructor, res.fastestLapTime AS fastest_lap_time, res.fastestLap AS on_lap,
       res.fastestLapSpeed AS speed_kmh, res.resultId AS result_id
ORDER BY res.rank LIMIT 3""")

_t(name="race_retirements", intent="race_facts", hops=2, required=("race_id",), graph="result_id",
   description="Drivers who were not classified at the finish of one race, with the recorded status.",
   scope="Not classified = any status other than 'Finished' or '+n Laps' (accidents, failures, disqualifications).",
   cypher=f"""
MATCH (r:Race {{raceId: $race_id}})<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (res)-[:HAS_STATUS]->(st:Status)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE NOT {CLASSIFIED}
RETURN r.year + ' ' + r.name AS race, d.forename + ' ' + d.surname AS driver, c.constructor_name AS constructor,
       st.status AS status, res.laps AS laps_completed, res.resultId AS result_id
ORDER BY res.laps DESC LIMIT 25""")

_t(name="race_info", intent="race_facts", hops=2, required=("race_id",), graph="race_id",
   description="Date, round, venue and winner of one race.",
   scope="Race metadata from the Race, Circuit and Season nodes; winner = classified P1.",
   cypher="""
MATCH (r:Race {raceId: $race_id})-[:AT_CIRCUIT]->(ci:Circuit)
MATCH (r)-[:IN_SEASON]->(s:Season)
OPTIONAL MATCH (r)<-[:FOR_RACE]-(w:Result {position: 1})-[:BY_DRIVER]->(wd:Driver)
RETURN r.name AS race, s.year AS season, r.round AS round, r.date AS date, r.time AS start_time_utc,
       ci.circuit_name AS circuit, ci.circuit_loc AS location, ci.circuit_country AS country,
       wd.forename + ' ' + wd.surname AS winner, r.raceId AS race_id
LIMIT 1""")

# ================================================================ circuit facts
_t(name="circuit_info", intent="circuit_facts", hops=2, required=("circuit_id",),
   description="Location of a circuit and the Grands Prix it hosted.",
   scope="Counts championship races held at the circuit in the graph (1950-2024), optionally within a period.",
   cypher=f"""
MATCH (ci:Circuit {{circuitId: $circuit_id}})<-[:AT_CIRCUIT]-(r:Race)-[:IN_SEASON]->(s:Season)
WHERE {YEARS}
WITH ci, count(r) AS races_held, min(s.year) AS first_season, max(s.year) AS last_season, collect(DISTINCT r.name) AS grand_prix_names
RETURN ci.circuit_name AS circuit, ci.circuit_loc AS location, ci.circuit_country AS country,
       ci.lat AS latitude, ci.lng AS longitude, races_held, first_season, last_season, grand_prix_names""")

_t(name="circuit_races", intent="circuit_facts", hops=3, required=("circuit_id",), graph="race_id",
   description="List of races held at a circuit (optionally in a period) with their winners.",
   scope="Championship races at the circuit in the requested period; winner = classified P1.",
   cypher=f"""
MATCH (ci:Circuit {{circuitId: $circuit_id}})<-[:AT_CIRCUIT]-(r:Race)-[:IN_SEASON]->(s:Season)
WHERE {YEARS}
OPTIONAL MATCH (r)<-[:FOR_RACE]-(w:Result {{position: 1}})-[:BY_DRIVER]->(wd:Driver)
RETURN s.year AS season, r.name AS race, r.date AS date, wd.forename + ' ' + wd.surname AS winner, r.raceId AS race_id
ORDER BY season DESC, r.round LIMIT 30""")

_t(name="circuit_top_winners", intent="circuit_facts", hops=3, required=("circuit_id",),
   description="Drivers with the most wins at a circuit (optionally in a period).",
   scope="Wins in championship races held at that circuit, whatever the Grand Prix was called.",
   cypher=f"""
MATCH (ci:Circuit {{circuitId: $circuit_id}})<-[:AT_CIRCUIT]-(r:Race)-[:IN_SEASON]->(s:Season)
MATCH (r)<-[:FOR_RACE]-(res:Result {{position: 1}})-[:BY_DRIVER]->(d:Driver)
WHERE {YEARS}
WITH ci, d, count(res) AS wins, collect(s.year) AS seasons
RETURN ci.circuit_name AS circuit, d.forename + ' ' + d.surname AS driver, wins, seasons
ORDER BY wins DESC, driver LIMIT $limit""")

_t(name="country_circuits", intent="circuit_facts", hops=3, required=("country",),
   description="Circuits of one country and the number of championship races each hosted (optionally in a period).",
   scope="Circuits whose country in the graph is the requested one and that hosted at least one championship race "
         "in the period; total_races_in_country is the sum over those circuits.",
   cypher=f"""
MATCH (ci:Circuit {{circuit_country: $country}})<-[:AT_CIRCUIT]-(r:Race)-[:IN_SEASON]->(s:Season)
WHERE {YEARS}
WITH ci, count(r) AS races_held, min(s.year) AS first_season, max(s.year) AS last_season
WITH collect({{circuit: ci.circuit_name, location: ci.circuit_loc, races_held: races_held, first_season: first_season,
              last_season: last_season}}) AS rows, sum(races_held) AS total
UNWIND rows AS row
RETURN row.circuit AS circuit, row.location AS location, row.races_held AS races_held, row.first_season AS first_season,
       row.last_season AS last_season, total AS total_races_in_country
ORDER BY races_held DESC LIMIT 20""")

# ================================================================ qualifying and grid
_t(name="driver_qualifying_stats", intent="qualifying_grid", hops=3, required=("driver_id",),
   description="Pole positions, front-row starts, Q3 appearances and average qualifying position of one driver.",
   scope="Qualifying sessions in the graph start in 1994 (patchy 1996-2002); Q3 exists only from 2006. "
         "Pole = qualified P1 (before grid penalties).",
   cypher=f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(q:Qualifying)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)
MATCH (r)-[:AT_CIRCUIT]->(ci:Circuit)
WHERE {YEARS} AND ($circuit_id IS NULL OR ci.circuitId = $circuit_id)
RETURN d.forename + ' ' + d.surname AS driver, count(q) AS qualifying_sessions,
       sum(CASE WHEN q.position = 1 THEN 1 ELSE 0 END) AS pole_positions,
       sum(CASE WHEN q.position <= 2 THEN 1 ELSE 0 END) AS front_row_qualifying,
       sum(CASE WHEN q.q3 IS NOT NULL THEN 1 ELSE 0 END) AS q3_appearances,
       round(avg(q.position), 2) AS avg_qualifying_position, min(s.year) AS first_season, max(s.year) AS last_season""")

_t(name="race_qualifying", intent="qualifying_grid", hops=2, required=("race_id",), graph="qualify_id",
   description="Qualifying order of one race (pole-sitter and front of the grid) with the actual starting slot.",
   scope="Qualifying classification (before penalties); 'grid' is the slot actually started from.",
   cypher="""
MATCH (r:Race {raceId: $race_id})<-[:FOR_RACE]-(q:Qualifying)-[:BY_DRIVER]->(d:Driver)
MATCH (q)-[:FOR_CONSTRUCTOR]->(c:Constructor)
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r)
RETURN r.year + ' ' + r.name AS race, q.position AS qualifying_position, d.forename + ' ' + d.surname AS driver,
       c.constructor_name AS constructor, coalesce(q.q3, q.q2, q.q1) AS best_session_time, res.grid AS grid,
       q.qualifyId AS qualify_id
ORDER BY q.position LIMIT $limit""")

_t(name="grid_gains", intent="qualifying_grid", hops=2, required=("race_id",), graph="result_id",
   description="Drivers who gained the most places from their starting slot to the finish in one race.",
   scope="Places gained = grid slot - official finishing position; pit-lane starters (grid 0) are excluded.",
   cypher="""
MATCH (r:Race {raceId: $race_id})<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE res.grid > 0
RETURN r.year + ' ' + r.name AS race, d.forename + ' ' + d.surname AS driver, c.constructor_name AS constructor,
       res.grid AS grid, res.positionOrder AS finish_position, res.grid - res.positionOrder AS places_gained,
       res.resultId AS result_id
ORDER BY places_gained DESC, finish_position LIMIT $limit""")

_t(name="poles_leaderboard", intent="qualifying_grid", hops=3,
   description="Drivers ranked by pole positions in a season / period.",
   scope="Qualifying P1 counts (data from 1994, patchy 1996-2002).",
   cypher=f"""
MATCH (s:Season)<-[:IN_SEASON]-(r:Race)<-[:FOR_RACE]-(q:Qualifying {{position: 1}})-[:BY_DRIVER]->(d:Driver)
WHERE {YEARS}
RETURN d.forename + ' ' + d.surname AS driver, count(q) AS pole_positions
ORDER BY pole_positions DESC, driver LIMIT $limit""")

# ================================================================ pit stops
_t(name="race_fastest_stops", intent="pit_stops", hops=3, required=("race_id",), graph="event_id",
   description="Fastest (or slowest) pit stops of one race.",
   scope="Pit-stop data exists from 2011. The recorded duration is the time spent in the pit lane (entry to exit), "
         "not the stationary tyre-change time; stops of 60 s or more (red-flag periods) are excluded.",
   cypher="""
MATCH (r:Race {raceId: $race_id})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE p.milliseconds < 60000
OPTIONAL MATCH (d)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r)
OPTIONAL MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN r.year + ' ' + r.name AS race, d.forename + ' ' + d.surname AS driver, c.constructor_name AS constructor,
       p.stop AS stop_number, p.lap AS lap, round(p.milliseconds / 1000.0, 3) AS pit_lane_seconds, p.eventId AS event_id
ORDER BY CASE WHEN $order = 'desc' THEN -p.milliseconds ELSE p.milliseconds END LIMIT $limit""")

_t(name="race_stops_per_driver", intent="pit_stops", hops=3, required=("race_id",),
   description="Number of pit stops per driver in one race and the race average.",
   scope="Pit-stop data exists from 2011; drivers with no recorded stop are not listed.",
   cypher="""
MATCH (r:Race {raceId: $race_id})<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
WHERE $driver_id IS NULL OR d.driverId = $driver_id
WITH r, d, count(p) AS stops, round(avg(CASE WHEN p.milliseconds < 60000 THEN p.milliseconds END) / 1000.0, 3) AS avg_pit_lane_seconds
WITH r, collect({driver: d.forename + ' ' + d.surname, stops: stops, avg_pit_lane_seconds: avg_pit_lane_seconds}) AS rows,
     round(avg(stops), 2) AS avg_stops_per_driver, sum(stops) AS total_stops
UNWIND rows AS row
RETURN r.year + ' ' + r.name AS race, row.driver AS driver, row.stops AS stops, row.avg_pit_lane_seconds AS avg_pit_lane_seconds,
       avg_stops_per_driver, total_stops
ORDER BY stops DESC, driver LIMIT 30""")

_t(name="driver_pit_summary", intent="pit_stops", hops=3, required=("driver_id",),
   description="Pit-stop summary of one driver over a season / period.",
   scope="Pit-stop data exists from 2011; durations are pit-lane times, stops of 60 s or more excluded from the averages.",
   cypher=f"""
MATCH (d:Driver {{driverId: $driver_id}})<-[:BY_DRIVER]-(p:PitStop)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)
WHERE {YEARS}
WITH d, count(p) AS total_stops, count(DISTINCT r) AS races_with_stops,
     round(avg(CASE WHEN p.milliseconds < 60000 THEN p.milliseconds END) / 1000.0, 3) AS avg_pit_lane_seconds,
     round(min(p.milliseconds) / 1000.0, 3) AS fastest_pit_lane_seconds, min(s.year) AS first_season, max(s.year) AS last_season
RETURN d.forename + ' ' + d.surname AS driver, total_stops, races_with_stops,
       round(toFloat(total_stops) / races_with_stops, 2) AS avg_stops_per_race, avg_pit_lane_seconds,
       fastest_pit_lane_seconds, first_season, last_season""")

_t(name="team_pit_leaderboard", intent="pit_stops", hops=4,
   description="Constructors ranked by average pit-lane time in a season / period (pit stop -> driver -> result -> team).",
   scope="A stop is credited to the team the driver raced for in that race. Pit-lane time, not stationary time; "
         "stops of 60 s or more are excluded; data from 2011.",
   cypher=f"""
MATCH (s:Season)<-[:IN_SEASON]-(r:Race)<-[:FOR_RACE]-(p:PitStop)-[:BY_DRIVER]->(d:Driver)
MATCH (d)<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE {YEARS} AND p.milliseconds < 60000 AND ($constructor_id IS NULL OR c.constructorId = $constructor_id)
RETURN c.constructor_name AS constructor, count(p) AS stops, round(avg(p.milliseconds) / 1000.0, 3) AS avg_pit_lane_seconds,
       round(min(p.milliseconds) / 1000.0, 3) AS fastest_pit_lane_seconds
ORDER BY avg_pit_lane_seconds LIMIT $limit""")

# ================================================================ season and history
_t(name="driver_points_table", intent="season_history", hops=3,
   description="Drivers' points table of a season (sum of race points), i.e. the championship points leader.",
   scope="Sum of race points in the Results table: sprint points (2021+) and official deductions are NOT included, "
         "so totals can differ from the official championship standings.",
   cypher=f"""
MATCH (s:Season)<-[:IN_SEASON]-(r:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WHERE {YEARS}
RETURN d.forename + ' ' + d.surname AS driver, sum(coalesce(res.points, 0)) AS points,
       sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins, count(DISTINCT r) AS races
ORDER BY points DESC, wins DESC LIMIT $limit""")

_t(name="constructor_points_table", intent="season_history", hops=3,
   description="Constructors' points table of a season (sum of race points).",
   scope="Sum of race points of both cars: no sprint points, no championship deductions (e.g. McLaren 2007).",
   cypher=f"""
MATCH (s:Season)<-[:IN_SEASON]-(r:Race)<-[:FOR_RACE]-(res:Result)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE {YEARS}
RETURN c.constructor_name AS constructor, sum(coalesce(res.points, 0)) AS points,
       sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins
ORDER BY points DESC, wins DESC LIMIT $limit""")

_t(name="season_overview", intent="season_history", hops=3,
   description="Number of races, drivers and different winners of a season.",
   scope="Drivers = everyone with a race entry in the Results table that season (substitutes included).",
   cypher=f"""
MATCH (s:Season)<-[:IN_SEASON]-(r:Race)
WHERE {YEARS}
OPTIONAL MATCH (r)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
WITH s, r, collect(DISTINCT d) AS ds, [x IN collect(CASE WHEN res.position = 1 THEN d.forename + ' ' + d.surname END) WHERE x IS NOT NULL] AS w
WITH s, count(r) AS races, min(r.date) AS first_race_date, max(r.date) AS last_race_date,
     collect(ds) AS dl, collect(w) AS wl
WITH s, races, first_race_date, last_race_date,
     reduce(acc = [], x IN dl | acc + [y IN x WHERE NOT y IN acc]) AS drivers,
     reduce(acc = [], x IN wl | acc + [y IN x WHERE NOT y IN acc]) AS winners
RETURN s.year AS season, races, size(drivers) AS drivers, size(winners) AS different_winners, winners,
       first_race_date, last_race_date
ORDER BY season LIMIT 30""")

_t(name="season_drivers", intent="season_history", hops=3,
   description="Drivers who raced in a season / period, optionally only for one constructor (a team's line-up).",
   scope="Everyone with a race entry in the Results table (substitutes included); races and points are counted for the "
         "team asked about, or for all teams when none is given. drivers_in_total counts every driver found.",
   cypher=f"""
MATCH (s:Season)<-[:IN_SEASON]-(r:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE {YEARS} AND ($constructor_id IS NULL OR c.constructorId = $constructor_id)
WITH d, collect(DISTINCT c.constructor_name) AS teams, count(DISTINCT r) AS races, sum(coalesce(res.points, 0)) AS points
WITH collect({{driver: d.forename + ' ' + d.surname, teams: teams, races: races, points: points}}) AS rows, count(d) AS n
UNWIND rows AS row
RETURN row.driver AS driver, row.teams AS teams, row.races AS races, row.points AS points, n AS drivers_in_total
ORDER BY races DESC, points DESC LIMIT 40""")

_t(name="team_changes", intent="season_history", hops=4, required=("year_a", "year_b"),
   description="Drivers whose main team changed between two seasons (generalised Milestone 2 query 5).",
   scope="Main team = the constructor with the most entries for that driver in the season; only drivers who raced "
         "in BOTH seasons are compared.",
   cypher="""
MATCH (s:Season)<-[:IN_SEASON]-(r:Race)<-[:FOR_RACE]-(res:Result)-[:BY_DRIVER]->(d:Driver),
      (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WHERE s.year IN [$year_a, $year_b]
WITH d, s.year AS year, c, count(res) AS entries
ORDER BY entries DESC, c.constructorId ASC
WITH d, year, head(collect(c)) AS main_team
WITH d, collect(CASE WHEN year = $year_a THEN main_team END) AS ta, collect(CASE WHEN year = $year_b THEN main_team END) AS tb
WHERE size(ta) = 1 AND size(tb) = 1 AND ta[0] <> tb[0]
RETURN d.forename + ' ' + d.surname AS driver, ta[0].constructor_name AS team_before, tb[0].constructor_name AS team_after
ORDER BY driver LIMIT 40""")

# ================================================================ driver profile
_t(name="driver_profile", intent="driver_profile", hops=3, required=("driver_id",),
   description="Biographical facts of a driver and the teams he raced for.",
   scope="Profile fields of the Driver node; first/last race and teams from his race entries (1950-2024).",
   cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
WITH d, r, s, c ORDER BY r.date
WITH d, collect(r)[0] AS first_race, collect(r)[-1] AS last_race, count(DISTINCT r) AS races,
     count(DISTINCT s) AS seasons, collect(DISTINCT c.constructor_name) AS teams
RETURN d.forename + ' ' + d.surname AS driver, d.nationality AS nationality, d.dob AS date_of_birth,
       d.number AS permanent_number, d.code AS code, races, seasons,
       first_race.year + ' ' + first_race.name AS first_race, last_race.year + ' ' + last_race.name AS last_race,
       teams AS teams_in_order""")

# ================================================================ prediction support (pre-race graph facts)
_t(name="pre_driver_circuit_record", intent="podium_prediction", hops=3, required=("driver_id", "circuit_id", "before_date"),
   description="Driver's record at the circuit in races strictly before the scored race.",
   scope="Races at this circuit dated strictly before the scored race.",
   cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:AT_CIRCUIT]->(ci:Circuit {circuitId: $circuit_id})
WHERE r.date < date($before_date)
RETURN d.forename + ' ' + d.surname AS driver, ci.circuit_name AS circuit, count(res) AS previous_starts_here,
       sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins_here,
       sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums_here, min(res.position) AS best_finish_here""")

_t(name="pre_constructor_reliability", intent="podium_prediction", hops=3, required=("constructor_id", "before_date"),
   description="Constructor's classified-finish rate in its last 20 car entries before the scored race.",
   scope="The team's last 20 car entries dated strictly before the scored race.",
   cypher=f"""
MATCH (c:Constructor {{constructorId: $constructor_id}})<-[:FOR_CONSTRUCTOR]-(res:Result)-[:FOR_RACE]->(r:Race)
MATCH (res)-[:HAS_STATUS]->(st:Status)
WHERE r.date < date($before_date)
WITH c, res, st, r ORDER BY r.date DESC LIMIT 20
RETURN c.constructor_name AS constructor, count(res) AS recent_car_entries,
       sum(CASE WHEN {CLASSIFIED} THEN 1 ELSE 0 END) AS classified_finishes,
       sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums_in_those_entries""")

_t(name="pre_driver_season_so_far", intent="podium_prediction", hops=3, required=("driver_id", "before_date", "season"),
   description="Driver's results earlier in the same season, strictly before the scored race.",
   scope="Races of the same season dated strictly before the scored race; race points only (no sprints).",
   cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race)-[:IN_SEASON]->(s:Season {year: $season})
WHERE r.date < date($before_date)
RETURN d.forename + ' ' + d.surname AS driver, count(res) AS races_this_season_before,
       sum(coalesce(res.points, 0)) AS points_before, sum(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS wins_before,
       sum(CASE WHEN res.position <= 3 THEN 1 ELSE 0 END) AS podiums_before""")

_t(name="actual_result", intent="podium_prediction", hops=2, required=("driver_id", "race_id"),
   description="The actual finish of the driver in the scored race (shown only after the prediction, never given to the explainer).",
   cypher="""
MATCH (d:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(res:Result)-[:FOR_RACE]->(r:Race {raceId: $race_id})
MATCH (res)-[:HAS_STATUS]->(st:Status)
MATCH (res)-[:FOR_CONSTRUCTOR]->(c:Constructor)
RETURN res.positionOrder AS finish_position, res.positionText AS position_text, st.status AS status, res.grid AS grid,
       c.constructor_name AS constructor, c.constructorId AS constructor_id
ORDER BY res.resultId LIMIT 1""")

# ================================================================ subgraph expansion (for the trace drawing)
SUBGRAPH = {
    "result_id": """
MATCH (res:Result) WHERE res.resultId IN $ids
MATCH p1 = (res)-[:BY_DRIVER|FOR_CONSTRUCTOR|HAS_STATUS]->()
MATCH p2 = (res)-[:FOR_RACE]->(:Race)-[:AT_CIRCUIT|IN_SEASON]->()
RETURN p1, p2 LIMIT 300""",
    "qualify_id": """
MATCH (q:Qualifying) WHERE q.qualifyId IN $ids
MATCH p1 = (q)-[:BY_DRIVER|FOR_CONSTRUCTOR]->()
MATCH p2 = (q)-[:FOR_RACE]->(:Race)-[:AT_CIRCUIT|IN_SEASON]->()
RETURN p1, p2 LIMIT 300""",
    "event_id": """
MATCH (p:PitStop) WHERE p.eventId IN $ids
MATCH p1 = (p)-[:BY_DRIVER]->()
MATCH p2 = (p)-[:FOR_RACE]->(:Race)-[:AT_CIRCUIT|IN_SEASON]->()
RETURN p1, p2 LIMIT 300""",
    "race_id": """
MATCH (r:Race) WHERE r.raceId IN $ids
MATCH p1 = (r)-[:AT_CIRCUIT|IN_SEASON]->()
RETURN p1 LIMIT 300""",
}


# ================================================================ router
@dataclass
class Route:
    template: Template | None
    params: dict
    missing: str | None = None        # slot to ask the user for
    note: str = ""


def _has(text, pat):
    return re.search(pat, text.lower()) is not None


def _metric(text, default="wins"):
    t = text.lower()
    if re.search(r"reliab|finish(ing)? rate|dnf|retire", t):
        return "reliability"
    if re.search(r"podium", t):
        return "podiums"
    if re.search(r"points?", t):
        return "points"
    if re.search(r"\b(races|starts|entries|appearances)\b", t) and not re.search(r"won|win", t):
        return "races"
    return default


def route(intent: str, slots: dict, text: str, subtype_hint: str | None = None) -> Route:
    """Choose the template (and its parameters) for an intent from the slots and the wording."""
    p = {"driver_id": slots.get("driver_id"), "driver2_id": slots.get("driver2_id"),
         "constructor_id": slots.get("constructor_id"), "circuit_id": slots.get("circuit_id"),
         "race_id": slots.get("race_id"), "year_from": slots.get("year_from"), "year_to": slots.get("year_to"),
         "limit": slots.get("limit"), "race_name": slots.get("race_name"),
         "constructor2_id": slots.get("constructor2_id"), "country": slots.get("country")}
    if slots.get("season"):
        p["year_from"] = p["year_to"] = slots["season"]
    t = text.lower()
    leader = _has(t, r"\b(who|which|whose)\b") and _has(t, r"\b(most|best|top|fastest|quickest|highest|leader|led|more|fewest|least)\b")

    def pick(name, **extra):
        q = {**p, **extra}
        tpl = T[name]
        for slot in tpl.required:
            if q.get(slot) is None:
                return Route(tpl, q, missing=slot)
        if q.get("limit") is None:
            q["limit"] = 5
        return Route(tpl, q)

    named = set(slots.get("_named", ["driver", "constructor"]))
    if leader and "driver" not in named:
        p["driver_id"] = None           # "who has the most ..." ranks drivers; a cached driver is not a filter
    if p["constructor2_id"] is not None and p["driver_id"] is None and \
            intent in ("head_to_head", "constructor_performance", "season_history") and not _has(t, r"chang|switch|moved"):
        return pick("constructor_compare")                     # "Did Ferrari or Mercedes score more points in 2018?"
    team_lineup = _has(t, r"\b(drive|drove|driven|race|raced|racing) for\b|\bline-?ups?\b|\bdrivers\b")
    if intent == "driver_profile" and p["driver_id"] is None and p["constructor_id"] is not None and team_lineup:
        return pick("season_drivers")                          # "Who drove for McLaren in 2020?"
    if intent == "driver_profile" and p["year_from"] is not None and _has(t, r"\b(teams?|constructors?|cars?)\b|\b(drive|drove|race|raced|racing) for\b"):
        return pick("driver_by_season")                        # "What team did Hamilton drive for in 2012?"
    if intent == "driver_performance":
        if p["driver_id"] is not None and not (leader and _has(t, r"\b(which|who) (driver|drivers)\b")):
            if (p["year_from"] != p["year_to"]) and _has(t, r"per season|each season|by season|each year|every season|year by year|season by season|per year"):
                return pick("driver_by_season")
            return pick("driver_stats")
        if leader or _has(t, r"\b(which|who)\b"):
            return pick("driver_leaderboard", metric=_metric(t))
        return pick("driver_stats")
    if intent == "constructor_performance":
        if leader and "driver" not in named and _has(t, r"\b(which|what|who) (driver|drivers)\b|\bwho (scored|won|got|had|has)\b"):
            return pick("driver_leaderboard", metric=_metric(t), driver_id=None)   # "Which driver scored the most points with McLaren?"
        if leader and "constructor" not in named:
            p["constructor_id"] = None
        if p["constructor_id"] is not None and not _has(t, r"\b(which|what) (team|constructor)s?\b"):
            return pick("constructor_stats")
        if leader or _has(t, r"\b(which|what) (team|constructor)"):
            min_entries = 20 if (p["year_from"] and p["year_from"] == p["year_to"]) else 60
            return pick("constructor_leaderboard", metric=_metric(t), min_entries=min_entries)
        return pick("constructor_stats")
    if intent == "head_to_head":
        teammates = _has(t, r"teammate|team-mate|team mate|same team|at \w+|with \w+ at")
        return pick("head_to_head", teammates_only=bool(teammates and p["constructor_id"] is None and _has(t, r"teammate|team-mate|team mate|same team")))
    if intent == "race_facts":
        if _has(t, r"fastest lap|quickest lap"):
            return pick("race_fastest_lap")
        if _has(t, r"retire|dnf|did not finish|didn't finish|crash|failed to finish|out of the race|not classified"):
            return pick("race_retirements")
        if _has(t, r"\b(when|where|what date|which circuit|venue|held|take place|took place|round)\b") and not _has(t, r"won|winner|podium"):
            return pick("race_info")
        if _has(t, r"\b(finish(ed)?|came|was|classified) (last|at the back|at the bottom)\b|\blast (place|finisher|classified)\b"):
            return pick("race_results", limit=40)       # the whole classification, so the last finisher is in the rows
        if _has(t, r"results|classification|top (10|ten|\d+)|full|finished (fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d+th)|order") \
                or (p["limit"] or 0) > 3:
            return pick("race_results", limit=p["limit"] or 10)
        if subtype_hint in ("race_fastest_lap", "race_retirements", "race_info") and not _has(t, r"won|winner|podium"):
            return pick(subtype_hint)
        if _has(t, r"\bwho won\b|\bwinner\b|\bwin\b") and not _has(t, r"podium"):
            return pick("race_results", limit=p["limit"] or 3)
        return pick("race_results", limit=p["limit"] or 3)
    if intent == "circuit_facts":
        if p["circuit_id"] is None and p["country"] is not None:
            return pick("country_circuits")                    # "Which circuits are in Italy?"
        if _has(t, r"most (wins|victories|successful)|won (the )?most|who has won|winningest|most races at|most successful"):
            return pick("circuit_top_winners")
        if leader and _metric(t) in ("points", "podiums", "races"):
            return pick("driver_leaderboard", metric=_metric(t))   # "Which driver scored the most points at Monza?"
        if _has(t, r"which races|list|what races|races (held|that took place)|took place|winners of|\bwho won\b|\bwinners?\b") or \
                (p["year_from"] is not None and not _has(t, r"how many")):
            return pick("circuit_races")
        return pick("circuit_info")
    if intent == "qualifying_grid":
        gains = _has(t, r"gain|made up|positions? (gained|made)|places|overtook|climbed|moved up")
        if p["race_id"] is not None:
            if gains or (subtype_hint == "grid_gains" and not _has(t, r"pole|qualif|front row")):
                return pick("grid_gains")
            lim = p["limit"] or (2 if _has(t, r"front row") else 3)
            return pick("race_qualifying", limit=lim)
        if gains:
            return pick("grid_gains")
        if p["driver_id"] is not None and not leader:
            return pick("driver_qualifying_stats")
        if leader or p["driver_id"] is None:
            return pick("poles_leaderboard")
        return pick("driver_qualifying_stats")
    if intent == "pit_stops":
        if p["race_id"] is not None:
            if _has(t, r"how many (pit )?stops|how many times|each driver|per driver|number of stops|stops per|average number|how often"):
                return pick("race_stops_per_driver")
            if subtype_hint == "race_stops_per_driver" and not _has(t, r"fastest|quickest|slowest|longest"):
                return pick("race_stops_per_driver")
            return pick("race_fastest_stops", order="desc" if _has(t, r"slowest|longest") else "asc",
                        limit=p["limit"] or (3 if _has(t, r"stops\b") else 1 if _has(t, r"\bthe (fastest|quickest|slowest)") else 5))
        if _has(t, r"\b(team|teams|constructor|constructors|crew)\b") or p["constructor_id"] is not None:
            r = pick("team_pit_leaderboard")
            if p["year_from"] is None and p["year_to"] is None:
                return Route(r.template, r.params, missing="season")
            return r
        if p["driver_id"] is not None:
            return pick("driver_pit_summary")
        return Route(T["race_fastest_stops"], p, missing="race_id")
    if intent == "season_history":
        if p["country"] is not None and p["circuit_id"] is None and p["year_from"] is None and p["year_to"] is None:
            return pick("country_circuits")                    # "How many races were held in Italy?"
        if p["constructor_id"] is not None and team_lineup and not _has(t, r"chang|switch|moved"):
            return pick("season_drivers")
        if _has(t, r"chang|switch|moved|move to|new team|swapped"):
            ya, yb = p["year_from"], p["year_to"]
            if ya is not None and ya == yb:
                ya = ya - 1
            r = pick("team_changes", year_a=ya, year_b=yb)
            return r
        if p["year_from"] is None and p["year_to"] is None:
            return Route(T["driver_points_table"], p, missing="season")
        if _has(t, r"how many (drivers|races|winners|grands prix|rounds)|calendar|different winners|overview|number of (races|drivers)"):
            return pick("season_overview")
        if _has(t, r"constructor|team") :
            return pick("constructor_points_table")
        return pick("driver_points_table", limit=p["limit"] or (1 if _has(t, r"\b(who|which driver) (led|leads|won|was the leader|scored the most|had the most)\b") else 5))
    if intent == "driver_profile":
        return pick("driver_profile")
    return Route(None, p, missing=None, note="no template for this intent")


def template_table():
    """Rows for the README / report: every template and what it needs."""
    return [{"template": t.name, "intent": t.intent, "required": ", ".join(t.required) or "-",
             "hops": t.hops, "graph": bool(t.graph), "description": t.description} for t in T.values()]
