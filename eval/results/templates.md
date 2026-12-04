| Template | Intent | Required parameters | Hops | Subgraph | Description |
|---|---|---|---|---|---|
| driver_stats | driver_performance | driver_id | 3 | value | Aggregate record of one driver, optionally filtered by seasons, circuit and constructor. |
| driver_by_season | driver_performance | driver_id | 3 | value | One driver's record season by season. |
| driver_leaderboard | driver_performance | - | 3 | value | Drivers ranked by wins / podiums / points / races over a period, circuit or team. |
| constructor_stats | constructor_performance | constructor_id | 3 | value | Aggregate record and reliability of one constructor over a season / period. |
| constructor_leaderboard | constructor_performance | - | 3 | value | Constructors ranked by reliability / wins / points / podiums over a period. |
| constructor_compare | head_to_head | constructor_id, constructor2_id | 3 | value | Two constructors side by side over a season / period (points, wins, podiums, reliability). |
| head_to_head | head_to_head | driver_id, driver2_id | 4 | value | Two drivers in the races they both entered (optionally only as teammates / at one team / in a period). |
| race_results | race_facts | race_id | 2 | yes | Finishing order of one race (podium by default, top N on request). |
| race_fastest_lap | race_facts | race_id | 2 | yes | Fastest laps of one race (rank 1 = fastest lap of the race). |
| race_retirements | race_facts | race_id | 2 | yes | Drivers who were not classified at the finish of one race, with the recorded status. |
| race_info | race_facts | race_id | 2 | yes | Date, round, venue and winner of one race. |
| circuit_info | circuit_facts | circuit_id | 2 | value | Location of a circuit and the Grands Prix it hosted. |
| circuit_races | circuit_facts | circuit_id | 3 | yes | List of races held at a circuit (optionally in a period) with their winners. |
| circuit_top_winners | circuit_facts | circuit_id | 3 | value | Drivers with the most wins at a circuit (optionally in a period). |
| country_circuits | circuit_facts | country | 3 | value | Circuits of one country and the number of championship races each hosted (optionally in a period). |
| driver_qualifying_stats | qualifying_grid | driver_id | 3 | value | Pole positions, front-row starts, Q3 appearances and average qualifying position of one driver. |
| race_qualifying | qualifying_grid | race_id | 2 | yes | Qualifying order of one race (pole-sitter and front of the grid) with the actual starting slot. |
| grid_gains | qualifying_grid | race_id | 2 | yes | Drivers who gained the most places from their starting slot to the finish in one race. |
| poles_leaderboard | qualifying_grid | - | 3 | value | Drivers ranked by pole positions in a season / period. |
| race_fastest_stops | pit_stops | race_id | 3 | yes | Fastest (or slowest) pit stops of one race. |
| race_stops_per_driver | pit_stops | race_id | 3 | value | Number of pit stops per driver in one race and the race average. |
| driver_pit_summary | pit_stops | driver_id | 3 | value | Pit-stop summary of one driver over a season / period. |
| team_pit_leaderboard | pit_stops | - | 4 | value | Constructors ranked by average pit-lane time in a season / period (pit stop -> driver -> result -> team). |
| driver_points_table | season_history | - | 3 | value | Drivers' points table of a season (sum of race points), i.e. the championship points leader. |
| constructor_points_table | season_history | - | 3 | value | Constructors' points table of a season (sum of race points). |
| season_overview | season_history | - | 3 | value | Number of races, drivers and different winners of a season. |
| season_drivers | season_history | - | 3 | value | Drivers who raced in a season / period, optionally only for one constructor (a team's line-up). |
| team_changes | season_history | year_a, year_b | 4 | value | Drivers whose main team changed between two seasons (generalised Milestone 2 query 5). |
| driver_profile | driver_profile | driver_id | 3 | value | Biographical facts of a driver and the teams he raced for. |
| pre_driver_circuit_record | podium_prediction | driver_id, circuit_id, before_date | 3 | value | Driver's record at the circuit in races strictly before the scored race. |
| pre_constructor_reliability | podium_prediction | constructor_id, before_date | 3 | value | Constructor's classified-finish rate in its last 20 car entries before the scored race. |
| pre_driver_season_so_far | podium_prediction | driver_id, before_date, season | 3 | value | Driver's results earlier in the same season, strictly before the scored race. |
| actual_result | podium_prediction | driver_id, race_id | 2 | value | The actual finish of the driver in the scored race (shown only after the prediction, never given to the explainer). |
