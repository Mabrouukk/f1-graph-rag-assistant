"""Pre-race feature rows for the podium model: the manual-input specification, validation,
and pre-filling from a chat message.

Features that are not in the Milestone 2 graph schema (standings, rolling form) are NOT added to the
graph: they come from the Milestone 1 CSV-derived tables exported by scripts/export_m1_model.py and are
computed with the Milestone 1 leakage rules (only races strictly before the scored race; standings after
the PREVIOUS round of the same season).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from ..config import MODELS_DIR
from .model import load


@dataclass(frozen=True)
class Spec:
    name: str
    label: str
    kind: str            # int | pct | float | bool | derived
    lo: float
    hi: float
    unit: str
    help: str
    group: str
    na_flag: str | None = None   # name of the checkbox that makes this feature legitimately "not applicable"


# Ranges are the observed min/max over all 1994-2024 modeling rows (metadata.json, "ranges_1994_2024");
# percentages are entered as 0-100 and converted to the 0-1 shares the model was trained on.
SPECS = [
    Spec("grid_pos", "Starting grid slot", "int", 1, 27, "slot", "Where the car starts after penalties (1 = pole). A pit-lane start is placed one slot behind the last car (as in Milestone 1). Observed 1-26 (+1 for pit lane).", "Grid"),
    Spec("pit_lane_start", "Starts from the pit lane", "bool", 0, 1, "", "Tick if the driver starts from the pit lane.", "Grid"),
    Spec("front_row", "Front-row start", "derived", 0, 1, "", "Computed: 1 if the grid slot is 1 or 2.", "Grid"),
    Spec("quali_pos", "Qualifying position", "int", 1, 26, "position", "Classified qualifying result before penalties. Observed 1-26.", "Qualifying"),
    Spec("quali_gap_pct", "Gap to pole in qualifying", "float", 0, 46, "% slower", "Best lap vs. pole lap, in percent (0 = pole). 99% of rows are below 12.4%; the observed maximum is 45.6% (wet sessions).", "Qualifying"),
    Spec("grid_vs_quali", "Grid minus qualifying position", "derived", -9, 23, "places", "Computed: grid slot minus qualifying position (> 0 = penalty / dropped back).", "Qualifying"),
    Spec("drv_podium_rate_last5", "Driver podium rate, last 5 starts", "pct", 0, 100, "%", "Share of his previous 5 starts that ended on the podium (fewer starts if he has fewer).", "Driver form", "debut"),
    Spec("drv_finish_pct_last5", "Driver average finishing percentile, last 5", "pct", 0, 100, "%", "0% = won every time, 100% = last every time; average over his previous 5 starts.", "Driver form", "debut"),
    Spec("drv_dnf_rate_last10", "Driver DNF rate, last 10 starts", "pct", 0, 100, "%", "Share of his previous 10 starts that he did not finish.", "Driver form", "debut"),
    Spec("drv_career_starts", "Career starts before this race", "int", 0, 401, "starts", "Number of earlier race starts (0 = debut). Observed maximum 401.", "Driver form"),
    Spec("drv_career_podium_rate", "Career podium rate", "pct", 0, 100, "%", "Share of all earlier starts that ended on the podium.", "Driver form", "debut"),
    Spec("con_podium_rate_last5", "Team podium rate, last 5 races", "pct", 0, 100, "%", "Average share of the team's cars on the podium in its previous 5 races.", "Constructor form", "team_debut"),
    Spec("con_finish_pct_last5", "Team average finishing percentile, last 5", "pct", 0, 100, "%", "0% = the team's cars finish at the front; average over its previous 5 races. Observed min 2.4%.", "Constructor form", "team_debut"),
    Spec("con_mech_dnf_rate_last10", "Team mechanical-DNF rate, last 10 races", "pct", 0, 100, "%", "Share of the team's cars that retired with a mechanical failure in its previous 10 races.", "Constructor form", "team_debut"),
    Spec("drv_champ_pos_before", "Driver championship position before the race", "int", 1, 44, "position", "Standings after the previous round of this season. Not applicable in round 1.", "Standings", "round1"),
    Spec("drv_points_share_before", "Driver points as % of the leader", "pct", 0, 100, "%", "His points after the previous round divided by the championship leader's points (0 in round 1).", "Standings"),
    Spec("drv_wins_before", "Driver wins this season before the race", "int", 0, 18, "wins", "Wins in earlier rounds of this season. Observed maximum 18.", "Standings"),
    Spec("con_champ_pos_before", "Team championship position before the race", "int", 1, 14, "position", "Constructors' standings after the previous round. Not applicable in round 1.", "Standings", "round1"),
    Spec("con_points_share_before", "Team points as % of the leading team", "pct", 0, 100, "%", "Team points after the previous round divided by the leading team's points (0 in round 1).", "Standings"),
    Spec("field_size", "Cars starting the race", "int", 6, 26, "cars", "Number of starters. Observed 6-26 in 1994-2024 (18-26 in 99% of rows).", "Context"),
]
SPEC = {s.name: s for s in SPECS}
NA_FLAGS = {"debut": "Driver's debut (no earlier starts)", "team_debut": "Team's first race (no earlier team races)",
            "round1": "Round 1 of the season (no standings yet)"}
LABEL = {s.name: s.label for s in SPECS}


def to_display(name: str, model_value):
    """model scale (shares 0-1) -> form scale (percent 0-100)."""
    if model_value is None or (isinstance(model_value, float) and math.isnan(model_value)):
        return None
    s = SPEC[name]
    return round(model_value * 100, 1) if s.kind == "pct" else model_value


def to_model(name: str, display_value):
    s = SPEC[name]
    if display_value is None:
        return None
    return float(display_value) / 100 if s.kind == "pct" else float(display_value)


def derive(row: dict) -> dict:
    """Derived features exactly as in Milestone 1."""
    r = dict(row)
    g, q = r.get("grid_pos"), r.get("quali_pos")
    r["pit_lane_start"] = float(bool(r.get("pit_lane_start")))
    r["front_row"] = float(g is not None and not r["pit_lane_start"] and g <= 2) if g is not None else None
    r["grid_vs_quali"] = (g - q) if (g is not None and q is not None) else None
    return r


def validate(display: dict, flags: dict) -> tuple[dict | None, list[str]]:
    """Check the form values (form scale). Returns (model-scale row, errors). Any error -> no prediction."""
    errors, row = [], {}
    for s in SPECS:
        if s.kind == "derived":
            continue
        if s.na_flag and flags.get(s.na_flag):
            row[s.name] = None
            continue
        v = display.get(s.name)
        if s.kind == "bool":
            row[s.name] = float(bool(v))
            continue
        if v is None or (isinstance(v, float) and math.isnan(v)) or v == "":
            errors.append(f"{s.label}: a value is required" + (f" (or tick '{NA_FLAGS[s.na_flag]}')" if s.na_flag else "") + ".")
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            errors.append(f"{s.label}: '{v}' is not a number.")
            continue
        if s.kind == "int" and not float(v).is_integer():
            errors.append(f"{s.label}: must be a whole number (got {v}).")
            continue
        if not (s.lo <= v <= s.hi):
            errors.append(f"{s.label}: {v:g} is outside the valid range {s.lo:g}–{s.hi:g}" + (f" ({s.unit})." if s.unit else "."))
            continue
        row[s.name] = to_model(s.name, v)
    if errors:
        return None, errors
    # cross-field consistency
    fs = row.get("field_size")
    if row.get("grid_pos") is not None and fs is not None:
        limit = fs + 1 if row.get("pit_lane_start") else fs
        if row["grid_pos"] > limit:
            errors.append(f"Starting grid slot {row['grid_pos']:g} cannot be behind the {fs:g} starters" + (" (+1 for a pit-lane start)." if row.get("pit_lane_start") else "."))
    if row.get("quali_pos") == 1 and (row.get("quali_gap_pct") or 0) > 0:
        errors.append("Qualifying position 1 (pole) means a gap to pole of 0%.")
    if flags.get("debut") and row.get("drv_career_starts", 0) != 0:
        errors.append("A debut means 0 career starts.")
    if not flags.get("debut") and row.get("drv_career_starts") == 0:
        errors.append("0 career starts means a debut: tick the debut box (the form features do not exist yet).")
    if flags.get("round1") and ((row.get("drv_points_share_before") or 0) > 0 or (row.get("drv_wins_before") or 0) > 0
                                or (row.get("con_points_share_before") or 0) > 0):
        errors.append("In round 1 nobody has points or wins yet: set the points shares and wins to 0.")
    if errors:
        return None, errors
    return derive(row), []


# ------------------------------------------------------------------ pre-filling
@lru_cache(maxsize=1)
def _tables():
    mt = pd.read_csv(os.path.join(MODELS_DIR, "modeling_table.csv"))
    hist = pd.read_csv(os.path.join(MODELS_DIR, "history.csv"))
    con = pd.read_csv(os.path.join(MODELS_DIR, "constructor_history.csv"))
    ds = pd.read_csv(os.path.join(MODELS_DIR, "standings_before.csv"))
    cs = pd.read_csv(os.path.join(MODELS_DIR, "constructor_standings_before.csv"))
    return mt, hist, con, ds, cs


def default_values() -> dict:
    """Defaults for features the user did not supply = the training medians the M1 imputer uses."""
    med = load()[1]["imputer_medians"]
    d = {f: med[f] for f in med}
    d["pit_lane_start"] = 0.0
    d["drv_career_starts"] = float(round(med["drv_career_starts"]))
    for f in ("grid_pos", "quali_pos", "drv_champ_pos_before", "con_champ_pos_before", "field_size", "drv_wins_before"):
        d[f] = float(round(med[f]))
    return d


def _past_mean(series: pd.Series, window: int | None):
    s = series.dropna()
    if s.empty:
        return None
    return float(s.tail(window).mean()) if window else float(s.mean())


def prefill(driver_id: int, race: dict | None, constructor_id: int | None = None, grid: int | None = None,
            quali: int | None = None, pit_lane: bool = False):
    """Return (values on model scale, source per feature, info). Sources: 'user', 'data', 'default'."""
    mt, hist, con, ds, cs = _tables()
    defaults = default_values()
    values, source, info = {}, {}, {"actual": None}
    row = None
    if race is not None:
        m = mt[(mt["raceId"] == race["id"]) & (mt["driverId"] == driver_id)]
        if len(m):
            row = m.iloc[0]
    if row is not None:                                   # the real pre-race row (M1 features, leakage-safe)
        for f in load()[1]["features"]:
            v = row[f]
            values[f] = None if pd.isna(v) else float(v)
            source[f] = "data"
        info["constructor_id"] = int(row["constructorId"])
        info["actual"] = {"finish_position": int(row["positionOrder"]), "podium": bool(row["podium"]), "status": row["status"]}
        info["mode"] = "existing driver-race row of the Milestone 1 modeling table"
    else:
        date = race["date"] if race else "9999-12-31"
        h = hist[(hist["driverId"] == driver_id) & (hist["date"] < date)].sort_values(["date", "raceId"])
        if len(h):
            values.update({"drv_podium_rate_last5": _past_mean(h["podium"], 5), "drv_finish_pct_last5": _past_mean(h["finish_pct"], 5),
                           "drv_dnf_rate_last10": _past_mean(h["dnf"], 10), "drv_career_podium_rate": _past_mean(h["podium"], None),
                           "drv_career_starts": float(len(h))})
            for f in ("drv_podium_rate_last5", "drv_finish_pct_last5", "drv_dnf_rate_last10", "drv_career_podium_rate", "drv_career_starts"):
                source[f] = "data"
            constructor_id = constructor_id or int(h.iloc[-1]["constructorId"])
        if constructor_id:
            c = con[(con["constructorId"] == constructor_id) & (con["date"] < date)].sort_values(["date", "raceId"])
            if len(c):
                values.update({"con_podium_rate_last5": _past_mean(c["con_podium"], 5), "con_finish_pct_last5": _past_mean(c["con_finish"], 5),
                               "con_mech_dnf_rate_last10": _past_mean(c["con_mech"], 10)})
                for f in ("con_podium_rate_last5", "con_finish_pct_last5", "con_mech_dnf_rate_last10"):
                    source[f] = "data"
        info["constructor_id"] = constructor_id
        if race is not None:                              # standings after the previous round of the same season
            from ..entities import _tables as ent_tables
            season_races = sorted([r for r in ent_tables()["races"] if r["year"] == race["year"]], key=lambda r: r["round"])
            prev = [r for r in season_races if r["round"] < race["round"]]
            if not prev:
                values.update({"drv_champ_pos_before": None, "con_champ_pos_before": None, "drv_points_share_before": 0.0,
                               "con_points_share_before": 0.0, "drv_wins_before": 0.0})
                for f in ("drv_champ_pos_before", "con_champ_pos_before", "drv_points_share_before", "con_points_share_before", "drv_wins_before"):
                    source[f] = "data"
            else:
                pid = prev[-1]["id"]
                d = ds[(ds["prev_raceId"] == pid) & (ds["driverId"] == driver_id)]
                lead = ds.loc[ds["prev_raceId"] == pid, "drv_points_before"].max()
                if len(d):
                    values.update({"drv_champ_pos_before": float(d.iloc[0]["drv_champ_pos_before"]),
                                   "drv_points_share_before": float(d.iloc[0]["drv_points_before"] / lead) if lead > 0 else 0.0,
                                   "drv_wins_before": float(d.iloc[0]["drv_wins_before"])})
                    for f in ("drv_champ_pos_before", "drv_points_share_before", "drv_wins_before"):
                        source[f] = "data"
                if constructor_id:
                    k = cs[(cs["prev_raceId"] == pid) & (cs["constructorId"] == constructor_id)]
                    clead = cs.loc[cs["prev_raceId"] == pid, "con_points_before"].max()
                    if len(k):
                        values.update({"con_champ_pos_before": float(k.iloc[0]["con_champ_pos_before"]),
                                       "con_points_share_before": float(k.iloc[0]["con_points_before"] / clead) if clead > 0 else 0.0})
                        for f in ("con_champ_pos_before", "con_points_share_before"):
                            source[f] = "data"
            field = mt[mt["raceId"] == race["id"]]
            if len(field):
                values["field_size"], source["field_size"] = float(len(field)), "data"
        info["mode"] = "computed from races strictly before the scored race" if race else "no race given: latest available form"
    # user-supplied details from the chat message override everything
    if grid is not None:
        values["grid_pos"], source["grid_pos"] = float(grid), "user"
    if quali is not None:
        values["quali_pos"], source["quali_pos"] = float(quali), "user"
        if quali == 1:
            values["quali_gap_pct"], source["quali_gap_pct"] = 0.0, "user"
    if pit_lane:
        values["pit_lane_start"], source["pit_lane_start"] = 1.0, "user"
    for f, v in defaults.items():
        if f not in values:
            values[f], source[f] = v, "default"
    if source.get("grid_pos") == "user" and source.get("quali_pos") != "user" and source.get("quali_pos") == "default":
        values["quali_pos"], source["quali_pos"] = values["grid_pos"], "default"
    values = derive(values)
    for f in ("front_row", "grid_vs_quali"):
        source[f] = "derived"
    flags = {"debut": values.get("drv_career_starts") == 0,
             "team_debut": values.get("con_podium_rate_last5") is None and source.get("con_podium_rate_last5") == "data",
             "round1": values.get("drv_champ_pos_before") is None}
    return values, source, flags, info
