"""V3 mission screen on real terrain. Python computes every probability, explanation and map geometry; the browser
component (ui/mapview/index.html) only draws them and sends user actions back.
"""
import json
import math
from dataclasses import replace
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import streamlit.components.v1 as components

from losttrail.behaviour import AGE_GROUPS, MissionContext, context_prior, effects_summary
from losttrail.belief import containment_area_km2, containment_map
from losttrail.config import SimConfig
from losttrail.explain import assignment_explanations, cell_explanation, route_shares
from losttrail.region import load_region, make_region_scenario
from losttrail.regions import SEG, classify, ref, segment_of, segment_probs
from losttrail.simulation import Simulation

MAPVIEW = Path(__file__).parent / "mapview"
_component = components.declare_component("losttrail_mapview", path=str(MAPVIEW))
REGION = "triund"

DEFAULT_FORM = {"last_seen": "14:30", "now": "18:30", "age_group": "adult", "fitness": "average", "experience": "some",
                "injured": False, "shelter": False, "torch": False, "bright_clothing": False, "weather": "clear",
                "teams": 3, "note": ""}
DEMO = {
    "anchor": "Triund",
    "form": {**DEFAULT_FORM, "last_seen": "12:30", "now": "17:00", "experience": "novice", "weather": "fog",
             "note": "Left the Triund campsite towards Snowline Cafe; did not return."},
    "story": ("Simulated demonstration case - not a real incident. A trekker left the Triund campsite at 12:30 heading "
              "for Snowline Cafe and was reported missing at 17:00. Fog is an assumed condition for the demonstration. "
              "The terrain, trails and place names are real (Copernicus DEM, ESA WorldCover, OpenStreetMap); the "
              "missing person and the search outcomes are simulated."),
}
STATUS = {None: ("Searching", "#2F6B4F"), "FOUND": ("Person found", "#2F6B4F"),
          "TIME_EXHAUSTED": ("Operational period over", "#B7791F"), "AREA_CLEARED": ("Area covered", "#B7791F"),
          "NO_USEFUL_ACTION": ("No useful action left", "#B7791F")}


# ------------------------------------------------------------------ geometry helpers
@lru_cache(maxsize=2)
def grid_corners(rid=REGION):
    g = json.loads((MAPVIEW / "region" / rid / "grid.json").read_text(encoding="utf-8"))
    return np.array(g["lon"]), np.array(g["lat"])


def cell_center(cell, rid=REGION):
    lon, lat = grid_corners(rid)
    r, c = cell
    return [round(float(lon[r:r + 2, c:c + 2].mean()), 6), round(float(lat[r:r + 2, c:c + 2].mean()), 6)]


def boundary_segments(mask, rid=REGION):
    """Edges between cells inside and outside `mask`, as lon/lat line segments (for containment outlines)."""
    lon, lat = grid_corners(rid)
    n = mask.shape[0]
    m = np.pad(mask, 1)
    segs = []
    for r in range(n + 1):           # horizontal edges at corner row r
        diff = m[r, 1:-1] != m[r + 1, 1:-1]
        for c in np.nonzero(diff)[0]:
            segs.append([[lon[r, c], lat[r, c]], [lon[r, c + 1], lat[r, c + 1]]])
    for c in range(n + 1):           # vertical edges at corner column c
        diff = m[1:-1, c] != m[1:-1, c + 1]
        for r in np.nonzero(diff)[0]:
            segs.append([[lon[r, c], lat[r, c]], [lon[r + 1, c], lat[r + 1, c]]])
    return np.round(np.array(segs), 6).tolist() if segs else []


# ------------------------------------------------------------------ time and daylight
def sun_times(d: date, lat: float, lon: float, tz_hours: float = 5.5):
    """Astronomical sunrise and sunset (minutes after local midnight, flat horizon; NOAA approximation).
    Ridges hide the sun earlier in deep valleys, so real daylight can be shorter."""
    g = 2 * math.pi / 365 * (d.timetuple().tm_yday - 1)
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g)
                    - 0.040849 * math.sin(2 * g))
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    la = math.radians(lat)
    ha = math.degrees(math.acos(math.cos(math.radians(90.833)) / (math.cos(la) * math.cos(decl)) - math.tan(la) * math.tan(decl)))
    rise = 720 - 4 * (lon + ha) - eqt + tz_hours * 60
    sset = 720 - 4 * (lon - ha) - eqt + tz_hours * 60
    return rise, sset


def _minutes(hhmm):
    h, m = (int(x) for x in str(hhmm).split(":"))
    if not (0 <= h < 24 and 0 <= m < 60):
        raise ValueError(hhmm)
    return h * 60 + m


def elapsed_and_dark(last_seen, now, d: date, lat, lon):
    """Hours since last seen and the part of them in darkness (between sunset and sunrise)."""
    a, b = _minutes(last_seen), _minutes(now)
    if b < a:
        b += 24 * 60
    rise, sset = sun_times(d, lat, lon)
    # the three nights a window of up to 24 h can touch: last night, tonight, tomorrow night (each counted once)
    nights = ((sset - 1440, rise), (sset, 1440 + rise), (1440 + sset, 2880 + rise))
    dark = sum(max(0.0, min(b, hi) - max(a, lo)) for lo, hi in nights)
    return (b - a) / 60.0, dark / 60.0, rise, sset


def context_from_form(form, d: date = None):
    meta, _ = load_region(REGION)
    lon, lat = meta["center_lonlat"]
    hours, dark, rise, sset = elapsed_and_dark(form["last_seen"], form["now"], d or date.today(), lat, lon)
    ctx = MissionContext(hours_since_seen=max(hours, 0.25), dark_hours=dark,
                         age_group=form["age_group"] if form["age_group"] in AGE_GROUPS else "adult",
                         fitness=form["fitness"] if form["fitness"] in ("low", "average", "high") else "average",
                         experience=form["experience"] if form["experience"] in ("novice", "some", "experienced") else "some",
                         injured=bool(form["injured"]), shelter=bool(form["shelter"]), torch=bool(form["torch"]),
                         bright_clothing=bool(form["bright_clothing"]),
                         weather=form["weather"] if form["weather"] in ("clear", "rain", "fog", "snow") else "clear")
    return ctx, {"sunrise": rise, "sunset": sset}


def _hm(minutes):
    minutes %= 1440
    return f"{int(minutes // 60):02d}:{int(minutes % 60):02d}"


# ------------------------------------------------------------------ mission lifecycle
def anchor_cell(name):
    meta, _ = load_region(REGION)
    a = next(x for x in meta["anchors"] if x["name"] == name)
    return tuple(a["cell"])


def build_mission(lkp, form, seed=None):
    ctx, sun = context_from_form(form)
    teams = int(form.get("teams", 3)) if int(form.get("teams", 3)) in (1, 2, 3, 4) else 3
    cfg = replace(SimConfig(), n_teams=teams)
    seed = seed if seed is not None else (lkp[0] * 1000 + lkp[1]) * 7 + int(ctx.hours_since_seen * 10)
    sc = make_region_scenario(seed, REGION, cfg=cfg, lkp=lkp, context=ctx)
    sim = Simulation(sc, "bayesian", cfg)
    for i in range(cfg.n_teams):
        sim.agent.plan(i)            # show the first assignments before anyone moves
    _, _, comps = context_prior(sc.terrain, ctx)
    return {"sim": sim, "ctx": ctx, "comps": comps, "sun": sun, "form": dict(form, teams=teams), "seed": seed,
            "snap": None, "prior": sc.prior.copy(), "outside0": sc.outside, "evidence": []}


def report_external_search(m, cell):
    """Evidence entered by the coordinator: another party searched this cell and found nothing. Applied with the same
    Bayes update the agent uses for its own teams (spotting chance = this cell's pd)."""
    sim = m["sim"]
    t, b = sim.scenario.terrain, sim.agent.belief
    if not t.reachable[cell]:
        return
    before, out_before = float(b.p[cell]), float(b.outside)
    b.update_not_found(cell, float(t.pd[cell]))
    m["evidence"].append({"t": float(sim.t), "cell": [int(cell[0]), int(cell[1])], "square": ref(*segment_of(cell)),
                          "pd": float(t.pd[cell]), "p_before": before, "p_after": float(b.p[cell]),
                          "outside_before": out_before, "outside_after": float(b.outside)})


def search_log(m, limit=60):
    sim = m["sim"]
    rows = [{"t": float(s["t"]), "team": int(s["team"]) + 1, "square": ref(*segment_of((s["r"], s["c"]))),
             "found": bool(s["found"])} for s in sim.trace[1:]]
    per_team = {}
    for r_ in rows:
        per_team[r_["team"]] = per_team.get(r_["team"], 0) + 1
    rows.sort(key=lambda r_: -r_["t"])          # teams act asynchronously; show strictly newest first
    return {"recent": rows[:limit], "per_team": per_team, "total": len(rows), "evidence": m.get("evidence", [])[::-1]}


def snapshot(m):
    sim = m["sim"]
    return {"p": sim.agent.belief.p.copy(), "outside": sim.agent.belief.outside, "t": sim.t,
            "searched": len({(s["r"], s["c"]) for s in sim.trace})}


def what_changed(m):
    snap, sim = m.get("snap"), m["sim"]
    if not snap:
        return None
    p0, p1 = segment_probs(snap["p"]), segment_probs(sim.agent.belief.p)
    d = p1 - p0
    drop, gain = np.unravel_index(int(np.argmin(d)), d.shape), np.unravel_index(int(np.argmax(d)), d.shape)
    searched = len({(s["r"], s["c"]) for s in sim.trace}) - snap["searched"]
    return {"minutes": round(sim.t - snap["t"]), "new_cells": searched, "km2": searched * 0.01,
            "drop": {"square": ref(*drop), "from": float(p0[drop]), "to": float(p1[drop])},
            "gain": {"square": ref(*gain), "from": float(p0[gain]), "to": float(p1[gain])},
            "outside_from": snap["outside"], "outside_to": sim.agent.belief.outside}


# ------------------------------------------------------------------ the state sent to the browser
def mission_state(stage, lkp, form, m=None, selected=None, playing=False, reveal=False):
    meta, _ = load_region(REGION)
    st = {"stage": stage, "region": REGION, "lkp": list(lkp) if lkp else None,
          "lkp_lonlat": cell_center(lkp) if lkp else None, "base": meta["base_cell"],
          "base_lonlat": cell_center(tuple(meta["base_cell"])), "form": form, "demo_story": DEMO["story"],
          "age_groups": {k: v[1] for k, v in AGE_GROUPS.items()}, "playing": bool(playing)}
    if lkp:
        meta_l = meta["center_lonlat"]
        try:
            hours, dark, rise, sset = elapsed_and_dark(form["last_seen"], form["now"], date.today(), meta_l[1], meta_l[0])
            st["timing"] = {"hours": hours, "dark": dark, "sunrise": _hm(rise), "sunset": _hm(sset)}
        except (ValueError, KeyError):
            st["timing"] = None
    if m is None:
        return st
    sim = m["sim"]
    t = sim.scenario.terrain
    b = sim.agent.belief
    p = b.p
    n = t.size
    cum = containment_map(p)
    cls = np.where((cum <= 0.5) & (p > 0), 2, np.where((cum <= 0.8) & (p > 0), 1, 0))
    # the cell that crosses each threshold belongs to the set (smallest set reaching the mass)
    for mass, val in ((0.5, 2), (0.8, 1)):
        above = (cum > mass) & (p > 0)
        if above.any():
            first = np.unravel_index(int(np.argmin(np.where(above, cum, np.inf))), cum.shape)
            if (cum - p)[first] < mass:
                cls[first] = max(cls[first], val)
    seg = segment_probs(p)
    seg_cls = classify(seg)
    lon, lat = grid_corners()
    squares = []
    for (sr, sc_), v in np.ndenumerate(seg):
        if seg_cls[sr, sc_] >= 1 or v >= np.sort(seg.ravel())[-8]:
            squares.append({"ref": ref(sr, sc_), "p": float(v), "cls": int(seg_cls[sr, sc_]),
                            "lonlat": [round(float(lon[sr * SEG:(sr + 1) * SEG + 1, sc_ * SEG:(sc_ + 1) * SEG + 1].mean()), 6),
                                       round(float(lat[sr * SEG:(sr + 1) * SEG + 1, sc_ * SEG:(sc_ + 1) * SEG + 1].mean()), 6)]})
    searched_counts = {}
    for s in sim.trace:
        searched_counts[(s["r"], s["c"])] = searched_counts.get((s["r"], s["c"]), 0) + 1
    teams = []
    for i in range(sim.cfg.n_teams):
        pos = tuple(sim.agent.pos[i])
        route = [pos] + [tuple(x) for x in sim.agent.paths[i]]
        teams.append({"n": i + 1, "lonlat": cell_center(pos), "route": [cell_center(x) for x in route] if len(route) > 1 else [],
                      "active": bool(sim.active[i]) and not sim.done})
    label, color = STATUS.get(sim.outcome, (str(sim.outcome).replace("_", " ").title(), "#B7791F"))
    found = None
    if sim.outcome == "FOUND":
        f = (sim.trace[-1]["r"], sim.trace[-1]["c"])
        found = {"lonlat": cell_center(f), "square": ref(*segment_of(f)), "t": float(sim.found_time)}
    expl = assignment_explanations(sim)
    assigned = sorted([e for e in expl if e["state"] == "assigned"], key=lambda e: e["T"])
    km = t.cfg.cell_m / 1000.0
    a50 = containment_area_km2(p, 0.5, km) if p.sum() >= 0.5 else None
    a80 = containment_area_km2(p, 0.8, km) if p.sum() >= 0.8 else None
    elapsed = sim.found_time if sim.outcome == "FOUND" else min(sim.t, sim.cfg.t_max)
    st.update({
        "n": n, "p": np.round(p.ravel(), 7).tolist(), "pmax": float(p.max()), "cls": cls.ravel().astype(int).tolist(),
        "contain50": boundary_segments(cls == 2), "contain80": boundary_segments(cls >= 1),
        "squares": squares, "searched": sorted(int(r * n + c) for (r, c) in searched_counts),
        "teams": teams, "found": found, "person": cell_center(sim.env._person) if reveal else None,
        "status": label, "status_color": color, "elapsed": float(elapsed), "t_max": float(sim.cfg.t_max),
        "done": bool(sim.done), "started": bool(len(sim.trace) > 0 and sim.t > 0),
        "summary": {"a50": a50, "a80": a80, "outside": float(b.outside), "outside0": float(m["outside0"]),
                    "pos": float(b.pos_cum), "searched_km2": len(searched_counts) * km * km,
                    "reach_km2": float(t.reachable.sum()) * km * km},
        "explanations": expl, "next": assigned[0] if assigned and not sim.done else None,
        "routes": route_shares(t, p, top=5), "effects": effects_summary(m["ctx"]),
        "stay_share": float(m["comps"]["stay_share"]), "walk_hours": float(m["comps"]["walk_hours"]),
        "speed": float(m["comps"]["speed"]), "profile_name": m["comps"]["profile"].name,
        "changed": what_changed(m),
        "selected": (cell_explanation(t, b, m["prior"], m["comps"], tuple(selected), searched_counts, m["outside0"])
                     if selected else None),
        "sun": {"sunrise": _hm(m["sun"]["sunrise"]), "sunset": _hm(m["sun"]["sunset"])},
        "log": search_log(m),
    })
    ext = {tuple(e["cell"]) for e in m.get("evidence", [])}
    st["searched_ext"] = sorted(int(r * n + c) for (r, c) in ext)
    return st


def mapview(state, key="mission_map"):
    return _component(state=state, key=key, default=None)
