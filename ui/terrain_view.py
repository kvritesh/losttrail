"""3D terrain view: sends LostTrail's real terrain and Bayesian belief to the Three.js component in ui/terrain3d.

Everything drawn in 3D is derived from the simulation: the elevation grid the agent walks on (shown with a
visual-only vertical exaggeration), the containment field of the current belief (red = smallest area holding
50 % of the probability, amber = next 30 %), the searched cells, the teams and their targets.
"""
import zlib
from pathlib import Path

import numpy as np
import streamlit.components.v1 as components

from losttrail.belief import containment_map
from losttrail.regions import SEG, ref, segment_probs

from losttrail.belief import containment_area_km2
from losttrail.pathfinding import step_cost
from losttrail.regions import segment_of

from .components import STATUS, elapsed, technical_details, what_changed
from .figures import searched_mask, segment_table

_component = components.declare_component("losttrail_terrain3d", path=str(Path(__file__).parent / "terrain3d"))


def trace_paths(mask):
    """Order the cells of a river or trail mask into connected polylines (8-neighbour chains) for smooth drawing.
    Branches start a new polyline that begins at the cell it branches from, so drawn lines stay connected."""
    cells = {(int(r), int(c)) for r, c in np.argwhere(mask)}
    unvisited = set(cells)

    def nbrs(p, pool):
        return [(p[0] + dr, p[1] + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                if (dr or dc) and (p[0] + dr, p[1] + dc) in pool]

    paths = []
    while unvisited:
        start = min(unvisited, key=lambda p: (len(nbrs(p, unvisited)), p))
        path, cur = [start], start
        unvisited.discard(start)
        joined = [q for q in nbrs(start, cells) if q not in unvisited and q != start]
        if joined:
            path.insert(0, joined[0])
        while True:
            cand = sorted(nbrs(cur, unvisited), key=lambda q: (abs(q[0] - cur[0]) + abs(q[1] - cur[1]), q))
            if not cand:
                break
            cur = cand[0]
            path.append(cur)
            unvisited.discard(cur)
        if len(path) >= 2:
            paths.append([list(p) for p in path])
    return paths


def terrain_args(sim, selected=None, reveal=False, height=700):
    t, sc = sim.scenario.terrain, sim.scenario
    p = sim.agent.belief.p
    searched = searched_mask(sim)
    seg_p = segment_probs(p)
    n = seg_p.shape[0]
    found = [int(sim.trace[-1]["r"]), int(sim.trace[-1]["c"])] if sim.outcome == "FOUND" else None
    targets = [[int(tg[0]), int(tg[1])] if (tg is not None and sim.agent.paths[i] and not sim.done) else None
               for i, tg in enumerate(sim.agent.targets)]
    return {
        "terrain_sig": int(zlib.crc32(t.elevation.tobytes())),
        "elev": np.round(t.elevation, 1).tolist(), "slope": np.round(t.slope_deg, 1).tolist(),
        "veg": t.veg.astype(int).tolist(), "river": t.river.astype(int).tolist(),
        "trail": t.trail.astype(int).tolist(), "passable": t.passable.astype(int).tolist(),
        "rivers": trace_paths(t.river), "trails": trace_paths(t.trail),
        "cum": np.round(containment_map(p), 4).tolist(), "srch": searched.astype(int).tolist(),
        "seg": {"p": np.round(seg_p, 5).tolist(),
                "srch": np.round(segment_probs(searched.astype(float)) / SEG ** 2, 3).tolist(),
                "ref": [[ref(r, c) for c in range(n)] for r in range(n)]},
        "lkp": [int(t.lkp[0]), int(t.lkp[1])],
        "teams": [[int(q[0]), int(q[1])] for q in sim.agent.pos], "targets": targets,
        "found": found, "person": [int(sc.person[0]), int(sc.person[1])] if reveal else None,
        "selected": [int(selected[0]), int(selected[1])] if selected else None, "height": height,
    }


def team_rows(sim):
    """Each team's current assignment from the agent's plan: destination square, its chance and the walking time."""
    t, seg_p, rows = sim.scenario.terrain, segment_probs(sim.agent.belief.p), []
    for i, pos in enumerate(sim.agent.pos):
        target, path = sim.agent.targets[i], sim.agent.paths[i]
        if sim.done or not sim.active[i]:
            rows.append({"n": i + 1, "state": "stood down"})
            continue
        if target is None or not path:
            rows.append({"n": i + 1, "state": "re-planning"})
            continue
        eta, prev = 0.0, pos
        for cell in path:
            eta += step_cost(t, prev, cell)
            prev = cell
        seg = segment_of(target)
        rows.append({"n": i + 1, "state": "assigned", "ref": ref(*seg), "p": float(seg_p[seg]), "eta": float(eta)})
    return rows


def panel_state(sim, profile, teams, playing=False, lkp_moved=False, selected_cell=None, snap=None, history_html=""):
    """Everything the briefing panel shows, computed here from the simulation (the browser only lays it out)."""
    t, p = sim.scenario.terrain, sim.agent.belief.p
    km = sim.cfg.cell_m / 1000
    label, color = STATUS[sim.outcome]
    reach = float(t.reachable.sum() * km ** 2)
    a50, a80 = float(containment_area_km2(p, 0.5, km)), float(containment_area_km2(p, 0.8, km))
    rows = team_rows(sim)
    assigned = [r for r in rows if r["state"] == "assigned"]
    selected = None
    if selected_cell:
        seg = segment_of(selected_cell)
        sq = {(r["r"], r["c"]): r for r in segment_table(sim)}[seg]
        cum = float(containment_map(p)[selected_cell])
        selected = {"ref": sq["ref"], "p": sq["p"], "p0": sq["p0"], "cls": ["Low", "Medium", "High"][sq["cls"]],
                    "dist": sq["dist_km"], "dir": sq["dir"], "searched": sq["searched"], "forest": sq["forest"],
                    "spot": "red" if cum <= 0.5 else "amber" if cum <= 0.8 else "outside",
                    "is_lkp": seg == segment_of(t.lkp)}
    found = None
    if sim.outcome == "FOUND":
        f = (sim.trace[-1]["r"], sim.trace[-1]["c"])
        found = {"ref": ref(*segment_of(f)), "t": float(sim.found_time)}
    return {"status": label, "status_color": color, "elapsed": float(elapsed(sim)), "t_max": float(sim.cfg.t_max),
            "profile": str(profile), "teams": int(teams), "lkp_ref": ref(*segment_of(t.lkp)),
            "lkp_moved": bool(lkp_moved), "playing": bool(playing), "done": bool(sim.done),
            "started": len(sim.trace) > 1, "found": found, "time_up": sim.outcome == "TIME_EXHAUSTED",
            "prob": {"a50": a50, "a30": max(0.0, a80 - a50), "a20": max(0.0, reach - a80), "reach": reach},
            "coverage": {"searched": len({(s["r"], s["c"]) for s in sim.trace}) * km ** 2, "reach": reach,
                         "pos": float(sim.agent.belief.pos_cum)},
            "next": min(assigned, key=lambda r: r["eta"]) if assigned and not sim.done else None,
            "is_bayes": sim.agent.name == "bayesian", "team_rows": rows, "selected": selected,
            "change_html": what_changed(snap, sim), "tech_html": technical_details(sim), "history_html": history_html}


def terrain_view(sim, selected=None, reveal=False, key="terrain3d", height=700, panel=None):
    """Render the Search screen component (3D map + briefing panel). Returns its value: {"action", ..., "nonce"} after a
    user action, {"error", ...} if the browser cannot show 3D, or None."""
    return _component(**terrain_args(sim, selected, reveal, height), panel=panel, key=key, default=None)
