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

from .figures import searched_mask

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


def terrain_view(sim, selected=None, reveal=False, key="terrain3d", height=700):
    """Render the 3D view. Returns the component value: {"r", "c", "nonce"} after a click, {"error", ...} if the
    browser cannot show 3D, or None."""
    return _component(**terrain_args(sim, selected, reveal, height), key=key, default=None)
