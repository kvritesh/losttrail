"""Explanations for real-terrain missions, computed from the model's own quantities (nothing is invented).

cell_explanation       - why a cell has its probability: distance, terrain preferences, walking-time limit,
                         stayed-put share, searches so far; how it compares with its neighbours
assignment_explanations- why the agent sent each team where it did: U = sum(P*pd along the A* route) / walking time,
                         compared with the runner-up and with the single most probable reachable cell
route_shares           - share of the current probability within ~100 m of each named mapped route
"""
import math

import numpy as np
from scipy.ndimage import binary_dilation

from .regions import ref, segment_of, segment_probs
from .terrain import VEG_NAMES

COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def _bearing(origin, cell):
    dy, dx = origin[0] - cell[0], cell[1] - origin[1]
    if dx == 0 and dy == 0:
        return ""
    return COMPASS[int(((math.degrees(math.atan2(dx, dy)) + 360) % 360 + 22.5) // 45) % 8]


def cell_explanation(terrain, belief, prior, comps, cell, searched_counts=None, outside0=0.0):
    """Everything the panel says about one 100 m cell. `comps` are the components returned by context_prior
    (None for the original model)."""
    r, c = cell
    n = terrain.size
    km = terrain.cfg.cell_m / 1000.0
    p = belief.p
    nb = p[max(r - 1, 0):r + 2, max(c - 1, 0):c + 2]
    neigh_mean = float((nb.sum() - p[cell]) / max(nb.size - 1, 1))
    reach = terrain.reachable
    rank = int((p[reach] > p[cell]).sum()) + 1
    lkp = terrain.lkp
    dist = math.hypot(r - lkp[0], c - lkp[1]) * km
    out = {
        "cell": [int(r), int(c)], "square": ref(*segment_of(cell)),
        "p": float(p[cell]), "p_prior": float(prior[cell] * (1 - outside0)),
        "square_p": float(segment_probs(p)[segment_of(cell)]),
        "neighbour_mean": neigh_mean, "rank": rank, "n_reachable": int(reach.sum()),
        "elevation_m": float(terrain.elevation[cell]),
        "slope_deg": float(getattr(terrain, "slope_hillside", terrain.slope_deg)[cell]),
        "walk_slope_deg": float(terrain.slope_deg[cell]),
        "landcover": VEG_NAMES[int(terrain.veg[cell])],
        "trail": bool(getattr(terrain, "trail_only", terrain.trail)[cell]),
        "road": bool(getattr(terrain, "road", np.zeros_like(terrain.trail))[cell]),
        "stream": bool(terrain.river[cell]), "passable": bool(terrain.passable[cell]),
        "reachable": bool(reach[cell]), "dist_km": dist, "bearing": _bearing(lkp, cell),
        "pd": float(terrain.pd[cell]), "searched": int((searched_counts or {}).get((r, c), 0)),
        "factors": [],
    }
    if not reach[cell]:
        out["factors"].append(("Unreachable", "Cut off by cliffs or water from the trailhead, so the model gives it 0."))
        return out
    if comps is not None:
        D, A, g = comps["D"], comps["A"], comps["g"]
        out["walk_h"] = float(comps["tau_h"][cell]) if np.isfinite(comps["tau_h"][cell]) else None
        out["factors"].append(("Distance", f"{dist:.1f} km {out['bearing']} of the last-seen point; the distance term is "
                                           f"{D[cell] / D[reach].max():.0%} of its peak for this profile."))
        why = []
        prof = comps["profile"]
        if out["trail"] or out["road"]:
            why.append(f"on a mapped {'road' if out['road'] else 'trail'} (x{prof.trail_affinity:.1f})")
        if binary_dilation(terrain.river)[cell] and not terrain.trail[cell]:
            why.append(f"near a stream (x{prof.river_affinity:.1f})")
        if terrain.slope_deg[cell] > 25:
            why.append(f"steep ground, {terrain.slope_deg[cell]:.0f} deg (x{prof.steep_affinity:.1f})")
        if getattr(terrain, "built_or_road", None) is not None and terrain.built_or_road[cell]:
            why.append("road or village (x0.2: a person who reaches one is usually no longer missing)")
        out["factors"].append(("Terrain", "; ".join(why) if why else "no special terrain preference applies (x1)"))
        if out["walk_h"] is not None:
            out["factors"].append(("Walking time", f"about {out['walk_h']:.1f} h from the last-seen point at the person's "
                                                   f"speed; they could have walked ~{comps['walk_hours']:.1f} h, so the "
                                                   f"time limit keeps {g[cell]:.0%} of this cell's weight."))
        S = comps["S"]
        stay_part = comps["stay_share"] * S[cell]
        if stay_part > 1e-12:
            out["factors"].append(("Stayed put", f"{comps['stay_share']:.0%} of the probability is a 'stayed near the "
                                                 f"last-seen point' share; it contributes here."))
    else:
        out["factors"].append(("Distance", f"{dist:.1f} km {out['bearing']} of the last-seen point."))
    if out["searched"]:
        out["factors"].append(("Searched", f"searched {out['searched']}x with a {out['pd']:.0%} chance of spotting the "
                                           f"person each time, so its probability fell and moved to unsearched ground."))
    return out


def assignment_explanations(sim):
    """One explanation per team from the agent's own ranked candidates (BayesianSearchAgent.decisions)."""
    agent, t = sim.agent, sim.scenario.terrain
    decisions = getattr(agent, "decisions", {})
    p = agent.belief.p
    out = []
    for team in range(sim.cfg.n_teams):
        cands = decisions.get(team) or []
        target = agent.targets[team]
        if sim.done or not sim.active[team]:
            out.append({"team": team + 1, "state": "stood down"})
            continue
        if not cands or target is None:
            out.append({"team": team + 1, "state": "re-planning"})
            continue
        best = cands[0]
        e = {"team": team + 1, "state": "assigned", "square": ref(*segment_of(best["cell"])), "cell": list(best["cell"]),
             "P": best["P"], "pd": best["pd"], "T": best["T"], "gain": best["gain"], "U": best["U"],
             "alternatives": []}
        for alt in cands[1:3]:
            ratio = alt["U"] / best["U"] if best["U"] > 0 else 0
            reason = ("more probable but farther" if alt["P"] > best["P"] and alt["T"] > best["T"]
                      else "less probable" if alt["P"] < best["P"] and alt["T"] >= best["T"]
                      else "slower to reach" if alt["T"] > best["T"]
                      else "less to find along its route")
            e["alternatives"].append({"square": ref(*segment_of(alt["cell"])), "P": alt["P"], "T": alt["T"],
                                      "U_ratio": ratio, "reason": reason})
        # the most probable candidate the agent evaluated (what a "go to the hottest spot" rule would choose),
        # scored by the agent itself at decision time with the same coordination discount
        hot = max(cands, key=lambda d: (d["P"] * d["pd"], -d["T"]))
        if tuple(hot["cell"]) != tuple(best["cell"]):
            e["hottest"] = {"square": ref(*segment_of(hot["cell"])), "P": hot["P"], "T": hot["T"],
                            "U_ratio": hot["U"] / best["U"] if best["U"] > 0 else 0}
        out.append(e)
    return out


def route_shares(terrain, p, top=5):
    names = getattr(terrain, "route_names", None)
    masks = getattr(terrain, "route_masks", None)
    if names is None or masks is None or len(names) == 0:
        return []
    rows = []
    for name, m in zip(names, masks):
        near = binary_dilation(m)
        rows.append({"name": str(name), "share": float(p[near].sum()), "cells": int(m.sum())})
    rows.sort(key=lambda d: -d["share"])
    return rows[:top]
