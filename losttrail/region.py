"""Real-terrain regions: load a prebuilt region (scripts/build_region.py) into the agent's existing Terrain.

The agent, belief update, pathfinding and simulation are unchanged: a region only supplies real elevation, slope,
land cover, trails/roads, streams and passability on the same 100 m grid representation the synthetic terrain uses.
"""
import json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from .behaviour import MissionContext, condition_factors, context_prior, profile_for
from .belief import build_prior, sample_person, true_profile
from .config import PROFILES, SimConfig
from .simulation import Scenario
from .terrain import VEG_BUILT, Terrain

REGIONS_DIR = Path(__file__).resolve().parent.parent / "data" / "regions"
STREAM_PENALTY_MIN = 3.0     # crossing a mapped mountain stream (assumption; the synthetic model uses 10 min for rivers)
LKP_MIN_ELEVATION_M = 2100   # simulated last-seen points: on mapped trails above the Galu Devi trailhead
TRAIL_MAX_SLOPE_DEG = 20.0   # mapped trails and roads switchback, so their walking gradient is below the hillside slope


@lru_cache(maxsize=4)
def load_region(rid: str = "triund"):
    folder = REGIONS_DIR / rid
    meta = json.loads((folder / "region.json").read_text(encoding="utf-8"))
    arrays = dict(np.load(folder / "model.npz"))
    return meta, arrays


def region_terrain(rid: str = "triund", cfg: SimConfig = SimConfig(), lkp=None, time_factor=1.0, sweep_factor=1.0):
    meta, a = load_region(rid)
    tcfg = replace(cfg, river_penalty_min=STREAM_PENALTY_MIN)
    base = tuple(meta["base_cell"])
    on_path = a["trail"] | a["road"]
    slope = np.where(on_path, np.minimum(a["slope_deg"], TRAIL_MAX_SLOPE_DEG), a["slope_deg"]).astype(float)
    t = Terrain(tcfg, a["elevation"].astype(float), slope, a["landcover"].astype(int),
                a["stream"] | a["river"], a["trail"] | a["road"], a["passable"].copy(), a["reachable"].copy(),
                base, base, time_factor=float(time_factor), sweep_factor=float(sweep_factor))
    t.region, t.meta = rid, meta
    t.slope_hillside = a["slope_deg"]          # measured hillside slope (the model caps it on trails, see above)
    t.road, t.cliff, t.glacier = a["road"], a["cliff"], a["glacier"]
    t.trail_only, t.stream = a["trail"], a["stream"]
    t.built_or_road = (a["landcover"] == VEG_BUILT) | a["road"]
    t.route_names, t.route_masks = a.get("route_names"), a.get("route_masks")
    if lkp is not None:
        t.lkp = snap_to_reachable(t, lkp)
    return t


def snap_to_reachable(terrain, cell):
    if terrain.reachable[cell]:
        return (int(cell[0]), int(cell[1]))
    reach = np.argwhere(terrain.reachable)
    i = int(np.argmin((reach[:, 0] - cell[0]) ** 2 + (reach[:, 1] - cell[1]) ** 2))
    return (int(reach[i][0]), int(reach[i][1]))


def lkp_candidates(terrain):
    """Cells where a simulated hiker may plausibly be last seen: mapped trails (not roads or villages), reachable,
    above the trailhead."""
    m = terrain.trail_only & ~terrain.built_or_road & terrain.reachable & (terrain.elevation >= LKP_MIN_ELEVATION_M)
    return np.argwhere(m)


def make_region_scenario(seed: int, rid: str = "triund", profile: str = "hiker", mismatch: float = 0.0,
                         cfg: SimConfig = SimConfig(), lkp=None, context: MissionContext = None) -> Scenario:
    """A paired, reproducible scenario on real terrain. The person is simulated; the terrain is real.

    context=None  -> the original model (nominal profile prior), exactly as on synthetic terrain.
    context given -> the opt-in v3 model: the hidden person AND the agent use the context prior (time limit,
                     stayed-put, outside share); `mismatch` makes the person wander further than the agent assumes.
    """
    s_lkp, s_person, s_detect = np.random.SeedSequence([seed, 2026, 91]).spawn(3)
    tf, sf = condition_factors(context) if context else (1.0, 1.0)
    terrain = region_terrain(rid, cfg, time_factor=tf, sweep_factor=sf)
    if lkp is None:
        cand = lkp_candidates(terrain)
        terrain.lkp = tuple(int(v) for v in cand[np.random.default_rng(s_lkp).integers(len(cand))])
    else:
        terrain.lkp = snap_to_reachable(terrain, lkp)
    rng = np.random.default_rng(s_person)
    if context is None:
        prof = PROFILES[profile]
        person = sample_person(terrain, prof, rng, mismatch)
        prior, outside = build_prior(terrain, prof), 0.0
    else:
        nominal = profile_for(context)
        p_true, _, _ = context_prior(terrain, context, true_profile(nominal, mismatch))
        idx = rng.choice(p_true.size, p=p_true.ravel())   # simulated people are inside the area by construction
        person = (int(idx // terrain.size), int(idx % terrain.size))
        prior, outside, _ = context_prior(terrain, context, nominal)
        profile = nominal.name
    return Scenario(seed, profile, mismatch, terrain, person, prior, int(s_detect.generate_state(1)[0]), outside)
