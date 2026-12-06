"""Seeded procedural terrain: elevation, slope, cliffs, vegetation, rivers, trails.

Also derives the per-cell travel time (Tobler's hiking function) and the
detection probability (Koopman's random-search formula) used by the agents.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter, label

from .config import SimConfig

VEG_OPEN, VEG_FOREST, VEG_DENSE = 0, 1, 2
# Classes 3-6 occur only in real-terrain regions (from ESA WorldCover); the synthetic generator uses 0-2, whose
# values are unchanged. Values for 3-6 are documented model assumptions (docs/model_v3.md).
VEG_BARE, VEG_SNOW, VEG_BUILT, VEG_WATER = 3, 4, 5, 6
VEG_NAMES = ("open", "forest", "dense", "bare/rock", "snow/ice", "built-up", "water")
SWEEP_WIDTH_M = np.array([160.0, 70.0, 35.0, 160.0, 160.0, 60.0, 160.0])  # sweep width W per vegetation class
VEG_TIME_MULT = np.array([1.0, 1.4, 2.0, 1.3, 1.8, 1.0, 1.0])            # vegetation/ground slows walking
TRAIL_TIME_MULT = 0.7                            # trails are faster


@dataclass
class Terrain:
    cfg: SimConfig
    elevation: np.ndarray
    slope_deg: np.ndarray
    veg: np.ndarray
    river: np.ndarray
    trail: np.ndarray
    passable: np.ndarray
    reachable: np.ndarray
    base: tuple
    lkp: tuple
    t_cell: np.ndarray = field(init=False)   # minutes to cross 100 m of this cell
    penalty: np.ndarray = field(init=False)  # extra minutes when entering this cell
    pd: np.ndarray = field(init=False)       # detection probability of one pass
    t_min: float = field(init=False)
    # Optional condition factors (real-terrain missions). 1.0 reproduces the original model exactly.
    time_factor: float = 1.0     # weather slows everyone's walking (x minutes per cell)
    sweep_factor: float = 1.0    # weather, light and clothing change how far searchers can spot a person (x W)

    def __post_init__(self):
        self.recompute()

    @property
    def size(self) -> int:
        return self.elevation.shape[0]

    def recompute(self):
        km = self.cfg.cell_m / 1000.0
        # Tobler's hiking function, using the cell's slope magnitude (direction ignored).
        speed = 6.0 * np.exp(-3.5 * (np.tan(np.radians(self.slope_deg)) + 0.05))  # km/h
        t = km / speed * 60.0 * VEG_TIME_MULT[self.veg]
        if self.time_factor != 1.0:
            t = t * self.time_factor
        t = np.where(self.trail, t * TRAIL_TIME_MULT, t)
        self.t_cell = t
        self.penalty = np.where(self.river & ~self.trail, self.cfg.river_penalty_min, 0.0)
        # Koopman: pd = 1 - exp(-W L / A), with L = cell edge and A = cell area.
        pd = 1.0 - np.exp(-SWEEP_WIDTH_M[self.veg] * self.sweep_factor / self.cfg.cell_m)
        self.pd = np.minimum(pd, self.cfg.pd_cap)
        self.t_min = float(t[self.passable].min())
        # Python lists make the A* inner loop much faster than numpy scalar indexing.
        self._passable_l = self.passable.tolist()
        self._t_l = self.t_cell.tolist()
        self._pen_l = self.penalty.tolist()
        self._graph = None  # sparse graph for Dijkstra, built lazily


def _noise(rng, n, octaves):
    field_ = np.zeros((n, n))
    for sigma, weight in octaves:
        field_ += weight * gaussian_filter(rng.standard_normal((n, n)), sigma, mode="reflect")
    field_ -= field_.min()
    return field_ / field_.max()


def _trace_river(elev, start, max_len):
    n = elev.shape[0]
    r, c = start
    cells, seen = [], set()
    for _ in range(max_len):
        cells.append((r, c))
        seen.add((r, c))
        if r in (0, n - 1) or c in (0, n - 1):
            break
        nbrs = [(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                if (dr or dc) and (r + dr, c + dc) not in seen]
        if not nbrs:
            break
        r, c = min(nbrs, key=lambda p: elev[p])  # steepest descent (or lowest exit from a pit)
    return cells


def _edge_cells(n):
    return [(0, i) for i in range(n)] + [(n - 1, i) for i in range(n)] + \
           [(i, 0) for i in range(1, n - 1)] + [(i, n - 1) for i in range(1, n - 1)]


def generate_terrain(seed: int, cfg: SimConfig = SimConfig()) -> Terrain:
    from .pathfinding import astar_grid  # local import to avoid a cycle

    rng = np.random.default_rng(seed)
    n = cfg.size
    elev = _noise(rng, n, [(8, 1.0), (4, 0.5), (2, 0.25)]) * 600.0
    gy, gx = np.gradient(elev, cfg.cell_m)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))

    veg_field = _noise(rng, n, [(5, 1.0), (2, 0.4)])
    veg = np.full((n, n), VEG_FOREST)
    veg[veg_field < 0.35] = VEG_OPEN
    veg[veg_field > 0.65] = VEG_DENSE

    river = np.zeros((n, n), bool)
    high = np.argwhere(elev > np.percentile(elev, 85))
    for idx in rng.choice(len(high), size=2, replace=False):
        for cell in _trace_river(elev, tuple(high[idx]), max_len=3 * n):
            river[cell] = True

    passable = slope < np.percentile(slope, cfg.cliff_percentile)
    passable |= river  # rivers are slow to cross, never impassable

    # Base camp: a passable edge cell (a road-head) chosen at random.
    edges = [e for e in _edge_cells(n) if passable[e]]
    base = edges[rng.integers(len(edges))]
    labels, _ = label(passable)  # 4-connectivity matches A*'s no-corner-cutting rule
    reachable = labels == labels[base]

    # Last known point: a reachable cell in the central region.
    lo, hi = int(n * 0.3), int(n * 0.7)
    central = [tuple(p) for p in np.argwhere(reachable[lo:hi, lo:hi]) + lo]
    if reachable.sum() < 0.5 * passable.sum() or not central:
        # Rare: base camp landed in an isolated pocket. Move it to an edge cell of the largest region.
        main = np.argmax(np.bincount(labels.ravel())[1:]) + 1
        edges = [e for e in edges if labels[e] == main]
        base = edges[rng.integers(len(edges))]
        reachable = labels == main
        central = [tuple(p) for p in np.argwhere(reachable[lo:hi, lo:hi]) + lo]
    lkp = central[rng.integers(len(central))]

    # Trails follow gentle ground: base -> LKP -> a far trailhead.
    far = [e for e in _edge_cells(n) if reachable[e]]
    far.sort(key=lambda e: -np.hypot(e[0] - base[0], e[1] - base[1]))
    trailhead2 = far[rng.integers(max(1, len(far) // 4))]
    trail_cost = 1.0 + (slope / 10.0) ** 2
    trail = np.zeros((n, n), bool)
    for a, b in ((base, lkp), (lkp, trailhead2)):
        path, _ = astar_grid(passable, trail_cost, np.zeros((n, n)), a, b, t_min=1.0)
        for cell in path or []:
            trail[cell] = True
    veg[trail] = VEG_OPEN

    return Terrain(cfg, elev, slope, veg, river, trail, passable, reachable, base, lkp)
