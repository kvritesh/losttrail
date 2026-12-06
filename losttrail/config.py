"""Configuration and lost-person profiles."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    """Lost-person behaviour profile.

    Distance from the last known point (LKP) is modelled as LogNormal(ln(median), sigma).
    Affinities multiply the prior for cells with that feature.
    Values are illustrative, inspired by lost-person behaviour research (Koester, ISRID);
    they are not exact database figures.
    """
    name: str
    median_km: float
    sigma: float
    trail_affinity: float
    river_affinity: float
    steep_affinity: float


PROFILES = {
    "child": Profile("child", median_km=0.8, sigma=0.6, trail_affinity=1.3, river_affinity=1.2, steep_affinity=0.4),
    "hiker": Profile("hiker", median_km=1.5, sigma=0.6, trail_affinity=2.0, river_affinity=1.5, steep_affinity=0.3),
    "elderly": Profile("elderly", median_km=0.6, sigma=0.5, trail_affinity=1.0, river_affinity=1.3, steep_affinity=0.2),
}


@dataclass(frozen=True)
class SimConfig:
    size: int = 50              # grid is size x size cells
    cell_m: float = 100.0       # cell edge length in metres
    t_max: float = 480.0        # time budget (minutes) = one 8 h operational period
    n_teams: int = 3            # search teams sharing one belief map
    k_candidates: int = 12      # shortlist size for utility evaluation
    pos_stop: float = 0.95      # stop when cumulative POS reaches this ("area cleared")
    pd_cap: float = 0.95        # detection probability never reaches 1
    utility_eps: float = 1e-7   # stop if no action has meaningful utility
    cliff_percentile: float = 95.0  # steepest 5 % of cells are impassable cliffs
    river_penalty_min: float = 10.0  # extra minutes to cross a river cell (no penalty on a trail ford)

    # --- Bayesian agent design options (alternatives exist for the ablation study) ---
    candidates: str = "travel"       # "travel": shortlist top-K by P*pd AND top-K by P*pd/T (Dijkstra); "prob": P*pd only
    utility: str = "rate"            # "rate": expected detections per minute; "greedy": most probable cell, ignore travel
    detection_model: str = "bayes"   # "bayes": imperfect detection (pd < 1); "naive": assume pd = 1 (cells eliminated)
    coordination: str = "discount"   # "discount": cells planned by other teams x (1 - pd); "exclude": set to zero
    prior_terrain: bool = True       # False: distance-only prior (ignores trails, rivers, slopes, vegetation)
