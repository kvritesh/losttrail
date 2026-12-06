"""Paired experiments on REAL terrain (Triund, Himachal Pradesh). The terrain is real; the missing person is simulated.

    python -m experiments.run_region            # 300 scenarios per experiment -> results/region/
    python -m experiments.run_region --n 60     # quick check

Experiments
  R1  original model (v2 agent, nominal profile prior) on real terrain: Bayesian vs expanding square vs lawnmower.
  R2  opt-in v3 mission model (walking-time limit, stayed-put share, outside-area probability, person/weather inputs).
      The simulated person follows the v3 behaviour model with the given mismatch; three planners search for them:
        v3       - Bayesian agent with the v3 context prior
        v2       - Bayesian agent with the original prior (no time limit, no stayed-put, no outside share)
        expanding_square
      R2a: mismatch 0 (model correct), R2b: mismatch 0.3 (person wanders 30 % further than assumed).

Search teams (3) start at the Galu Devi trailhead (end of the road), 8 h operational period, as in the app's demo.
Every planner in a scenario faces the same terrain, last-seen point, hidden person and detection random numbers.
"""
import argparse
import json
import time
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
import pandas as pd

from losttrail.behaviour import MissionContext
from losttrail.belief import build_prior
from losttrail.config import PROFILES, SimConfig
from losttrail.region import make_region_scenario
from losttrail.simulation import Simulation

SEED = 2026
OUT = Path(__file__).resolve().parent.parent / "results" / "region"
PROFILE_CYCLE = ("child", "hiker", "elderly")
AGE_FOR = {"child": "child", "hiker": "adult", "elderly": "older"}


def scenario_seeds(master, n):
    return [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(master).spawn(n)]


def random_context(seed, profile):
    """Mission inputs for R2 drawn from simple, documented ranges (simulation inputs, not observations)."""
    rng = np.random.default_rng([seed, 5])
    hours = float(rng.uniform(1.5, 8.0))
    return MissionContext(hours_since_seen=hours, dark_hours=float(rng.uniform(0, 0.5) * hours) if rng.random() < 0.4 else 0.0,
                          age_group=AGE_FOR[profile], fitness=str(rng.choice(["low", "average", "high"])),
                          experience=str(rng.choice(["novice", "some", "experienced"])), injured=bool(rng.random() < 0.2),
                          shelter=bool(rng.random() < 0.4), torch=bool(rng.random() < 0.5),
                          bright_clothing=bool(rng.random() < 0.3),
                          weather=str(rng.choice(["clear", "clear", "rain", "fog", "snow"])))


def _metrics(sim, exp, i, seed, profile, planner, extra=None):
    return {"experiment": exp, "scenario": i, "seed": seed, "profile": profile, "planner": planner,
            "found": sim.outcome == "FOUND", "time_min": sim.found_time if sim.outcome == "FOUND" else np.nan,
            "outcome": sim.outcome, "outside_prior": float(sim.scenario.outside), **(extra or {})}


def run_r1(args):
    i, seed = args
    profile = PROFILE_CYCLE[i % 3]
    sc = make_region_scenario(seed, profile=profile)
    rows = []
    for planner in ("bayesian", "expanding_square", "lawnmower"):
        sim = Simulation(sc, planner, SimConfig())
        sim.run()
        rows.append(_metrics(sim, "R1", i, seed, profile, planner, {"lkp": str(sc.terrain.lkp)}))
    return rows


def run_r2(args):
    i, seed, mismatch = args
    profile = PROFILE_CYCLE[i % 3]
    ctx = random_context(seed, profile)
    sc = make_region_scenario(seed, profile=profile, mismatch=mismatch, context=ctx)
    exp = "R2a" if mismatch == 0 else "R2b"
    extra = {"hours_since_seen": ctx.hours_since_seen, "weather": ctx.weather, "injured": ctx.injured}
    rows = []
    sim = Simulation(sc, "bayesian", SimConfig())                       # v3: context prior + outside share
    sim.run()
    rows.append(_metrics(sim, exp, i, seed, profile, "v3", extra))
    v2_prior = build_prior(sc.terrain, PROFILES[profile])               # v2: the original prior, no outside share
    sc_v2 = type(sc)(**{**sc.__dict__, "prior": v2_prior, "outside": 0.0})
    sim = Simulation(sc_v2, "bayesian", SimConfig())
    sim.run()
    rows.append(_metrics(sim, exp, i, seed, profile, "v2", extra))
    sim = Simulation(sc_v2, "expanding_square", SimConfig())
    sim.run()
    rows.append(_metrics(sim, exp, i, seed, profile, "expanding_square", extra))
    return rows


def paired_summary(df, a, b):
    """Success difference a - b with a paired bootstrap 95 % CI and an exact McNemar test."""
    from scipy.stats import binomtest
    pa = df[df.planner == a].sort_values("scenario")["found"].to_numpy()
    pb = df[df.planner == b].sort_values("scenario")["found"].to_numpy()
    diff = pa.astype(float) - pb.astype(float)
    rng = np.random.default_rng(0)
    boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(4000)]
    n10, n01 = int((pa & ~pb).sum()), int((~pa & pb).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return {"a": a, "b": b, "diff_pp": 100 * diff.mean(), "ci_pp": [100 * np.percentile(boots, 2.5), 100 * np.percentile(boots, 97.5)],
            "a_only": n10, "b_only": n01, "mcnemar_p": float(p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = scenario_seeds(SEED, a.n)
    t0 = time.time()
    with Pool(min(cpu_count(), 8)) as pool:          # each worker imports numpy/scipy/pandas (~200 MB)
        r1 = [r for rows in pool.map(run_r1, list(enumerate(seeds))) for r in rows]
        r2 = [r for mm in (0.0, 0.3) for rows in pool.map(run_r2, [(i, s, mm) for i, s in enumerate(seeds)]) for r in rows]
    df = pd.DataFrame(r1 + r2)
    df.to_csv(OUT / "episodes.csv", index=False)
    summary = {"n_scenarios": a.n, "master_seed": SEED, "runtime_s": round(time.time() - t0, 1), "experiments": {}}
    for exp, planners, ref in (("R1", ("bayesian", "expanding_square", "lawnmower"), "bayesian"),
                               ("R2a", ("v3", "v2", "expanding_square"), "v3"), ("R2b", ("v3", "v2", "expanding_square"), "v3")):
        d = df[df.experiment == exp]
        summary["experiments"][exp] = {
            "found": {p: float(d[d.planner == p]["found"].mean()) for p in planners},
            "median_time_found_min": {p: float(d[(d.planner == p) & d.found]["time_min"].median()) if d[(d.planner == p) & d.found].size else None for p in planners},
            "comparisons": [paired_summary(d, ref, p) for p in planners if p != ref],
        }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
