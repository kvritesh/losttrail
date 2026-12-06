"""Paired, reproducible experiments (parallel).

    python -m experiments.run_experiments --suite all

Suites
  dev          design-tuning runs on SEPARATE seeds (master seed 7) - never used for reported results
  main         Experiment A (model correct) and B (model mismatch +30 %), 3 strategies, 300 scenarios
  ablation     the Bayesian agent with one component removed at a time, 300 scenarios
  sensitivity  success vs number of teams, time budget and mismatch level, 100 scenarios per cell
  history      simulation study of the historical-records prior under model mismatch (+30 %), 300 scenarios

Every strategy/variant in a scenario faces the same terrain, hidden person and detection random numbers.
"""
import argparse
import json
import subprocess
import time
from dataclasses import replace
from multiprocessing import Pool, cpu_count
from pathlib import Path

import numpy as np
import pandas as pd

from losttrail.config import SimConfig
from losttrail.simulation import Simulation, make_scenario

EVAL_SEED, DEV_SEED = 2026, 7
PROFILE_CYCLE = ("child", "hiker", "elderly")
STRATEGIES = ("bayesian", "expanding_square", "lawnmower")
RESULTS = Path(__file__).resolve().parent.parent / "results"

# name -> (agent, config overrides).  "full" is the agent as shipped.
ABLATIONS = {
    "full": ("bayesian", {}),
    "no_travel_cost": ("bayesian", {"utility": "greedy"}),
    "naive_detection": ("bayesian", {"detection_model": "naive"}),
    "distance_only_prior": ("bayesian", {"prior_terrain": False}),
    "prob_only_shortlist": ("bayesian", {"candidates": "prob"}),
    "exclusive_coordination": ("bayesian", {"coordination": "exclude"}),
}


def scenario_seeds(master, n):
    return [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(master).spawn(n)]


# Historical-prior study: the person follows the TRUE profile (mismatch +30 %); records are simulated from a
# chosen population and blended into the prior with shrinkage. Clearly a simulation, not real incidents.
OTHER_PROFILE = {"child": "elderly", "hiker": "elderly", "elderly": "hiker"}
HISTORY_VARIANTS = {
    "model_only": None,
    "history_10": {"n": 10, "population": "true"},
    "history_50": {"n": 50, "population": "true"},
    "history_200": {"n": 200, "population": "true"},
    "misleading_50": {"n": 50, "population": "other"},
}
HISTORY_W_MAX = 0.5


def _history_prior(sc, spec, mismatch):
    from losttrail.belief import true_profile
    from losttrail.config import PROFILES
    from losttrail.history import build_prior, simulated_records
    rng = np.random.default_rng(np.random.SeedSequence([sc.seed, 991]))
    name = sc.profile if spec["population"] == "true" else OTHER_PROFILE[sc.profile]
    population = true_profile(PROFILES[name], mismatch if spec["population"] == "true" else 0.0)
    recs = simulated_records(population, spec["n"], rng)
    recs["profile"] = sc.profile  # records are offered as if they matched the current profile
    prior, summ = build_prior(sc.terrain, sc.profile, recs, sc.prior, w_max=HISTORY_W_MAX)
    return prior, summ.weight


def _episode(job):
    i, seed, mismatch, agent, overrides, label, extra = job
    overrides = dict(overrides)
    spec = overrides.pop("_history", None)
    cfg = replace(SimConfig(), **overrides)
    sc = make_scenario(seed, PROFILE_CYCLE[i % 3], mismatch, cfg)
    prior, w = (None, 0.0) if spec is None else _history_prior(sc, spec, mismatch)
    m = Simulation(sc, agent, cfg, prior=prior).run().metrics()
    if spec is not None or label in HISTORY_VARIANTS:
        m["history_weight"] = round(w, 4)
    m.update(scenario=i, variant=label, **extra)
    return m


def run_jobs(jobs, processes):
    with Pool(processes) as pool:
        rows = pool.map(_episode, jobs, chunksize=4)
    return pd.DataFrame(rows).sort_values(["scenario", "variant"]).reset_index(drop=True)


def suite_main(n, master=EVAL_SEED):
    seeds = scenario_seeds(master, n)
    out = {}
    for label, mm in (("A", 0.0), ("B", 0.3)):
        out[label] = [(i, s, mm, a, {}, a, {}) for i, s in enumerate(seeds) for a in STRATEGIES]
    return out


def suite_ablation(n, master=EVAL_SEED, mismatch=0.0):
    seeds = scenario_seeds(master, n)
    jobs = [(i, s, mismatch, a, ov, name, {}) for i, s in enumerate(seeds) for name, (a, ov) in ABLATIONS.items()]
    return {"ablation": jobs}


def suite_sensitivity(n, master=EVAL_SEED):
    seeds = scenario_seeds(master, n)
    grid = [("teams", v, {"n_teams": v}, 0.0) for v in (1, 2, 3, 4)] + \
           [("budget_h", v, {"t_max": v * 60.0}, 0.0) for v in (4, 8, 12)] + \
           [("mismatch", v, {}, v) for v in (0.0, 0.3, 0.6)]
    jobs = [(i, s, mm, a, ov, a, {"factor": f, "level": lv})
            for f, lv, ov, mm in grid for i, s in enumerate(seeds) for a in STRATEGIES]
    return {"sensitivity": jobs}


def suite_history(n, master=EVAL_SEED, mismatch=0.3):
    seeds = scenario_seeds(master, n)
    jobs = [(i, sd, mismatch, "bayesian", {} if spec is None else {"_history": spec}, name, {})
            for i, sd in enumerate(seeds) for name, spec in HISTORY_VARIANTS.items()]
    return {"history": jobs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="all", choices=["dev", "main", "ablation", "sensitivity", "history", "all"])
    ap.add_argument("--n", type=int, default=300, help="scenarios for main/ablation")
    ap.add_argument("--n-sens", type=int, default=100, help="scenarios per sensitivity cell")
    ap.add_argument("--processes", type=int, default=max(1, cpu_count() - 2))
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    suites = {}
    if args.suite == "dev":
        suites.update({"dev_" + k: v for k, v in suite_ablation(60, DEV_SEED).items()})
        suites.update({"dev_mismatch_" + k: v for k, v in suite_ablation(60, DEV_SEED, 0.3).items()})
    if args.suite in ("main", "all"):
        suites.update({f"experiment_{k}": v for k, v in suite_main(args.n).items()})
    if args.suite in ("ablation", "all"):
        suites.update(suite_ablation(args.n))
    if args.suite in ("sensitivity", "all"):
        suites.update(suite_sensitivity(args.n_sens))
    if args.suite in ("history", "all"):
        suites.update(suite_history(args.n))
    for name, jobs in suites.items():
        t1 = time.time()
        df = run_jobs(jobs, args.processes)
        df.to_csv(RESULTS / f"{name}.csv", index=False)
        print(f"{name}: {len(jobs)} episodes in {time.time() - t1:.0f} s")
    if args.suite in ("main", "ablation", "sensitivity", "all"):
        try:
            commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        except Exception:
            commit = "unknown"
        meta = {"eval_master_seed": EVAL_SEED, "dev_master_seed": DEV_SEED, "n_scenarios": args.n,
                "n_sensitivity": args.n_sens, "config": SimConfig().__dict__, "strategies": list(STRATEGIES),
                "ablations": {k: v[1] for k, v in ABLATIONS.items()}, "code_commit": commit,
                "runtime_s": round(time.time() - t0, 1), "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
        (RESULTS / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
