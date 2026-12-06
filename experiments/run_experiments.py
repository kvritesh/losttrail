"""Paired, reproducible comparison of search strategies.

    python -m experiments.run_experiments --n 100

Experiment A: agent's model is correct (mismatch = 0).
Experiment B: robustness - the person follows a different profile than assumed (mismatch = 0.3).
Every strategy faces the same terrain, person and detection random numbers in each scenario.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from losttrail.agents import AGENTS
from losttrail.config import SimConfig
from losttrail.simulation import Simulation, make_scenario

MASTER_SEED = 2026
PROFILE_CYCLE = ("child", "hiker", "elderly")
RESULTS = Path(__file__).resolve().parent.parent / "results"


def scenario_seeds(n):
    return [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(MASTER_SEED).spawn(n)]


def run(n, mismatch, cfg):
    rows = []
    for i, seed in enumerate(scenario_seeds(n)):
        sc = make_scenario(seed, PROFILE_CYCLE[i % 3], mismatch, cfg)
        for name in AGENTS:
            m = Simulation(sc, name, cfg).run().metrics()
            m["scenario"] = i
            rows.append(m)
        if (i + 1) % 10 == 0:
            print(f"  mismatch={mismatch}: {i + 1}/{n} scenarios")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    cfg = SimConfig()
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    for label, mismatch in (("A", 0.0), ("B", 0.3)):
        df = run(args.n, mismatch, cfg)
        df.to_csv(RESULTS / f"experiment_{label}.csv", index=False)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        commit = "uncommitted"
    meta = {"master_seed": MASTER_SEED, "n_scenarios": args.n, "config": cfg.__dict__,
            "strategies": list(AGENTS), "git_commit": commit, "runtime_s": round(time.time() - t0, 1),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    (RESULTS / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"done in {meta['runtime_s']} s")


if __name__ == "__main__":
    main()
