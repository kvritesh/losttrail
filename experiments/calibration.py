"""Calibration of the starting map with and without historical records (same 300 held-out scenarios, mismatch +30 %).

    python -m experiments.calibration

A well-calibrated map should contain the person inside its high-priority squares (which hold 50 % of the
probability) about 50 % of the time. Also reports the mean log probability given to the true cell.
"""
import json
from pathlib import Path

import numpy as np

from losttrail.belief import true_profile
from losttrail.config import PROFILES
from losttrail.history import build_prior, simulated_records
from losttrail.regions import classify, segment_of, segment_probs
from losttrail.simulation import make_scenario

from .run_experiments import EVAL_SEED, HISTORY_W_MAX, PROFILE_CYCLE, scenario_seeds

RESULTS = Path(__file__).resolve().parent.parent / "results"


def main(n=300, mismatch=0.3):
    out = {k: {"loglik": [], "in_high": []} for k in ("model_only", "history_50", "history_200")}
    for i, s in enumerate(scenario_seeds(EVAL_SEED, n)):
        sc = make_scenario(s, PROFILE_CYCLE[i % 3], mismatch)
        priors = {"model_only": sc.prior}
        for name, k in (("history_50", 50), ("history_200", 200)):
            rng = np.random.default_rng(np.random.SeedSequence([sc.seed, 991]))
            recs = simulated_records(true_profile(PROFILES[sc.profile], mismatch), k, rng)
            priors[name] = build_prior(sc.terrain, sc.profile, recs, sc.prior, w_max=HISTORY_W_MAX)[0]
        for name, p in priors.items():
            out[name]["loglik"].append(float(np.log(p[sc.person])))
            out[name]["in_high"].append(bool(classify(segment_probs(p))[segment_of(sc.person)] == 2))
    summary = {k: {"mean_log_p_true": round(float(np.mean(v["loglik"])), 4),
                   "person_in_high_priority": round(float(np.mean(v["in_high"])), 4)} for k, v in out.items()}
    summary["n"], summary["mismatch"] = n, mismatch
    (RESULTS / "calibration.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
