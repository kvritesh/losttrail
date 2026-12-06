"""Generate data/incidents/synthetic_demo.csv — clearly labelled SYNTHETIC records for demonstrating the
historical-records layer. These are NOT real incidents. Distances are drawn from the simulator's
'person wanders further than assumed' profile (mismatch +30 %), so the demo shows history widening the prior.

    python -m scripts.make_demo_incidents
"""
from pathlib import Path

import numpy as np
import pandas as pd

from losttrail.belief import true_profile
from losttrail.config import PROFILES

OUT = Path(__file__).resolve().parent.parent / "data" / "incidents" / "synthetic_demo.csv"


def main():
    rng = np.random.default_rng(2026)
    rows = []
    for profile, n in (("hiker", 24), ("child", 10), ("elderly", 8)):
        prof = true_profile(PROFILES[profile], 0.3)
        for d in rng.lognormal(np.log(prof.median_km), prof.sigma, size=n):
            rows.append({"incident_id": f"DEMO-{len(rows) + 1:03d}", "date": "", "profile": profile,
                         "distance_km": round(float(d), 2), "source": "LostTrail synthetic demonstration set",
                         "verified": False, "notes": "SYNTHETIC - generated for demonstration; not a real incident"})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print("wrote", OUT, len(rows), "records")


if __name__ == "__main__":
    main()
