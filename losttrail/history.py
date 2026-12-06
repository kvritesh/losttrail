"""Historical incident intelligence: an optional prior built from past missing-person incidents.

Design (see docs/historical_data.md for the data investigation):

* A record is one resolved incident with the last known point (LKP) and the found location, either as
  coordinates (lkp_lat, lkp_lon, found_lat, found_lon) or directly as distance_km. Every record keeps its
  source, date and a `verified` flag.
* Only the distance travelled from the LKP is used. It transfers between places; the direction does not,
  because it depends on local trails, valleys and roads.
* Records of the same lost-person profile are used when there are at least MIN_PROFILE of them; otherwise all
  profiles are pooled and the summary says so.
* Distance density: Gaussian kernel density on ln(distance), Silverman bandwidth with a floor, so a handful
  of incidents produces a broad, cautious curve rather than sharp spikes.
* Grid prior: P_hist(c) ∝ f(r_c) / (2π r_c) on reachable cells (same area correction as the model prior).
* Combination (linear opinion pool with shrinkage):
      P0 = (1 − w) · P_model + w · P_hist,   w = w_max · n / (n + n0)
  Few records → small weight; the weight can never exceed w_max, so history cannot overwhelm the model.
  A mixture never assigns zero probability to an area the model considers possible (a product of the two
  densities would double-count the distance information and become over-confident).
"""
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Profile

MIN_PROFILE = 8          # minimum same-profile records before pooling is avoided
N0 = 20                  # shrinkage pseudo-count
BW_FLOOR = 0.25          # minimum KDE bandwidth on the ln(km) scale
REQUIRED = ("incident_id", "profile", "source", "verified")


@dataclass
class HistorySummary:
    n_records: int = 0
    n_used: int = 0
    n_verified: int = 0
    pooled: bool = False
    weight: float = 0.0
    median_km: float = float("nan")
    sources: list = field(default_factory=list)
    date_range: str = ""
    warnings: list = field(default_factory=list)


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dlmb = p2 - p1, np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def load_incidents(data):
    """Validate incident records (path or DataFrame). Adds `distance_km` and `usable`, never raises on bad rows."""
    df = pd.read_csv(data) if not isinstance(data, pd.DataFrame) else data.copy()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"incident file is missing required columns: {', '.join(missing)}")
    if "distance_km" not in df.columns:
        df["distance_km"] = np.nan
    coords = ["lkp_lat", "lkp_lon", "found_lat", "found_lon"]
    if all(c in df.columns for c in coords):
        d = haversine_km(df.lkp_lat, df.lkp_lon, df.found_lat, df.found_lon)
        df["distance_km"] = df["distance_km"].fillna(pd.Series(d, index=df.index))
    df["distance_km"] = pd.to_numeric(df["distance_km"], errors="coerce")
    df["profile"] = df["profile"].astype(str).str.lower().str.strip()
    df["verified"] = df["verified"].astype(str).str.lower().isin(["true", "1", "yes"])
    df["usable"] = df["distance_km"].between(0.01, 100)
    return df


def distance_density(distances_km):
    """Return f(r): a density over distance (km) from a Gaussian KDE on ln(distance)."""
    x = np.log(np.asarray(distances_km, dtype=float))
    n = x.size
    bw = max(1.06 * (x.std(ddof=1) if n > 1 else 1.0) * n ** (-0.2), BW_FLOOR)

    def exact(r):
        r = np.asarray(r, dtype=float)
        z = (np.log(r)[..., None] - x) / bw
        return np.exp(-0.5 * z ** 2).sum(axis=-1) / (n * bw * math.sqrt(2 * math.pi) * r)

    # Evaluate once on a fine log-spaced grid and interpolate: same curve, constant memory for any n.
    grid = np.geomspace(1e-3, 200.0, 2000)
    table = exact(grid)

    def f(r):
        r = np.asarray(r, dtype=float)
        return np.interp(np.log(r), np.log(grid), table)
    return f


def historical_prior(terrain, distances_km):
    n = terrain.size
    rr, cc = np.mgrid[0:n, 0:n]
    km = terrain.cfg.cell_m / 1000.0
    r = np.maximum(np.hypot(rr - terrain.lkp[0], cc - terrain.lkp[1]) * km, 0.5 * km)
    p = distance_density(distances_km)(r) / (2 * math.pi * r) * terrain.reachable
    return p / p.sum()


def blend(model_prior, hist_prior, n, w_max, n0=N0):
    w = float(w_max) * n / (n + n0) if n > 0 else 0.0
    p = (1 - w) * model_prior + w * hist_prior
    return p / p.sum(), w


def build_prior(terrain, profile_name, records, model_prior, w_max=0.3, n0=N0):
    """Blend the model prior with historical records. Returns (prior, HistorySummary)."""
    s = HistorySummary(n_records=len(records))
    usable = records[records.usable]
    if len(usable) < len(records):
        s.warnings.append(f"{len(records) - len(usable)} record(s) skipped: no usable distance.")
    same = usable[usable.profile == profile_name]
    if len(same) >= MIN_PROFILE:
        used = same
    else:
        used, s.pooled = usable, True
        if len(usable):
            s.warnings.append(f"Only {len(same)} '{profile_name}' record(s); all profiles pooled.")
    s.n_used, s.n_verified = len(used), int(used.verified.sum()) if len(used) else 0
    s.sources = sorted(used.source.astype(str).unique().tolist()) if len(used) else []
    if "date" in used.columns and len(used):
        dates = pd.to_datetime(used.date, errors="coerce").dropna()
        s.date_range = f"{dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}" if len(dates) else "dates unavailable"
    if len(used) == 0:
        s.warnings.append("No usable records: the model prior is used unchanged.")
        return model_prior, s
    if s.n_verified < len(used):
        s.warnings.append(f"{len(used) - s.n_verified} of {len(used)} records are not verified incidents.")
    s.median_km = float(np.median(used.distance_km))
    prior, s.weight = blend(model_prior, historical_prior(terrain, used.distance_km.values), len(used), w_max, n0)
    return prior, s


def simulated_records(profile: Profile, n, rng, label="simulation"):
    """Records drawn from a behaviour profile — for the simulation study only, never presented as real."""
    d = rng.lognormal(math.log(profile.median_km), profile.sigma, size=n)
    return load_incidents(pd.DataFrame({"incident_id": [f"SIM-{i:04d}" for i in range(n)], "profile": profile.name,
                                        "source": label, "verified": False, "distance_km": d}))
