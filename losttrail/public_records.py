"""Summary statistics from a real public search-and-rescue dataset, shown for context only.

Source: New York State Department of Environmental Conservation, "Wildland Search and Rescue Missions by NYS
Forest Rangers: Beginning 2012", data.ny.gov dataset u6hu-h7p5 (snapshot in data/public/, see SOURCE.md).

These records describe New York State Forest Preserve missions. They are NOT used by LostTrail's Bayesian agent
(its map is synthetic) and are not representative of other regions.
"""
from pathlib import Path

import pandas as pd

SNAPSHOT = Path(__file__).resolve().parent.parent / "data" / "public" / "nys_dec_wildland_sar_2012_2025.csv"
SOURCE_URL = "https://data.ny.gov/d/u6hu-h7p5"


def load(path=SNAPSHOT):
    d = pd.read_csv(path, parse_dates=["start_date", "incident_closed_date_time"])
    d["year"] = d.start_date.dt.year
    d["days_open"] = (d.incident_closed_date_time.dt.normalize() - d.start_date.dt.normalize()).dt.days
    d["found_in_search_area"] = d.found_in_search_area.astype(str).str.lower().map({"true": True, "false": False})
    return d


def summarise(d):
    n = len(d)
    known = d.found_in_search_area.notna()
    outside = int((d.found_in_search_area == False).sum())  # noqa: E712
    days = d.days_open
    valid_days = days[(days >= 0) & (days <= 60)]  # date-level resolution; longer spans treated as data errors
    act = d.groupby("activity").agg(n=("activity", "size"),
                                    outside=("found_in_search_area", lambda s: float((s == False).mean())))  # noqa: E712
    return {
        "n": n, "first": d.start_date.min().date().isoformat(), "last": d.start_date.max().date().isoformat(),
        "outside": outside, "outside_share": outside / int(known.sum()) if known.any() else float("nan"),
        "per_year": d.year.value_counts().sort_index().to_dict(),
        "situations": d.situation.value_counts().to_dict(),
        "activities": act.sort_values("n", ascending=False).head(6).round(3).to_dict(orient="index"),
        "same_day": float((valid_days == 0).mean()), "next_day": float((valid_days == 1).mean()),
        "longer": float((valid_days >= 2).mean()), "excluded_spans": int(len(days) - len(valid_days)),
        "median_age": float(pd.to_numeric(d.subject_age, errors="coerce").median()),
    }
