# Historical incident intelligence — investigation, design and evaluation

## 1. Question

Can LostTrail use records of previous missing-person incidents (where people were last seen, where they were
found, how far they travelled) to build a geographically relevant starting map, and does that help the search?

## 2. What public data exists (checked 6 December 2026)

| Source | Access | Useful fields | Limitation for LostTrail |
|---|---|---|---|
| International Search & Rescue Incident Database (ISRID), dbS Productions — <https://dbs-sar.com/SAR_Research/ISRID.htm> | Not publicly downloadable; teams contribute records and summary statistics are published in *Lost Person Behavior* (Koester, 2008) | Distance from the last known point by subject category | Raw incidents unavailable; we did not copy published figures we could not verify |
| NYS DEC "Wildland Search and Rescue Missions by NYS Forest Rangers: Beginning 2012" — <https://data.ny.gov/d/u6hu-h7p5> (Socrata id `u6hu-h7p5`, data updated 16 Oct 2026) | Public open data | 6,779 incidents, 2 Jan 2012 – 28 Dec 2025; 6,773 with found latitude/longitude; activity (4,415 hiking); subject age; `found_in_search_area` | The last known point is recorded only as a land name / municipality / county, **not coordinates**, so distance travelled cannot be computed |

Two facts from the NYS data are used in the documentation (not in the model):

* 1,926 of 6,779 subjects (28 %) were recorded as found **outside** the planned search area — a reminder that
  LostTrail's assumption "the person is inside the 5 km map" is optimistic.
* Hiking is by far the most common activity (4,415 incidents, 65 %).

Queries used (public Socrata API, no credentials):
`count(*)`, `min/max(start_date)`, `count where location_found_latitude is not null`,
`group by activity`, `group by found_in_search_area`.

**Conclusion.** No public dataset provides both the last-known point and the found location as coordinates, and
LostTrail's terrain is synthetic, so **no real incident records can legitimately be applied to its map.**
The layer is therefore built to accept a team's own records, ships with a clearly labelled synthetic demonstration
set, and is **off by default**.

## 3. Design

* **Input** (`data/incidents/TEMPLATE.csv`): `incident_id, date, profile, lkp_lat, lkp_lon, found_lat, found_lon,
  distance_km, source, verified, notes`. Either the four coordinates (haversine distance is computed) or
  `distance_km`. Every record keeps its source, date and a `verified` flag; unusable rows are skipped and reported.
* **Signal used:** distance travelled from the last known point only. Direction is not transferred, because it
  depends on local trails, valleys and roads.
* **Profile matching:** records of the same profile are used when there are at least 8; otherwise all profiles are
  pooled and the app says so.
* **Density:** Gaussian kernel density on ln(distance), Silverman bandwidth with a floor of 0.25 — a handful of
  incidents produces a broad, cautious curve.
* **Grid prior:** `P_hist(c) ∝ f(r_c) / (2π r_c)` on reachable cells (same area correction as the model prior).
* **Combination:** linear opinion pool with shrinkage, `P0 = (1 − w) P_model + w P_hist`,
  `w = w_max · n / (n + 20)`, `w_max` ≤ 0.5 (user setting, default 0.3).
  * Few records → small weight; history can never exceed `w_max`.
  * A mixture never removes probability from an area the model considers possible. A product of the two
    densities would double-count the distance information and become over-confident.
* **Interface:** Settings → *Historical incident records*: Off (default) / Demo set (synthetic) / Upload CSV.
  When on, the briefing states how many records are used, whether any are verified, the median distance, and
  what share of the map they shape. Synthetic data is always labelled as such.

## 4. Evaluation (simulation study — not real incidents)

Setting: the 300 held-out scenarios, with the person behaving differently from the model (+30 % distance,
weaker terrain preferences) — the situation where history should help most. Records were simulated from the
person's **true** behaviour (10, 50, 200 records) or from the **wrong population** (50 records), blended with
`w_max = 0.5`.

Success (person found within 8 h, 3 teams):

| Prior | Found | Change vs model only (95 % CI) | weight w |
|---|---|---|---|
| Model only | 34.0 % | — | 0 |
| + 10 relevant records | 32.3 % | −1.7 pp (−4.3, +1.0) | 0.17 |
| + 50 relevant records | 33.0 % | −1.0 pp (−4.0, +2.0) | 0.36 |
| + 200 relevant records | 30.3 % | −3.7 pp (−6.7, −1.0) | 0.45 |
| + 50 wrong-population records | 31.7 % | −2.3 pp (−6.0, +1.3) | 0.36 |

Calibration of the starting map (`python -m experiments.calibration`): a well-calibrated map should contain the
person inside its high-priority squares (which hold 50 % of the probability) about half the time.

| Prior | Person inside high-priority squares | Mean log P(true cell) |
|---|---|---|
| Model only | 40.0 % | −7.010 |
| + 50 relevant records | 46.3 % | −6.991 |
| + 200 relevant records | 47.0 % | −6.985 |

**Interpretation.** Relevant history makes the starting map *more honest* (better calibrated), but it does not
help teams find people sooner — with 200 records it is significantly worse. Spreading probability outwards to
match where people really go also spreads the plan over ground that three teams cannot reach in eight hours.
A more accurate map is not automatically a better search plan when effort is limited. This is why the layer is
optional, capped and off by default, and why its influence is stated in plain language whenever it is on.
