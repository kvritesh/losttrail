# LostTrail v3 — real terrain and the opt-in mission model

v3 adds a real-world demonstration area (Triund, Dhauladhar range, Kangra district, Himachal Pradesh) and an opt-in
mission model. The v2 agent, belief update, pathfinding, simulation and every v2 benchmark result are unchanged: the
synthetic benchmark reproduces the saved Experiment A metrics exactly (`tests/test_v3.py`).

**What is real:** elevation, slope, land cover, trails, roads, streams, glaciers and place names.
**What is simulated or assumed:** the missing person, all search outcomes, the behaviour profiles and every effect
listed below. The demonstration mission is not a real incident.

## 1. Data pipeline (`scripts/build_region.py`)

| Layer | Source | Resolution / licence | Processing |
|---|---|---|---|
| Elevation | Copernicus DEM GLO-30 (AWS Open Data, Cloud-Optimised GeoTIFF) | 1 arc-second (~30 m); a **surface** model (includes tree canopy) | bilinear to 25 m in UTM 43N; cell elevation = mean of 16 sub-cells |
| Slope | from the 25 m elevation | — | cell slope = mean of 16 sub-cell slopes; cliffs = median sub-cell slope > 45° (impassable unless a mapped trail or road crosses) |
| Land cover | ESA WorldCover 10 m 2021 v200 | 10 m, CC BY 4.0 | majority class per 100 m cell, mapped to LostTrail classes |
| Trails, roads, streams, water, glaciers, names | OpenStreetMap via the Overpass API | ODbL 1.0 | lines burned into every cell they touch; glaciers → snow/ice, lakes → water (impassable) |

* Model grid: 75 × 75 cells of 100 m (7.5 km × 7.5 km) in **EPSG:32643 (UTM zone 43N)**, row 0 = north. All distances
  are computed in metres in UTM; the browser shows the same cells in Web Mercator using corner coordinates computed in
  Python, so the map, grid, trails and markers align.
* Rendered map (offline): Terrarium DEM tiles z10–z13 generated from the same DEM, 50 m contours, the OSM layers, a
  WorldCover colour image, MapLibre GL JS 4.7.1 bundled locally. No tile server or CDN is needed.
* Validation (`tests/test_v3.py`): no DEM voids; streams lie below their surroundings (mean topographic position
  −35 m; 90 % of stream cells in the lower half of local relief); trails and roads are passable; cliffs only where the
  median slope exceeds 45°; water is impassable.
* Known data limits: the DEM includes tree canopy (forest cells read a few metres high); WorldCover classifies 10 m
  pixels from 2021 imagery; OSM coverage of minor paths and streams is incomplete and unverified.

## 2. Terrain model on real data (`losttrail/region.py`)

Same `Terrain` object as v2 (walking time by Tobler's hiking function, detection by Koopman's formula), with:

| Assumption | Value | Why |
|---|---|---|
| Land-cover classes 3–6 (bare/rock, snow/ice, built-up, water) | sweep width 160 / 160 / 60 / 160 m; walking time × 1.3 / 1.8 / 1.0 / — | classes 0–2 keep their v2 values |
| Walking gradient on mapped trails and roads | hillside slope capped at 20° | trails switchback; without the cap the hillside slope made trail walking ~40 % too slow. With it the model walks Galu Devi trailhead → Triund in 2.4 h, → Snowline Café 3.2 h |
| Crossing a mapped mountain stream | +3 min (v2 rivers: 10 min) | OSM streams here are small nallahs |
| Search teams' start | Galu Devi trailhead (end of the road) | as in the demonstration |
| Simulated last-seen points (experiments) | mapped trails above 2,100 m, not roads or villages | where trekkers are typically last seen |

## 3. The opt-in mission model (`losttrail/behaviour.py`)

```
P_in(c) = (1 − s)·M(c) + s·S(c),     M(c) ∝ D(r_c) · A(c) · g(τ_c) · reachable(c)
```

* **D** — distance term of the behaviour profile (lognormal over straight-line distance, divided by 2πr), as in v2.
* **A** — terrain preferences of the profile (trails, streams, steep ground), as in v2, plus roads and villages × 0.2.
* **g** — walking-time limit: τ = least walking time from the last-seen point over this terrain (Dijkstra) at the
  person's speed; g = 1 / (1 + exp((τ − T_walk) / max(0.15·T_walk, 5 min))).
* **S** — stayed-put kernel around the last-seen point (Gaussian, σ = 150 m), share s.
* **Outside** — probability that the person is beyond the mapped square: in 36 directions, the share of the distance
  distribution beyond the edge, times the walking-time limit at the edge, averaged, times (1 − s). The cells then hold
  1 − outside. After an empty search the outside share grows by Bayes' rule like any unsearched cell
  (`BeliefMap(prior, outside)`; with outside = 0 the v2 arithmetic runs unchanged).

### Documented input effects

| Input | Effect in the model |
|---|---|
| Time since last seen | T_walk = daylight hours × 0.5 + dark hours × 0.15 (torch) or × 0.05 (no torch) |
| Darkness | computed from the last-seen time, the current time and astronomical sunrise/sunset at Triund (NOAA approximation, flat horizon) |
| Age group | under 13 → child profile (median 0.8 km); 13–64 → hiker (1.5 km); 65+ → elderly (0.6 km) |
| Fitness | walking speed × 0.7 / 1.0 / 1.2 (low / average / high) |
| Hiking experience | trail preference × 0.8 / 1.0 / 1.3 (novice / some / experienced) |
| Possibly injured | walking speed × 0.4; stayed-put share + 0.35 |
| Warm layers or shelter | in rain, fog or snow: stayed-put share + 0.05 |
| Head torch | more walking after dark (see T_walk) |
| Bright clothing | searchers' sweep width × 1.25 |
| Weather | rain / fog / snow: walking time × 1.15 / 1.10 / 1.40 (person and teams); sweep width × 0.75 / 0.5 / 0.7; stayed-put share + 0.10 / 0.10 / 0.15 |
| Base stayed-put share | child 0.15, hiker 0.10, elderly 0.20 (capped at 0.8 in total) |

All values are illustrative assumptions for a decision-support prototype; none is fitted to Indian incident data (we did
not find a public dataset of Indian lost-person incidents). Weather is chosen by the user, or — when the user
presses *Use current conditions* — taken from Open-Meteo's current conditions at the last-seen point
(`losttrail/weather.py`, CC BY 4.0; only the coordinates are sent): the WMO weather code and visibility map to clear /
rain / fog (visibility < 1 km) / snow; temperature and wind are shown for context and have no model effect. Without
internet the user chooses manually. No forecast is used.

## 4. Explanations (`losttrail/explain.py`)

Every explanation is computed from the model's own quantities:

* **Cell:** probability now and at the start, rank, comparison with the 8 neighbours, its 500 m square, elevation,
  hillside slope, land cover, mapped features, distance and bearing from the last-seen point, walking time, spotting
  chance, searches so far, and the factors D, A, g, S that produced it.
* **Assignment:** the agent's own ranked candidates (`BayesianSearchAgent.decisions`): chance in the target cell,
  spotting chance, walking time T, find chance along the A* route, utility U = Σ P·pd / T, the runner-up and the most
  probable candidate with their rates relative to the chosen one (≤ 100 % by construction).
* **Search log and entered evidence:** every search (mission time, team, square, outcome) is listed, and the
  coordinator can report that another party searched a cell and found nothing; that report is applied with the same
  Bayes update as the agent's own searches (the cell's spotting chance) and recorded.
* **Routes:** share of the current probability within ~100 m of each named OSM route (overlapping, so shares can sum
  to more than 100 %). No route percentages are invented.

## 5. Evaluation on real terrain (`experiments/run_region.py`, `results/region/`)

300 paired scenarios per experiment (master seed 2026), 3 teams from the Galu Devi trailhead, 8 h.

| Experiment | Result |
|---|---|
| R1 — original model on real terrain | Bayesian 34.7 %, expanding square 12.7 %, lawnmower 3.7 %; Bayesian vs expanding square +22.0 pp (95 % CI +17.0 to +27.3), McNemar p ≈ 1e-16 |
| R2a — v3 model, model correct | v3 47.3 %, v2 39.7 %, expanding square 26.0 %; v3 vs v2 +7.7 pp (+3.0 to +12.0), p = 0.0014 |
| R2b — v3 model, person wanders 30 % further | v3 41.7 %, v2 37.0 %, expanding square 26.7 %; v3 vs v2 +4.7 pp (+0.3 to +9.0), p = 0.049 (borderline) |

In R2 the simulated person follows the v3 behaviour model, so R2a tests the value of the new inputs when their
assumptions hold; R2b shows the gain shrinks (and is only borderline significant) when the person deviates.

## 6. Limitations

One region; surface (not bare-earth) DEM; behaviour and weather effects are assumptions; the person is stationary
after the walking phase; weather is a single current observation or a user choice (no forecast, no valley-scale
microclimate); OSM completeness unverified; probability outside the area is a model
estimate; the 100 m grid cannot represent individual switchbacks or small cliffs.
