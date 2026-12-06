# 🧭 LostTrail — An Intelligent Bayesian Search & Rescue Agent

LostTrail is a Python AI agent that directs search teams looking for a person lost in forest or hill terrain.
It keeps a **probability map** of where the person could be, updates it with **Bayes' rule** after every
unsuccessful search, and sends each team where the **expected chance of detection per minute** is highest —
using a **Dijkstra** travel-time field to find candidates and **A\*** to plan routes over slopes, rivers, trails and
cliffs. Three teams share one belief and coordinate through expected-posterior discounting.

**Version 3** adds a real-world demonstration area — **Triund in the Dhauladhar range, Himachal Pradesh** — built
from real elevation (Copernicus DEM), land cover (ESA WorldCover) and mapped trails, roads and streams
(OpenStreetMap), and a map-first **Mission** page: click where the person was last seen, describe them and the
conditions, and the agent computes the probability map, sends teams and explains every recommendation. The terrain is
real; the missing person and the search outcomes are simulated. New model behaviour (walking-time limit, stayed-put
share, probability outside the area, documented person and weather effects) is opt-in: the v2 agent and all v2
benchmark results are unchanged.

The full project report is in [`report/LostTrail_Report.pdf`](report/LostTrail_Report.pdf); the v3 model, data and
assumptions are in [`docs/model_v3.md`](docs/model_v3.md).

![LostTrail mission map on real terrain at Triund](screenshots/12_mission_demo.png)

## Headline results

300 held-out, **paired** scenarios (every strategy faces the same terrain, hidden person and detection luck),
3 teams, 8-hour operational period:

| | Found | Detection AUC | vs Bayesian: success difference (95 % CI) |
|---|---|---|---|
| **Bayesian agent** | **39.7 %** | **0.249** | — |
| Expanding square (standard SAR pattern) | 28.3 % | 0.157 | +11.3 pp (+6.7, +16.0), McNemar p = 8 × 10⁻⁶ |
| Lawnmower sweep | 11.7 % | 0.074 | +28.0 pp (+22.0, +34.0), McNemar p = 2 × 10⁻¹⁷ |

* **Model mismatch** (person wanders 30 % further than the agent assumes): 34.0 % vs 19.7 % vs 9.3 %.
* **Sensitivity:** the agent leads for 1–4 teams, 4–12 h budgets and mismatch up to 0.6; with 4 teams it finds 48 %
  vs 26 % for the expanding square.
* **Ablation:** removing travel-time reasoning costs 11.0 pp (95 % CI +7.0, +15.3); removing the Dijkstra candidate
  shortlist costs 4.3 pp (+0.7, +8.0). Terrain-aware prior, imperfect-detection modelling and the coordination
  variant made no significant difference in this setting — reported honestly in the report.

Design choices were tuned on separate seeds (master seed 7); all reported numbers use master seed 2026.

**On real terrain (Triund, v3)** — 300 paired scenarios per experiment, teams start at the Galu Devi trailhead, the
person is simulated (`python -m experiments.run_region`, results in `results/region/`):

| Experiment | Found | Paired difference (95 % CI), McNemar p |
|---|---|---|
| R1: original agent — Bayesian / expanding square / lawnmower | 34.7 % / 12.7 % / 3.7 % | Bayesian vs expanding square +22.0 pp (+17.0, +27.3), p ≈ 1e-16 |
| R2a: v3 mission model vs v2 prior (model correct) | 47.3 % vs 39.7 % | +7.7 pp (+3.0, +12.0), p = 0.0014 |
| R2b: same, person wanders 30 % further than assumed | 41.7 % vs 37.0 % | +4.7 pp (+0.3, +9.0), p = 0.049 (borderline) |

![Detection curves](results/figures/detection_curves.png)

## How the agent works

| PEAS | |
|---|---|
| **Performance** | probability of finding the person within the time budget, time to find, distance walked |
| **Environment** | 50 × 50 grid of 100 m cells (5 km × 5 km), hidden stationary person |
| **Actuators** | move each team to a neighbouring cell; entering a cell searches it |
| **Sensors** | team GPS positions, found / not found, terrain map |

Environment: partially observable, stochastic, sequential, static, discrete. Agent type: **model-based**
(belief state over the hidden location) and **utility-based** (maximises expected detection per minute).

```
Percept ─► Bayes update ─► coordinate (discount other teams' cells) ─► candidates (top-K P·pd ∪ top-K P·pd/T_Dijkstra)
   ▲                                                                                │
   └──── move & search each cell ◄── follow A* path ◄── choose max U = Σ P·pd / T_A* ◄┘
```

| Component | Method |
|---|---|
| Prior | lognormal distance from the last known point ÷ 2πr × terrain affinity (trails, rivers, slopes) |
| Detection | Koopman: `pd = 1 − exp(−W·L/A)`; open 0.80, forest 0.50, dense 0.30 (capped at 0.95) |
| Belief update | `P'(s) = P(s)(1−pd) / (1 − P(s)pd)`, `P'(c) = P(c) / (1 − P(s)pd)` |
| Coordination | cells on other teams' plans discounted to `P(x)(1 − pd(x))` (expected posterior) |
| Decision | `U = Σ P(x)·pd(x) along the A* path ÷ travel minutes` |
| Pathfinding | A* on an 8-connected grid, Tobler's hiking function, admissible octile heuristic |
| Termination | found · time budget used · cumulative POS ≥ 0.95 · no useful action |

## Installation and running

Requires **Python 3.10+** (developed on 3.11, Windows 11).

```bash
git clone https://github.com/kvritesh/losttrail.git
cd losttrail
python -m venv .venv
.venv\Scripts\activate              # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

| Task | Command |
|---|---|
| Launch the dashboard (http://localhost:8501) | `streamlit run app.py` |
| Run the 74 tests | `python -m pytest -q` |
| Rebuild the Triund region from public data (cached; needs `pip install rasterio pyproj shapely`) | `python scripts/build_region.py` |
| Re-run the real-terrain experiments (~4 min) | `python -m experiments.run_region` |
| Re-run all experiments (~9 min with 24 processes) | `python -m experiments.run_experiments` |
| Only one suite | `python -m experiments.run_experiments --suite main` (`ablation`, `sensitivity`, `history`, `dev`) |
| Calibration of the starting map | `python -m experiments.calibration` |
| Recompute statistics and figures | `python -m experiments.analyse` |
| Rebuild the PDF report | `python scripts/build_report.py` |
| Recapture screenshots (dashboard on port 8517) | `python scripts/capture_screenshots.py` |
| Scripted browser checks (58): Mission journey incl. offline browser, every Benchmark action, settings persistence, 2D fallback, window sizes, console errors (dashboard on port 8517) | `python scripts/check_ui.py` |

Pre-computed results are included in `results/`, so the Evidence page works straight after cloning. The 3D view
loads three.js from the jsDelivr CDN, so it needs internet access; without it the app shows the 2D map.
The report, screenshot and browser-check scripts additionally need `pip install markdown playwright` and Microsoft
Edge; start the dashboard for them with `streamlit run app.py --server.port 8517`.

## Using LostTrail

LostTrail opens on the **Mission** page: a full-screen map of the Triund area with one question — *where was the
missing person last seen?* The other pages are **Benchmark** (the v2 search screen on synthetic terrain, used for the
experiments), **Evidence**, **Past incidents** and **Method**.

### Mission page (v3, real terrain)

* **Map** — a topographic map built entirely from local files (works offline): WorldCover land cover, hillshade from
  the DEM, 50 m contours, OSM trails (dashed), roads, streams, glaciers and named places, a 500 m search grid and the
  probability layer (red: smallest area holding 50 % of the probability; amber: the next 30 %), searched cells
  hatched, team positions and routes. **3D** tilts the same map over the real relief. Hover shows a cell's chance,
  elevation, slope and land cover.
* **Start** — search a named place, click the map, or load the **demonstration mission** (a clearly labelled
  simulated case at the Triund campsite).
* **Setup** — last-seen time and current time (LostTrail computes hours in darkness from sunset at Triund), age group,
  fitness, experience, injury, warm layers, torch, bright clothing, weather (or *Use current conditions here* from
  Open-Meteo) and the number of teams. Every input has a documented effect on the model (see Method or
  `docs/model_v3.md`).
* **Briefing** (right panel) — where the person probably is (areas holding 50 % and 80 %, chance outside the mapped
  area, chance found so far), the **next recommended action** with its explanation (chance in the target cell,
  spotting chance, walking time, chance of a find along the route, runner-up and most-probable alternatives),
  probability near each mapped route, and what changed after each update. Click any cell for **why it has its
  probability** (distance, terrain preferences, walking-time limit, stayed-put share, searches so far) and how it
  compares with its neighbours.
* **Rail** — Mission, Person, Conditions, Teams, Log (every search by team, time and outcome, plus evidence you
  entered), Reasoning (agent loop, Bayes update, decision rule with current numbers), Data (what is real and what is
  simulated), and links to Evidence, Method and Benchmark.
* **New evidence** — on a selected cell, *Searched by another team — nothing found* applies Bayes' rule with that
  cell's spotting chance and is recorded in the Log.

### Benchmark page (v2, synthetic terrain)

The v2 search screen, unchanged: one terrain map and a briefing panel, with **Settings** in the top bar.

* **The 3D terrain map** shows the mountains, valleys, forests, streams and trails the teams actually search —
  LostTrail's own 50 × 50 elevation grid, rendered like a relief model: contour lines every 50 m from the real
  elevation, ambient occlusion in the valleys, thousands of small instanced trees, rock outcrops on cliffs, and
  streams and trails drawn as smooth lines along their real courses. The probability is stained onto the surface
  from the model's belief for every 100 m cell — **red** is the smallest area holding 50 % of the probability,
  **amber** the next 30 %, everything else keeps its natural colours — with a crisp 50 % boundary. Searched ground
  is hatched, as on a printed search map. Each new search result **animates** the belief from its old to its new
  state, so you can watch evidence drain probability from where teams have looked. A compass rotates with the
  view; hover shows a square's exact chance, a click opens its details and labels the square in the scene.
* **The 2D map** (Settings → Map view) shows the same belief as 500 m squares, each labelled with the exact sum of
  the belief inside it. It also works offline and on computers without 3D graphics; the app switches to it
  automatically if the 3D view cannot start.
* **The briefing panel** beside the 3D map is ordered by what a coordinator needs:
  * a status strip — mission status, the search clock (elapsed / available time, with a progress line) and the
    mission (who, how many teams, last-seen square), edited with the pencil;
  * **Where the probability is** — how much area holds 50 %, the next 30 % and the remaining 20 % of the
    probability, how much ground has been searched, and the chance the person would have been found by now;
  * **Next** — the agent's next recommended action (which team, which square, its chance and walking time);
  * **Teams** — each team's current assignment, or whether it is re-planning or stood down;
  * **Selected square** — its chance, priority, distance and direction from the last-seen point, how much has been
    searched, how its chance changed since the start, and *Mark as the last-seen location*;
  * **Details** (collapsed) — what changed in the last update ("square C6 dropped to 1.4 %; unsearched squares such
    as D7 gained") and the technical details of the current state;
  * fixed mission controls at the bottom: **Start search / Pause / Continue**, **+30 min** and **Restart**.
* **Three inputs:** who is missing (child / hiker / elderly), how many teams are available, and the last-seen
  square (click any square → *Mark as the last-seen location*; the pencil offers a link back to the reported one).
* **Three actions:** Start / Pause, +30 min, Restart. In the 2D view the same inputs and actions are ordinary
  Streamlit controls in a side panel with the same information.
* **Settings** (top right) holds everything else: detailed 100 m probability view, historical incident records,
  search time, planning method (LostTrail vs fixed patterns), model mismatch, scenario number and a demo-only
  "show the person's true location".
* **Past incidents** summarises 6,779 real search-and-rescue missions from New York State's open data (2012–2025):
  missions per year, how often people were found outside the planned search area (28 %), and by activity. It is
  context for planners — the agent does not use these records — with source, retrieval date and limitations shown.
* **Evidence** and **Method** open with a short plain-language view; the full academic material (confidence
  intervals, ablation, sensitivity, the historical-records study, equations, interactive examples and assumptions)
  sits in a collapsed **Technical reference** on each page, so nothing is lost for evaluators.
* **Evidence** shows whether it works (held-out experiments, ablation, sensitivity, historical-records study, and a
  side-by-side run on the current scenario). **Method** explains the reasoning with two interactive examples.

| | |
|---|---|
| ![Selected square](screenshots/03_square_selected.png) | ![2D map](screenshots/08_map_2d.png) |
| ![Past incidents](screenshots/09_past_incidents.png) | ![Evidence](screenshots/06_evidence.png) |
| ![Method](screenshots/07_method.png) | ![Technical reference](screenshots/10_technical_reference.png) |
| ![Mission landing](screenshots/11_mission_landing.png) | ![Selected cell explanation](screenshots/13_mission_cell.png) |
| ![Mission setup](screenshots/14_mission_setup.png) | ![3D terrain](screenshots/15_mission_3d.png) |
| ![Team assignments](screenshots/16_mission_teams.png) | ![Search log](screenshots/17_mission_log.png) |

### How the app is built

Python owns all state and all logic. The Mission page is **one custom Streamlit component**
(`ui/mapview/index.html`, plain JavaScript and MapLibre GL JS bundled locally, no build step); Python builds every
probability, explanation and map geometry for it in `ui/mission_view.py`. The Benchmark page's search screen in 3D
mode is likewise one component (`ui/terrain3d/index.html`, three.js) that draws both the map and the briefing
panel. When the user clicks a button, edits the mission or selects a square, the component sends a small message
such as `{"action": "advance", "nonce": …}`; the nonce makes Python handle each action exactly once. Python then
updates the simulation and sends back the terrain data and a panel state computed from the model
(`panel_state()` in `ui/terrain_view.py`) — the component never computes probabilities itself. The 2D map, the
automatic fallback and the Evidence, Past incidents and Method pages are ordinary Streamlit.

### About the 3D terrain

The look is adapted from my earlier project DisasterReady (visual-only height exaggeration with a contrast stretch,
an elevation-and-slope colour palette, a low raking sun with shadows, light fog, a diorama base and low-poly trees),
but the geometry is **not** DisasterReady's generator: it is exactly the terrain LostTrail's agent searches, so what
you see is what the model uses. Rendering is on demand (only when the camera moves or the data changes), shadows
are computed once per scenario and trees are instanced, so it runs smoothly on an ordinary laptop.

### Weather

On the synthetic Benchmark terrain there is no weather panel: live weather would be attached to a place that does not
exist. On the real-terrain Mission page weather is meaningful: the user chooses clear, rain, fog or snow, or presses
*Use current conditions here* to take Open-Meteo's current observation for the last-seen point (only the coordinates
are sent; CC BY 4.0). Each condition has documented effects on walking speed, searchers' sweep width and the chance
of sheltering in place; temperature and wind are shown for context only.

## Historical incident records

Records of earlier cases (where people were last seen and where they were found) could improve the starting map.
LostTrail keeps three kinds of records strictly apart:

| Kind | Status in LostTrail |
|---|---|
| **Real public records** | **Not used.** ISRID, the international lost-person database, is not publicly downloadable. New York State publishes [Forest Ranger search-and-rescue missions](https://data.ny.gov/d/u6hu-h7p5) (6,779 incidents, 2012–2025) with found coordinates, but the last-seen point only as a place name, so distance travelled cannot be computed (28 % of those subjects were found outside the planned search area). LostTrail's terrain is synthetic, so no real records apply to it. |
| **Synthetic demo records** | 42 invented cases in `data/incidents/synthetic_demo.csv`, used only to demonstrate the feature. Labelled "synthetic — not real incidents" everywhere they appear. |
| **Your own records** | A team can upload a CSV (`data/incidents/TEMPLATE.csv`). LostTrail uses only the distance travelled, cannot verify the records (they count as verified only if the file says so), and caps their influence. |

Records shape the starting map through a shrinkage-weighted mixture, `P0 = (1 − w)·P_model + w·P_hist` with
`w = w_max · n/(n+20)`, so a few records cannot dominate. The layer is **off by default**.

**What the tests showed (simulation, 300 held-out scenarios, person behaving differently from the model):**

* ✓ **Better calibrated map.** With records reflecting true behaviour, the person was inside the red squares 47 % of
  the time instead of 40 % (a perfectly calibrated map gives 50 %).
* ✗ **No improvement in finding people.** No variant found more people; with 200 records success fell by 3.7 points
  (95 % CI −6.7 to −1.0) because the likely area spread beyond what three teams can cover in eight hours.

Details and sources: [`docs/historical_data.md`](docs/historical_data.md).

## Project structure

```
losttrail/        config, terrain, pathfinding (A*, Dijkstra), belief (prior, Bayes), agents, simulation,
                  regions (500 m squares, priority classes), history (historical-records prior),
                  region (real terrain -> Terrain), behaviour (opt-in v3 mission model), explain (explanations)
experiments/      run_experiments.py (parallel paired suites), analyse.py (statistics, bootstrap CIs, figures)
results/          raw per-episode CSVs (incl. dev tuning runs), summary.json/.md, run_meta.json, figures/
tests/            74 pytest tests (agent, statistics, segments, historical prior, UI helpers, panel state, v3 region
                  data, mission model, explanations, and a check that saved v2 results reproduce exactly)
app.py            Streamlit app: pages, Mission and Benchmark action handling, 2D view
ui/               theme tokens + CSS, plain-language components, 2D map and evidence figures,
                  mapview/ (v3 Mission map: MapLibre bundled locally + region web assets) and mission_view.py
                  (the state Python sends to it), terrain3d/ + terrain_view.py (v2 Benchmark screen)
data/incidents/   import template and the synthetic demonstration records
data/regions/     triund/: 100 m model grid (model.npz), region.json, SOURCES.md, cached raw downloads
data/public/      snapshot of the NYS DEC search-and-rescue open dataset + SOURCE.md (provenance, limitations)
scripts/          build_region.py (real-terrain pipeline), screenshot capture, browser checks (check_ui.py), PDF builder
experiments/run_region.py  paired experiments on real terrain -> results/region/
report/           LostTrail_Report.pdf and its Markdown source
docs/             model_v3.md (v3 model, data, assumptions), viva_notes.md, historical_data.md
screenshots/      dashboard screenshots
```

## Assumptions and limitations

Stationary person; no false positives; detection independent between passes; map known perfectly; person always
inside the 5 km area (in real NYS data 28 % were found outside the planned search area); synthetic terrain; profile
parameters illustrative (inspired by Koester's lost-person behaviour research, not exact ISRID figures). The
distance model gives the last-seen square itself a low chance (people rarely stay exactly where they were last seen);
real deployments would add an explicit "stayed put" probability. See §8 of the report.

v3 (opt-in) addresses three of these on real terrain — a walking-time limit, an explicit stayed-put share and a
probability that the person is outside the mapped area — but its behaviour and weather effects are assumptions, not
fitted to data (we did not find a public dataset of Indian lost-person incidents). Further v3 limits: one region; the
DEM is a surface model (includes canopy); OSM completeness is unverified; weather is one current observation or a
user choice (no forecast); the person is simulated.
Decision support for trained responders, not a replacement for emergency services (India: call 112).

**Data attribution (v3):** Copernicus DEM GLO-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018,
provided under COPERNICUS by the European Union and ESA · ESA WorldCover 10 m 2021 (CC BY 4.0) · © OpenStreetMap
contributors (ODbL) · MapLibre GL JS (BSD-3-Clause) · optional current conditions: Open-Meteo (CC BY 4.0). Details: [`data/regions/triund/SOURCES.md`](data/regions/triund/SOURCES.md).

## References

Koopman, *Search and Screening* (1980) · Stone, *Theory of Optimal Search* (1975) · Koester, *Lost Person Behavior*
(2008) · Tobler (1993) hiking function · Hart, Nilsson & Raphael (1968) A\* · Dijkstra (1959) ·
Russell & Norvig, *AI: A Modern Approach*, 4th ed.

## License

MIT
