# 🧭 LostTrail — An Intelligent Bayesian Search & Rescue Agent

LostTrail is a Python AI agent that directs search teams looking for a person lost in forest or hill terrain.
It keeps a **probability map** of where the person could be, updates it with **Bayes' rule** after every
unsuccessful search, and sends each team where the **expected chance of detection per minute** is highest —
using a **Dijkstra** travel-time field to find candidates and **A\*** to plan routes over slopes, rivers, trails and
cliffs. Three teams share one belief and coordinate through expected-posterior discounting.

The full project report is in [`report/LostTrail_Report.pdf`](report/LostTrail_Report.pdf).

![LostTrail search screen](screenshots/02_search_1h.png)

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
| Run the 56 tests | `python -m pytest -q` |
| Re-run all experiments (~9 min with 24 processes) | `python -m experiments.run_experiments` |
| Only one suite | `python -m experiments.run_experiments --suite main` (`ablation`, `sensitivity`, `history`, `dev`) |
| Calibration of the starting map | `python -m experiments.calibration` |
| Recompute statistics and figures | `python -m experiments.analyse` |
| Rebuild the PDF report | `python scripts/build_report.py` |
| Recapture screenshots (dashboard on port 8517) | `python scripts/capture_screenshots.py` |

Pre-computed results are included in `results/`, so the Evidence tab works straight after cloning. The 3D view
loads three.js from the jsDelivr CDN, so it needs internet access; without it the app shows the 2D map.
The report and screenshot scripts additionally need `pip install markdown playwright` and Microsoft Edge.

## Using LostTrail

LostTrail opens on a single screen: a terrain map and a short briefing. Everything technical is one click away,
not in the way.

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
* **The briefing** says, in one sentence, where the person most likely is and how sure we are; lists where each
  team is going and how long the walk is; and, after every advance, explains **what changed** ("square F8 dropped
  to 2.0 %; unsearched squares such as F5 gained").
* **The side panel** is ordered by what a coordinator needs: *Situation* (who, how many teams, last seen), *Search
  progress* (time, likely area, ground searched, chance found so far), a one-sentence *Recommendation* taken from
  the agent's current plan, the three actions, *Teams*, and the *Selected square*.
* **Three inputs:** who is missing (child / hiker / elderly), how many teams are available, and the last-seen
  square (click any square → *Mark as the last-seen location*).
* **Three actions:** Start / Pause, +30 min, Restart.
* **Settings** (top right) holds everything else: detailed 100 m probability view, historical incident records,
  search time, planning method (LostTrail vs fixed patterns), model mismatch, scenario number and a demo-only
  "show the person's true location".
* **Past incidents** summarises 6,779 real search-and-rescue missions from New York State's open data (2012–2025):
  missions per year, how often people were found outside the planned search area (28 %), and by activity. It is
  context for planners — the agent does not use these records — with source, retrieval date and limitations shown.
* **Evidence** and **Method** open with a short plain-language view; the full academic material (confidence
  intervals, ablation, sensitivity, the historical-records study, equations, interactive examples and assumptions)
  sits in a collapsed **Technical reference** on each tab, so nothing is lost for evaluators.
* **Evidence** shows whether it works (held-out experiments, ablation, sensitivity, historical-records study, and a
  side-by-side run on the current scenario). **Method** explains the reasoning with two interactive examples.

| | |
|---|---|
| ![Selected square](screenshots/03_square_selected.png) | ![2D map](screenshots/08_map_2d.png) |
| ![Past incidents](screenshots/09_past_incidents.png) | ![Evidence](screenshots/06_evidence.png) |
| ![Method](screenshots/07_method.png) | ![Technical reference](screenshots/10_technical_reference.png) |

### About the 3D terrain

The look is adapted from my earlier project DisasterReady (visual-only height exaggeration with a contrast stretch,
an elevation-and-slope colour palette, a low raking sun with shadows, light fog, a diorama base and low-poly trees),
but the geometry is **not** DisasterReady's generator: it is exactly the terrain LostTrail's agent searches, so what
you see is what the model uses. Rendering is on demand (only when the camera moves or the data changes), shadows
are computed once per scenario and trees are instanced, so it runs smoothly on an ordinary laptop.

### Why there is no weather panel

The terrain is synthetic, so live weather would have to be attached to a place that does not exist — that would be
presenting invented conditions as data. A "simulated weather" panel would add fiction without changing what the
model computes. Weather would become meaningful only with a real-terrain version, where it could change detection
probabilities (visibility) and walking speeds; that is listed as future work.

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
                  regions (500 m squares, priority classes), history (historical-records prior)
experiments/      run_experiments.py (parallel paired suites), analyse.py (statistics, bootstrap CIs, figures)
results/          raw per-episode CSVs (incl. dev tuning runs), summary.json/.md, run_meta.json, figures/
tests/            56 pytest tests (agent, statistics, segments, historical prior, UI helpers)
app.py            Streamlit console (tabs and layout)
ui/               theme tokens + CSS, plain-language components, 2D map and evidence figures,
                  terrain3d/ (Three.js 3D terrain component, no build step) and terrain_view.py (its data)
data/incidents/   import template and the synthetic demonstration records
data/public/      snapshot of the NYS DEC search-and-rescue open dataset + SOURCE.md (provenance, limitations)
scripts/          screenshot capture, PDF report builder
report/           LostTrail_Report.pdf and its Markdown source
docs/             viva_notes.md, historical_data.md
screenshots/      dashboard screenshots
```

## Assumptions and limitations

Stationary person; no false positives; detection independent between passes; map known perfectly; person always
inside the 5 km area (in real NYS data 28 % were found outside the planned search area); synthetic terrain; profile
parameters illustrative (inspired by Koester's lost-person behaviour research, not exact ISRID figures). The
distance model gives the last-seen square itself a low chance (people rarely stay exactly where they were last seen);
real deployments would add an explicit "stayed put" probability. See §8 of the report.

## References

Koopman, *Search and Screening* (1980) · Stone, *Theory of Optimal Search* (1975) · Koester, *Lost Person Behavior*
(2008) · Tobler (1993) hiking function · Hart, Nilsson & Raphael (1968) A\* · Dijkstra (1959) ·
Russell & Norvig, *AI: A Modern Approach*, 4th ed.

## License

MIT
