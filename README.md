# 🧭 LostTrail — An Intelligent Bayesian Search & Rescue Agent

LostTrail is a Python AI agent that directs search teams looking for a person lost in forest or hill terrain.
It keeps a **probability map** of where the person could be, updates it with **Bayes' rule** after every
unsuccessful search, and sends each team where the **expected chance of detection per minute** is highest —
using a **Dijkstra** travel-time field to find candidates and **A\*** to plan routes over slopes, rivers, trails and
cliffs. Three teams share one belief and coordinate through expected-posterior discounting.

The full project report is in [`report/LostTrail_Report.pdf`](report/LostTrail_Report.pdf).

![Live mission](screenshots/03_mission_end_truth.png)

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
| Run the 39 tests | `python -m pytest -q` |
| Re-run all experiments (~9 min with 24 processes) | `python -m experiments.run_experiments` |
| Only one suite | `python -m experiments.run_experiments --suite main` (`ablation`, `sensitivity`, `dev`) |
| Recompute statistics and figures | `python -m experiments.analyse` |
| Rebuild the PDF report | `python scripts/build_report.py` |
| Recapture screenshots (dashboard on port 8517) | `python scripts/capture_screenshots.py` |

Pre-computed results are included in `results/`, so the dashboard's Experiments tab works straight after cloning.
The report and screenshot scripts additionally need `pip install markdown playwright` and Microsoft Edge.

## Dashboard — SAR planning console

A map-first operations console built with Streamlit and Plotly (dark theme, Inter + JetBrains Mono, one amber accent
reserved for the agent):

* **Live mission** — one large operational map: hillshaded terrain with the Bayesian belief overlaid
  (power-scaled so concentrations stand out), 50 % / 90 % probability-containment contours, numbered team markers,
  walked paths and dashed lines to each team's current target. Switch to a pure terrain layer to see searched
  ground. Playback controls (Play / Pause, Step, +30 min, Run to end) run as a Streamlit fragment, so only the
  console re-renders. A right-hand rail shows mission status and clock, probability of success, containment areas,
  entropy, a **Why this decision?** inspector (candidates in readable units — P %, pd, walking minutes, utility in
  % per hour, with comparison bars) and team tasking with ETAs.
* **Head-to-head** — the Bayesian agent and a baseline on the same scenario, with a factual verdict line, mirrored
  maps and an overlaid probability-of-success timeline.
* **Experiments** — interactive charts computed from the saved results: detection curves, a forest plot of paired
  differences with bootstrap 95 % CIs, the ablation study, sensitivity small multiples and a profile breakdown.
* **How it works** — architecture diagram, PEAS, and interactive calculators for the Bayes update, the utility rule
  and the detection formula.

| | |
|---|---|
| ![Mid-mission](screenshots/02_mission_1h.png) | ![Head to head](screenshots/05_head_to_head.png) |
| ![Experiments](screenshots/06_experiments.png) | ![How it works](screenshots/07_how_it_works.png) |

## Project structure

```
losttrail/        config, terrain, pathfinding (A*, Dijkstra), belief (prior, Bayes), agents, simulation
experiments/      run_experiments.py (parallel paired suites), analyse.py (statistics, bootstrap CIs, figures)
results/          raw per-episode CSVs (incl. dev tuning runs), summary.json/.md, run_meta.json, figures/
tests/            39 pytest tests (agent, statistics, UI helpers)
app.py            Streamlit console (tabs and layout)
ui/               theme tokens + CSS, HTML components, Plotly figures
scripts/          screenshot capture, PDF report builder
report/           LostTrail_Report.pdf and its Markdown source
docs/             viva_notes.md
screenshots/      dashboard screenshots
```

## Assumptions and limitations

Stationary person; no false positives; detection independent between passes; map known perfectly; person always
inside the 5 km area; synthetic terrain; profile parameters illustrative (inspired by Koester's lost-person
behaviour research, not exact ISRID figures). See §8 of the report.

## References

Koopman, *Search and Screening* (1980) · Stone, *Theory of Optimal Search* (1975) · Koester, *Lost Person Behavior*
(2008) · Tobler (1993) hiking function · Hart, Nilsson & Raphael (1968) A\* · Dijkstra (1959) ·
Russell & Norvig, *AI: A Modern Approach*, 4th ed.

## License

MIT
