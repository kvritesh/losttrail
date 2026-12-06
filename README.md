# 🧭 LostTrail — An Intelligent Bayesian Search & Rescue Agent

LostTrail is a Python AI agent that directs search teams looking for a person lost in forest or hill terrain.
It keeps a **probability map** of where the person could be, updates it with **Bayes' rule** after every
unsuccessful search, and sends each team to the area with the **highest expected chance of detection per minute**,
using **A\*** to plan routes over slopes, rivers, trails and cliffs.

Built for the CIA-3 Artificial Intelligence practical (Intelligent AI Agent in Python).

![Live mission](screenshots/03_mission_end_truth.png)

## Why this problem

When a trekker or pilgrim goes missing, volunteer and forest-department teams usually choose search areas by
intuition. Professional search and rescue uses Bayesian search theory (it located the Air France 447 wreck in
2011), but low-resource teams have no tool for it. LostTrail shows how such an agent works and measures how much
it helps.

## The agent

| PEAS | |
|---|---|
| **Performance** | probability of finding the person within the time budget, time to find, distance walked |
| **Environment** | 50 × 50 grid of 100 m cells (5 km × 5 km), hidden stationary person |
| **Actuators** | move each team to a neighbouring cell; entering a cell searches it |
| **Sensors** | team GPS position, found / not found, terrain map |

Environment: partially observable, stochastic, sequential, static, discrete.
Agent type: **model-based** (belief state over the hidden location) and **utility-based** (maximises expected
detection per minute).

```
Percept ─► Bayesian belief update ─► top-K candidate cells ─► A* travel time ─► utility U ─► move & search
   ▲                                                                                              │
   └──────────────────────────────────────── next percept ◄──────────────────────────────────────┘
```

| Component | Method |
|---|---|
| Prior | lognormal distance from the last known point ÷ 2πr × terrain affinity (trails, rivers, slopes) |
| Detection | Koopman: `pd = 1 − exp(−W·L/A)` with sweep width W by vegetation (open 0.80, forest 0.50, dense 0.30) |
| Belief update | `P'(s) = P(s)(1−pd) / (1 − P(s)pd)`, `P'(c) = P(c) / (1 − P(s)pd)` |
| Decision | `U = Σ P(x)·pd(x) along the path ÷ A* travel minutes` (3 teams share one belief, no double-claiming) |
| Pathfinding | A* on an 8-connected grid, Tobler's hiking function, octile heuristic (admissible) |
| Termination | found · time budget used · cumulative POS ≥ 0.95 · no useful action |

## Results (100 paired scenarios, 3 teams, 8 h)

Every strategy faces the same terrain, the same hidden person and the same detection luck (common random numbers).

| Experiment | Strategy | Found | Mean time (min) | Detection AUC |
|---|---|---|---|---|
| A: agent model correct | **Bayesian agent** | **31 %** | **400** | **0.168** |
| | Expanding square | 23 % | 412 | 0.142 |
| | Lawnmower sweep | 10 % | 446 | 0.070 |
| B: model mismatch (+30 %) | **Bayesian agent** | **27 %** | **405** | **0.156** |
| | Expanding square | 22 % | 429 | 0.106 |
| | Lawnmower sweep | 10 % | 442 | 0.080 |

Bayesian vs lawnmower: McNemar p = 4.9 × 10⁻⁵ (A), 0.0023 (B). Bayesian vs expanding square: Wilcoxon
p = 0.045 (A), 0.028 (B); the success-rate difference against expanding square is not significant (McNemar
p = 0.077, 0.27). Not-found runs count as 8 h in the time column.

![Detection curves](results/figures/detection_curves.png)

## Run it

Requires Python 3.10 or newer.

```bash
git clone https://github.com/kvritesh/losttrail.git
cd losttrail
python -m venv .venv
.venv\Scripts\activate                       # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

streamlit run app.py                         # dashboard at http://localhost:8501
python -m pytest -q                          # 24 tests
python -m experiments.run_experiments        # 100 paired scenarios x 2 experiments (~2-3 min)
python -m experiments.analyse                # statistics + figures in results/
```

Pre-computed results are already in `results/`, so the dashboard's Experiments tab works straight after cloning.

## Dashboard

* **Live mission** — terrain and team paths, live belief heatmap, KPIs (POS, entropy, max P), and a
  *Why this decision?* table showing each candidate's P, pd, travel time and utility.
* **Head-to-head** — Bayesian agent vs a baseline on the same scenario.
* **Experiments** — detection curves and paired statistical tests from `results/`.
* **How it works** — PEAS and equations.

| | |
|---|---|
| ![Head to head](screenshots/04_head_to_head.png) | ![Experiments](screenshots/05_experiments.png) |

## Project structure

```
losttrail/        core package: config, terrain, pathfinding (A*), belief (prior + Bayes), agents, simulation
experiments/      run_experiments.py (paired seeded runs), analyse.py (stats + figures)
results/          CSVs, summary.json/md, figures/
tests/            pytest suite (Bayes update, A* optimality, reproducibility, information hiding)
app.py            Streamlit command centre
scripts/          screenshot capture, report builder
report/           project report (Markdown + PDF)
docs/             viva notes
screenshots/      dashboard screenshots
```

## Assumptions and limitations

Stationary person; no false positives; detection independent between passes; map known perfectly; person always
inside the 5 km area; profile parameters are illustrative (inspired by Koester's lost-person behaviour research,
not exact ISRID figures); terrain is synthetic. See the report for discussion.

## References

* Koopman, B. O. *Search and Screening* (1946/1980).
* Stone, L. D. *Theory of Optimal Search* (1975).
* Koester, R. J. *Lost Person Behavior* (2008).
* Tobler, W. "Three presentations on geographical analysis and modeling" (1993) — hiking function.
* Hart, Nilsson & Raphael. "A Formal Basis for the Heuristic Determination of Minimum Cost Paths" (1968).
* Russell & Norvig. *Artificial Intelligence: A Modern Approach*, 4th ed.

## License

MIT
