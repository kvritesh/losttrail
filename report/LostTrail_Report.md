# LostTrail: An Intelligent Bayesian Search & Rescue Agent

**Course:** Artificial Intelligence — CIA-3 Practical Assignment
**Team members (name, register no.):** ______________________________________________

**Submitted to:** ______________________________ · **Date:** 7 December 2026

**Repository:** https://github.com/kvritesh/losttrail

---

## Abstract

LostTrail is a Python-based intelligent agent that coordinates search teams looking for a person lost in forest
or hill terrain. The agent maintains a probability distribution (belief state) over 2,500 terrain cells, built from
lost-person behaviour and terrain features. After every unsuccessful search it updates this belief with Bayes'
rule, and it chooses where each team goes next by maximising the expected probability of detection per minute,
with travel times computed by A\* search over a terrain cost model based on Tobler's hiking function. In 100
paired, reproducible simulations, the agent found the missing person in 31 % of scenarios within an 8-hour
operational period, against 23 % for an expanding-square search and 10 % for a lawnmower grid sweep, and it
remained the best strategy when its behavioural model was deliberately wrong.

## 1. Problem and motivation

Every year trekkers, pilgrims, children and elderly people go missing in forests and hills. Search teams are few,
terrain is slow to cross, and the chance of survival falls with every hour. Professional search and rescue uses
*Bayesian search theory*: keep a probability map of where the person might be, search where the expected payoff
is highest, and treat every empty search as evidence. The same theory located the USS Scorpion (1968) and the Air
France 447 wreck (2011). Volunteer and forest-department teams in low-resource settings rarely have such tools and
usually pick search areas by intuition or sweep areas systematically.

**Target users:** forest departments, state disaster response teams and volunteer mountain-rescue groups.

**Goal:** build an agent that decides, step by step, where each search team should go, and show quantitatively
that it beats standard non-intelligent search patterns.

## 2. Agent design

### 2.1 PEAS

| | |
|---|---|
| **Performance measure** | probability of finding the person within the time budget; time to find; distance walked |
| **Environment** | 50 × 50 grid of 100 m cells (5 km × 5 km) with elevation, slope, vegetation, rivers, trails and cliffs; one hidden, stationary missing person |
| **Actuators** | move each team to one of the 8 neighbouring cells; every cell entered is searched |
| **Sensors** | team positions (GPS), outcome of each search (found / not found), the terrain map |

### 2.2 Environment properties

| Property | Value | Reason |
|---|---|---|
| Observability | Partially observable | the person's location is hidden |
| Determinism | Stochastic | a search of the right cell can still miss (pd < 1) |
| Episodic / sequential | Sequential | every search changes later decisions |
| Static / dynamic | Static | the person is assumed stationary |
| Discrete / continuous | Discrete | grid cells and moves |
| Agents | Single agent controlling 3 teams | teams share one belief map |

### 2.3 Agent type

LostTrail is a **model-based, utility-based agent** (Russell & Norvig, ch. 2). It is model-based because it keeps an
internal state — the belief map — describing the part of the world it cannot observe. It is utility-based because
it ranks actions by expected detection per minute rather than simply moving towards a goal.

### 2.4 Agent loop

1. **Perceive:** a team enters a cell and reports *found* or *not found*.
2. **Update:** the belief map is updated with Bayes' rule (Section 3.3).
3. **Decide:** when a team reaches its target, the agent shortlists the K = 12 most promising cells, computes A\*
   routes to each, scores them by utility and picks the best (Section 3.4).
4. **Act:** the team walks the A\* path, searching every cell it enters.

Teams act asynchronously: the team whose clock is earliest acts next, so evidence reaches the shared belief in
true time order. Cells already on another team's path are excluded, so teams do not duplicate work.

### 2.5 Software architecture

```
app.py (Streamlit dashboard)          experiments/ (batch runs, statistics, figures)
          │                                     │
          └──────────► simulation.py ◄──────────┘
                    Environment (hidden truth)  ⇄  Agent (percepts only)
                         │                            │
                    terrain.py                 belief.py · pathfinding.py · agents.py
```

| Module | Responsibility |
|---|---|
| `config.py` | simulation constants and lost-person profiles |
| `terrain.py` | seeded terrain generation, travel-time and detection grids |
| `pathfinding.py` | A\* search |
| `belief.py` | prior, Bayesian belief map, hidden-person generator |
| `agents.py` | Bayesian agent and the two baselines (common interface) |
| `simulation.py` | environment, scenarios, episode loop, metrics |

The environment is the only component that knows where the person is. Agents receive `Percept` objects
(time, position, found) and nothing else; an automated test checks that the agent code never references the
hidden location.

## 3. AI methodology

### 3.1 Prior probability map

The prior combines how far lost people typically travel with where they tend to go:

P₀(c) = (1/Z) · D(r_c) · A(c) · R(c)

* **Distance term.** Distance from the last known point (LKP) follows a lognormal distribution with density f(r).
  Converting a distance density into a density per unit area requires dividing by the circumference of the ring at
  radius r: **D(r) = f(r) / (2πr)**, with r floored at half a cell.
* **Terrain affinity A(c).** Multipliers for trails (people follow paths), riverbanks (people follow drainage),
  steep slopes (avoided) and dense vegetation.
* **Reachability R(c)** is 0 for cells cut off by cliffs.
* **Z** normalises the map to sum to 1.

| Profile | Median distance | σ | Trail | River | Steep |
|---|---|---|---|---|---|
| Child | 0.8 km | 0.6 | ×1.3 | ×1.2 | ×0.4 |
| Hiker | 1.5 km | 0.6 | ×2.0 | ×1.5 | ×0.3 |
| Elderly | 0.6 km | 0.5 | ×1.0 | ×1.3 | ×0.2 |

These values are illustrative, inspired by lost-person behaviour research (Koester, ISRID); they are not exact
database figures.

### 3.2 Detection probability

Using Koopman's random-search formula, one pass through a cell of area A with track length L and sweep width W
detects a person present with probability

**pd(c) = 1 − exp(−W(c)·L / A)**

With L = 100 m and A = 10,000 m²: open ground (W = 160 m) gives pd = 0.80, forest (W = 70 m) 0.50, dense
vegetation (W = 35 m) 0.30. pd is capped at 0.95 so no cell is ever ruled out completely. Two passes give
1 − (1 − pd)², which is why revisiting a promising cell can be worthwhile.

### 3.3 Bayesian belief update

If a team searches cell s with detection probability pd and does not find the person:

P(not found | person in s) = 1 − pd,  P(not found | person elsewhere) = 1,  P(not found) = 1 − P(s)·pd

By Bayes' rule:

**P′(s) = P(s)(1 − pd) / (1 − P(s)·pd)**  and  **P′(c) = P(c) / (1 − P(s)·pd)** for every other cell c.

*Example.* With P(s) = 0.20 and pd = 0.5, the denominator is 0.90, so P′(s) = 0.10 / 0.90 = 0.111 and a cell
that had 0.05 rises to 0.0556. Probability flows out of searched cells into the rest of the map — the dashboard's
belief heatmap shows this "migration" live.

The agent also tracks the **cumulative probability of success**, POS = 1 − ∏ₖ (1 − Pₖ(sₖ)·pdₖ), and the
**entropy** H = −Σ P log₂ P of its belief (maximum log₂ 2500 ≈ 11.3 bits).

### 3.4 Utility-based decision making

Searching the single most probable cell ignores travel time. The agent instead maximises the expected probability
of detection per minute along the whole path (every cell on the path is searched):

**U(path to c) = Σ_{x ∈ path} P(x)·pd(x) / T(path)**

Only cells not claimed by another team count. To keep decisions fast, U is evaluated for the K = 12 cells with
the largest P·pd.

*Example.* Cell A: P = 0.08, pd = 0.5, T = 10 min → U = 0.0040 / min. Cell B: P = 0.12, pd = 0.3,
T = 30 min → U = 0.0012 / min. The agent chooses A although B is more probable.

**Why a greedy rule?** Without travel costs, searching the cell with the highest P·pd/cost is provably optimal
(Blackwell). With travel costs the problem becomes NP-hard (related to orienteering / TSP), and the exact POMDP
over 2,500 cells is intractable, so a myopic utility rule with lookahead along the path is the practical choice.

### 3.5 A\* pathfinding

Teams move on an 8-connected grid. The cost of entering cell n is

cost = step_length × t_cell(n) + river_penalty(n), step_length ∈ {1, √2}

where t_cell is the minutes needed to cross 100 m, from **Tobler's hiking function**
v = 6·exp(−3.5·(tan θ + 0.05)) km/h, multiplied by 1.4 in forest, 2.0 in dense vegetation and 0.7 on trails.
Crossing a river away from a trail costs an extra 10 minutes; the steepest 5 % of cells are impassable cliffs and
diagonal moves may not cut past them.

The heuristic is the octile distance times the cheapest possible cost per cell,
**h(n) = t_min · (max(dx, dy) + (√2 − 1)·min(dx, dy))**. No step can cost less than step_length × t_min, so h never
overestimates: it is **admissible** and A\* returns optimal routes. A test confirms that A\* and Dijkstra (A\* with
h = 0) return identical costs on random grids.

### 3.6 Termination

The episode stops when (1) the person is found; (2) every team has used the time budget (8 h); (3) the cumulative
POS reaches 0.95 — the area is considered cleared and the search should be expanded; or (4) no action has
meaningful utility.

## 4. Simulation design

**Terrain** is generated from a seed: elevation is the sum of three octaves of Gaussian-smoothed noise (0–600 m);
slope comes from the elevation gradient; vegetation from a second noise field (open / forest / dense); rivers
follow steepest descent from two high points; trails are themselves planned with A\* over gentle ground from a
road-head base camp through the LKP to a second trailhead. A flood fill marks cells reachable from base camp.

**The missing person** is drawn from the *true* behaviour profile. In Experiment A this equals the agent's model.
In Experiment B the person wanders 30 % further, with a wider distance spread and weaker terrain preferences than
the agent assumes, testing robustness to a wrong model.

**Search teams** (3) start at base camp, move one cell at a time paying the A\* time cost, and search each cell
they enter. Detection outcomes use *common random numbers*: the k-th search of the true cell uses the same random
draw for every strategy, so luck is identical across strategies.

## 5. Experiments

### 5.1 Strategies compared

* **Bayesian agent** — this project.
* **Lawnmower sweep** — the area is split into three strips; each team sweeps its strip row by row
  (boustrophedon), starting from the corner nearest base camp, skipping searched cells and using A\* to get
  around obstacles.
* **Expanding square** — the standard search-and-rescue pattern: teams search rings of increasing distance around
  the LKP.

All three use the same terrain, person, start point, movement model, detection model, budget and random numbers.
Only the decision policy differs.

### 5.2 Setup

100 scenarios generated from master seed 2026 (`numpy.random.SeedSequence`), profiles cycled child → hiker →
elderly, 3 teams, 8-hour budget. Each scenario is run with all three strategies (paired design), for both
experiments: 600 episodes in about 2.5 minutes. Re-running reproduces identical CSV files.

**Metrics:** success rate; time to find (not-found = 480 min); area under the detection curve (AUC, fraction found
over time, normalised); distance walked; revisits. **Statistics:** McNemar's exact test on paired success,
Wilcoxon signed-rank test on paired time to find.

### 5.3 Results

| Experiment | Strategy | Found | Mean time (min) | Mean time if found | AUC | Distance (km) |
|---|---|---|---|---|---|---|
| A | **Bayesian agent** | **31 %** | **400** | 220 | **0.168** | 42.2 |
| A | Expanding square | 23 % | 412 | 184 | 0.142 | 37.6 |
| A | Lawnmower sweep | 10 % | 446 | 144 | 0.070 | 33.4 |
| B | **Bayesian agent** | **27 %** | **405** | 203 | **0.156** | 42.8 |
| B | Expanding square | 22 % | 429 | 248 | 0.106 | 39.0 |
| B | Lawnmower sweep | 10 % | 442 | 97 | 0.080 | 33.2 |

| Comparison | Only Bayesian found | Only rival found | McNemar p | Wilcoxon p |
|---|---|---|---|---|
| A: vs lawnmower | 24 | 3 | 4.9 × 10⁻⁵ | 0.0016 |
| A: vs expanding square | 12 | 4 | 0.077 | 0.045 |
| B: vs lawnmower | 23 | 6 | 0.0023 | 0.055 |
| B: vs expanding square | 9 | 4 | 0.27 | 0.028 |

![Detection curves](../results/figures/detection_curves.png)

![Success by profile](../results/figures/success_by_profile.png)

### 5.4 Discussion

* The Bayesian agent finds the person **three times as often as the lawnmower sweep** (31 % vs 10 %); the
  difference is highly significant. The detection curve is above both baselines for almost the whole mission.
* Against the **expanding square**, a strong pattern that already uses the LKP, the agent finds the person more
  often (31 % vs 23 %) and significantly sooner (Wilcoxon p = 0.045), but the success-rate difference alone is not
  significant with 100 scenarios. We report this honestly: much of the benefit of "search near the LKP first" is
  shared by both; the agent's extra gain comes from terrain-aware probabilities and travel-time reasoning.
* Under **model mismatch** the agent's advantage shrinks (27 % vs 22 %) but does not disappear: Bayesian updating
  keeps correcting a wrong prior with evidence.
* Per profile, the agent's advantage is largest for **hikers** (21 % vs 6 % for expanding square), whose
  trail-following behaviour the prior captures, and smallest for elderly people, who stay close to the LKP where
  every strategy searches first.
* The low absolute success rates reflect a realistic workload: three teams can search only about 15 % of a 25 km²
  area in 8 hours. The agent walks further and revisits more cells — it deliberately crosses already-searched
  ground to reach high-utility areas and returns to promising cells because pd < 1.

## 6. Dashboard

A dark-themed Streamlit "command centre" (`streamlit run app.py`):

* **Live mission:** terrain with trails, rivers, cliffs and team paths; the live belief heatmap (log scale); KPIs
  (mission time, cumulative POS, maximum cell probability, entropy); and a *Why this decision?* table listing each
  candidate's P, pd, travel time and utility, so the agent's reasoning is visible.
* **Head-to-head:** the Bayesian agent and a baseline run on the same scenario side by side.
* **Experiments:** detection curves and statistical tests from the saved results.
* **How it works:** PEAS and equations.

## 7. Testing

24 automated tests (`pytest`) cover: the Bayes update against hand-computed values, the two-pass closed form,
zero-detection invariance, the prior being a valid distribution, A\* optimality against Dijkstra on 10 random
grids, impassable targets, terrain reproducibility, reachability of the person and LKP, detection bounds, strict
information hiding, deterministic simulations for every strategy, valid moves and time budget, and correct utility
ranking.

## 8. Assumptions and limitations

* The missing person is stationary (no motion model).
* No false positives; detection is independent between passes.
* The map is known perfectly and is synthetic; profile parameters are illustrative.
* The person is always inside the 5 km area (real searches keep "rest of world" probability).
* Teams are points moving at deterministic speed; the decision rule is greedy rather than globally optimal.

## 9. Conclusion and future work

LostTrail demonstrates a complete model-based, utility-based intelligent agent: it perceives search outcomes,
maintains a Bayesian belief over a hidden state, reasons about utility and travel time, plans with A\* and acts
through multiple coordinated teams. In controlled, reproducible experiments it clearly outperforms a systematic
sweep and is at least as good as, and faster than, a standard expanding-square search, even when its model is
wrong.

Future work: a motion model for a moving person (prediction step P ← P·M, i.e. a Bayes filter); real elevation
data (SRTM) and field-measured sweep widths; drones and thermal cameras as additional sensors; and non-myopic
planning (e.g. Monte Carlo tree search over multi-step routes).

## References

1. Koopman, B. O. *Search and Screening: General Principles with Historical Applications.* 1980.
2. Stone, L. D. *Theory of Optimal Search.* Academic Press, 1975.
3. Koester, R. J. *Lost Person Behavior.* dbS Productions, 2008.
4. Tobler, W. *Three Presentations on Geographical Analysis and Modeling.* NCGIA, 1993.
5. Hart, P., Nilsson, N., Raphael, B. "A Formal Basis for the Heuristic Determination of Minimum Cost Paths."
   *IEEE Trans. Systems Science and Cybernetics*, 1968.
6. Russell, S., Norvig, P. *Artificial Intelligence: A Modern Approach*, 4th ed. Pearson, 2021.

## Appendix: Screenshots

![Mission start](../screenshots/01_mission_start.png)

![Mission after 2 hours](../screenshots/02_mission_2h.png)

![Mission end with true location revealed](../screenshots/03_mission_end_truth.png)

![Head-to-head](../screenshots/04_head_to_head.png)

![Experiments](../screenshots/05_experiments.png)

![How it works](../screenshots/06_how_it_works.png)
