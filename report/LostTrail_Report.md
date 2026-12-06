<div class="title-page" markdown="1">

<h1>LostTrail</h1>
<div class="subtitle">An Intelligent Bayesian Search &amp; Rescue Agent</div>

Project Report — Artificial Intelligence Practical Assignment

<table>
<tr><td>Name</td><td>Venkata Ritesh Kommuri</td></tr>
<tr><td>USN / Registration No.</td><td>210248047</td></tr>
<tr><td>Degree</td><td>B.Tech Computer Science and Engineering</td></tr>
<tr><td>Institution</td><td>S-VYASA Deemed to be University</td></tr>
<tr><td>Course</td><td>Artificial Intelligence</td></tr>
<tr><td>Course Code</td><td>BTAM531</td></tr>
<tr><td>Assessment</td><td>CIA-3</td></tr>
<tr><td>Submitted to</td><td>______________________________</td></tr>
<tr><td>Date of submission</td><td>7 December 2026</td></tr>
<tr><td>Source code</td><td>https://github.com/kvritesh/losttrail</td></tr>
</table>

</div>

## Abstract

LostTrail is a Python intelligent agent that coordinates search teams looking for a person lost in forest or hill
terrain. It is a **model-based, utility-based agent**: it maintains a probability distribution (belief state) over
2,500 terrain cells, built from lost-person behaviour and terrain features; it updates the belief with **Bayes'
rule** after every unsuccessful search; and it sends each team to the place with the highest **expected
probability of detection per minute**, using a Dijkstra travel-time field to generate candidates and **A\*** search
to plan routes over a terrain model based on Tobler's hiking function. Three teams share one belief and coordinate
through expected-posterior discounting.

The agent was evaluated on 300 held-out, paired scenarios in which every strategy faced the same terrain, missing
person and detection luck. With three teams and an 8-hour operational period it found the person in **39.7 %** of
scenarios, compared with 28.3 % for the standard expanding-square search and 11.7 % for a lawnmower grid sweep
(differences +11.3 and +28.0 percentage points, both with 95 % confidence intervals excluding zero,
p < 10⁻⁵). It remained the best strategy when its behavioural model was deliberately wrong, for every number of
teams from one to four and for every time budget tested. An ablation study shows that the gain comes mainly from
reasoning about travel time. An optional historical-records layer was designed after finding that no public
dataset provides both last-seen and found coordinates; in simulation it improved the calibration of the starting
map but not the number of people found.

Version 3 runs the same, unchanged agent on **real terrain around Triund (Himachal Pradesh)** built from public
elevation, land-cover and OpenStreetMap data, with a map-first mission interface and an **opt-in mission model**
(walking-time limit, stayed-put share, probability outside the mapped area, and documented effects of person and
weather inputs). On 300 paired real-terrain scenarios with simulated missing people, the original agent found the
person in 34.7 % of cases against 12.7 % for the expanding square; with the mission model it found 47.0 % against
38.0 % for the original starting map (+9.0 percentage points, 95 % CI +4.7 to +13.3).

<div class="toc" markdown="1">

## Contents

1. Introduction
2. Background
3. Agent Design
4. Methodology: the AI Components
5. Simulation Environment
6. Experimental Methodology
7. Results
8. Discussion
9. Implementation and Testing
10. Version 3: Real Terrain and the Mission Model
11. Conclusion and Future Work
12. References
13. Appendix A — Application Screenshots
14. Appendix B — How to Run

</div>

<div class="page-break"></div>

## 1. Introduction

### 1.1 Problem

Every year trekkers, pilgrims, children and elderly people go missing in forests and hills. Search teams are few,
terrain is slow to cross, and the chance of survival falls with every hour. Professional search and rescue (SAR)
organisations use *Bayesian search theory*: keep a probability map of where the person might be, search where the
expected payoff is highest, and treat every empty search as evidence. The same theory located the USS Scorpion
(1968) and the wreck of Air France 447 (2011). Volunteer and forest-department teams in low-resource settings
rarely have such tools; they usually choose search areas by intuition or sweep areas systematically.

### 1.2 Objectives

1. Design an intelligent agent that decides, step by step, where each of several search teams should go.
2. Ground every decision in standard, explainable AI and search-theory methods.
3. Measure, with a fair and reproducible experiment, whether the agent beats standard non-intelligent search
   patterns, and which of its components are responsible.
4. Provide an interactive dashboard that makes the agent's reasoning visible.

### 1.3 Target users

Forest departments, state disaster response forces and volunteer mountain-rescue groups.

### 1.4 Scope

The environment is simulated (synthetic terrain, simulated missing person). The project demonstrates and evaluates
the decision-making agent; it is not a field-ready operational tool.

## 2. Background

**Intelligent agents.** An agent perceives its environment through sensors and acts through actuators. A
*model-based* agent keeps internal state about the parts of the world it cannot observe; a *utility-based* agent
chooses actions that maximise expected utility (Russell & Norvig, ch. 2).

**Search theory.** Koopman (1946) introduced the detection function and sweep width; Stone (1975) formalised optimal
search for a stationary target. Three quantities are central: the probability that the person is in an area (POA),
the probability of detecting them if they are there (POD), and their product, the probability of success (POS).

**Lost-person behaviour.** Koester's *Lost Person Behavior* (ISRID database) shows that distance travelled from the
last known point depends on the subject category and that people favour trails and drainages. LostTrail uses
illustrative values inspired by this work.

**Pathfinding.** A\* (Hart, Nilsson & Raphael, 1968) finds least-cost paths and is optimal with an admissible
heuristic; Tobler's hiking function (1993) estimates walking speed from slope.

## 3. Agent Design

### 3.1 PEAS description

| | |
|---|---|
| **Performance measure** | probability of finding the person within the time budget; time to find; distance walked |
| **Environment** | 50 × 50 grid of 100 m cells (5 km × 5 km) with elevation, slope, vegetation, rivers, trails and cliffs; one hidden, stationary missing person |
| **Actuators** | move each team to one of the 8 neighbouring cells; every cell entered is searched |
| **Sensors** | team positions (GPS), outcome of each search (found / not found), the terrain map |

### 3.2 Environment properties

| Property | Value | Reason |
|---|---|---|
| Observability | Partially observable | the person's location is hidden |
| Determinism | Stochastic | searching the right cell can still miss (pd < 1) |
| Episodic / sequential | Sequential | every search changes later decisions |
| Static / dynamic | Static | the person is assumed stationary |
| Discrete / continuous | Discrete | grid cells and moves |
| Number of agents | Single agent controlling 3 teams | the teams share one belief map |

### 3.3 Agent type

LostTrail is a **model-based, utility-based agent**. It is model-based because it keeps an internal state — the
belief map — over the hidden location of the person. It is utility-based because it ranks actions by expected
detection per minute instead of simply moving towards a goal. It is not a learning agent: its parameters are set,
not trained.

### 3.4 Architecture

```
app.py + ui/ (Streamlit app)              experiments/ (parallel batch runs, statistics, figures)
          │                                          │
          └───────────────► simulation.py ◄──────────┘
                     Environment (hidden truth)  ⇄  Agent (receives percepts only)
                          │                              │
                     terrain.py               belief.py · pathfinding.py · agents.py
```

| Module | Responsibility |
|---|---|
| `config.py` | simulation constants, agent design options, lost-person profiles |
| `terrain.py` | seeded terrain generation; travel-time and detection-probability grids |
| `pathfinding.py` | A\* search and the Dijkstra travel-time field |
| `belief.py` | prior, Bayesian belief map, hidden-person generator |
| `agents.py` | Bayesian agent and the two baseline strategies (common interface) |
| `simulation.py` | environment, scenarios, asynchronous multi-team episode loop, metrics |

**Information hiding.** Only the `Environment` stores the person's location. Agents receive `Percept` objects
(time, position, found) and nothing else; an automated test fails if the agent code references the hidden state.

**Interface.** `app.py` holds all application state and calls the simulation. In 3D mode the Search screen is a
single custom Streamlit component (`ui/terrain3d/`) that draws the terrain and the briefing panel. It sends user
actions (start/pause, +30 min, restart, mission edits, selecting a square, moving or resetting the last-seen point)
to Python as small messages carrying a one-time nonce, so each action is handled exactly once, and it receives back
the terrain data and a panel state computed from the model (`ui/terrain_view.py`). The component performs no
probability calculations of its own; the 2D map and the other pages are ordinary Streamlit.

### 3.5 Agent cycle

1. **Perceive** — a team enters a cell and reports *found* or *not found*.
2. **Update** — the belief map is updated with Bayes' rule (§4.3).
3. **Coordinate** — cells other teams are about to search are discounted to their expected posterior (§4.6).
4. **Generate candidates** — from probability and from a travel-time field (§4.5).
5. **Decide** — score each candidate's A\* path by utility and choose the best (§4.4).
6. **Act** — the team walks the A\* path, searching every cell it enters.

Teams act asynchronously: the team with the earliest clock acts next, so evidence reaches the shared belief in true
time order. The agent re-decides for a team only when it reaches its target, which prevents oscillation.

## 4. Methodology: the AI Components

### 4.1 Prior probability map

P₀(c) = (1/Z) · D(r_c) · A(c) · R(c)

* **Distance term.** Distance from the last known point (LKP) follows a lognormal density f(r). Converting a
  density over distance into a density per unit area requires dividing by the circumference of the ring at radius
  r: **D(r) = f(r) / (2πr)**, with r floored at half a cell.
* **Terrain affinity A(c)** multiplies trails, riverbanks, steep slopes (> 25°) and dense vegetation (× 0.8).
* **Reachability R(c)** is 0 for cells cut off by cliffs. **Z** normalises the map to sum to 1.

| Profile | Median distance | σ | Trail | Riverbank | Steep slope |
|---|---|---|---|---|---|
| Child | 0.8 km | 0.6 | × 1.3 | × 1.2 | × 0.4 |
| Hiker | 1.5 km | 0.6 | × 2.0 | × 1.5 | × 0.3 |
| Elderly | 0.6 km | 0.5 | × 1.0 | × 1.3 | × 0.2 |

These values are illustrative, inspired by lost-person behaviour research (Koester, ISRID); they are not exact
database figures.

### 4.2 Detection probability

Koopman's random-search formula gives the probability that one pass through a cell of area A, with track length L
and sweep width W, detects a person who is there:

**pd(c) = 1 − exp(−W(c)·L / A)**

With L = 100 m and A = 10,000 m²: open ground (W = 160 m) → 0.80; forest (W = 70 m) → 0.50; dense vegetation
(W = 35 m) → 0.30. pd is capped at 0.95 so no cell is ever ruled out completely. n passes detect with probability
1 − (1 − pd)ⁿ.

### 4.3 Bayesian belief update

After an unsuccessful search of cell s:

P(not found | person in s) = 1 − pd; P(not found | person elsewhere) = 1; P(not found) = 1 − P(s)·pd

**P′(s) = P(s)(1 − pd) / (1 − P(s)·pd)**  and  **P′(c) = P(c) / (1 − P(s)·pd)** for every c ≠ s.

*Worked example.* P(s) = 0.20, pd = 0.5: the denominator is 0.90, so P′(s) = 0.10 / 0.90 = 0.111, and a cell that
had 0.05 rises to 0.0556. Probability flows out of searched cells into the rest of the map.

The agent also tracks:

* **cumulative probability of success** POS = 1 − ∏ₖ (1 − Pₖ(sₖ)·pdₖ);
* **entropy** H = −Σ P log₂ P (maximum log₂ 2500 ≈ 11.3 bits);
* **probability-containment areas**: the smallest set of cells holding 50 % / 90 % of the belief, a standard SAR
  planning measure shown as contours on the dashboard.

### 4.4 Utility-based decision

Searching the single most probable cell ignores travel time. The agent maximises the expected probability of
detection per minute along the whole path, because every cell on the path is searched:

**U(path to c) = Σ_{x ∈ path} P̃(x)·pd(x) / T(path)**

where T is the A\* travel time and P̃ is the coordinated belief (§4.6).

*Worked example.* Cell A: P = 0.08, pd = 0.5, T = 10 min → 0.0040 / min. Cell B: P = 0.12, pd = 0.3,
T = 30 min → 0.0012 / min. The agent chooses A although B is more probable.

**Why a greedy rule?** Without travel costs, searching the cell with the highest P·pd / cost is provably optimal
(Blackwell's result for discrete search). With travel costs the problem becomes NP-hard (related to orienteering and
the travelling salesman problem), and the exact POMDP over 2,500 cells is intractable, so a myopic utility rule with
path lookahead is the practical choice.

### 4.5 Travel-aware candidate generation

Evaluating the exact path utility for all 2,500 cells at every decision would be wasteful, so the agent shortlists
candidates. A shortlist ranked only by P·pd is biased towards distant high-probability cells and misses nearby
good ones. LostTrail therefore runs **one single-source Dijkstra search** from the team's position (over the same
graph and costs as A\*) to obtain the travel time T(c) to every cell, and shortlists

**top-K by P̃·pd ∪ top-K by P̃·pd / T**  (K = 12),

then computes the exact A\* path and utility for each shortlisted cell. This design was chosen on separate tuning
seeds before the final evaluation (§6.3), and the ablation (§7.3) confirms its benefit.

### 4.6 Multi-team coordination

When choosing a target for one team, cells on other teams' planned paths are discounted to the probability
expected **after** those teams search them:

**P̃(x) = P(x)·(1 − pd(x))**

This expected-posterior rule is a principled alternative to simply excluding those cells: it still allows two teams
to work the same high-probability area when detection there is poor.

### 4.7 A\* pathfinding

Teams move on an 8-connected grid. The cost of entering cell n is

cost = step_length × t_cell(n) + river_penalty(n), step_length ∈ {1, √2},

where t_cell is the minutes needed to cross 100 m, from **Tobler's hiking function**
v = 6·exp(−3.5·(tan θ + 0.05)) km/h, multiplied by 1.4 in forest, 2.0 in dense vegetation and 0.7 on trails.
Crossing a river away from a trail costs 10 minutes extra; the steepest 5 % of cells are impassable cliffs and
diagonal moves may not cut past them.

The heuristic **h(n) = t_min · (max(dx, dy) + (√2 − 1)·min(dx, dy))** (octile distance × the cheapest per-cell
cost) never overestimates, because no step can cost less than step_length × t_min. It is therefore **admissible**
and A\* returns optimal routes; a test confirms that A\* and Dijkstra return identical costs.

### 4.8 Termination

The episode stops when (1) the person is found; (2) every team has used the time budget (8 h); (3) the cumulative
POS reaches 0.95 (area considered cleared — expand the search); or (4) no action has meaningful utility.

### 4.9 Algorithm

```
Algorithm 1  LostTrail decision for team i
Input: belief P, terrain, positions, planned paths of other teams
 1: P̃ ← P;  for x in cells planned by other teams: P̃(x) ← P̃(x)·(1 − pd(x))
 2: S ← P̃ ⊙ pd;  S(unreachable) ← 0;  S(position_i) ← 0
 3: T ← Dijkstra(position_i)                          ▷ travel minutes to every cell
 4: C ← topK(S) ∪ topK(S / T)
 5: for c in C:
 6:     path, t ← A*(position_i, c)
 7:     U(c) ← Σ_{x ∈ path} P̃(x)·pd(x) / t
 8: target_i ← argmax_c U(c);  plan_i ← path to target_i

On each percept (cell s, found?):
 9: if found: stop (FOUND)
10: else: P(s) ← P(s)(1 − pd(s));  P ← P / ΣP;  POS ← 1 − (1 − POS)(1 − P_old(s)·pd(s))
```

### 4.10 Computational complexity

With V = 2,500 cells and E ≈ 18,000 directed edges: a belief update is O(V); one decision costs one Dijkstra,
O(E log V), plus at most 2K = 24 A\* searches, each O(E log V) in the worst case and much less in practice. A full
8-hour, three-team episode runs in about one second; the full evaluation (6,600 episodes) took 9 minutes on
24 processes.

### 4.11 Presenting the belief: map squares and priority classes

The 2,500-cell belief is summarised for people as 100 map squares of 500 m × 500 m with grid references A–J × 1–10.
A square's probability is the **exact sum** of the belief over its 25 cells, so the squares always add up to 100 %
and no value is smoothed or re-weighted. Priority classes are containment-based: **high** = the fewest squares
that together hold at least 50 % of the probability, **medium** = the next squares up to 80 %, **low** = the rest.
A well-calibrated map should therefore contain the person inside its high-priority squares about half the time;
this property is measured in §7.4.

### 4.12 Optional historical incident records

Past incidents can shape the starting map. Only the distance travelled from the last known point is used (it
transfers between places; direction does not). A Gaussian kernel density on ln(distance) gives f_hist(r), turned
into a grid prior with the same area correction as §4.1, and combined with the model by a linear opinion pool with
shrinkage:

**P₀ = (1 − w)·P_model + w·P_hist,  w = w_max · n / (n + 20)**

so a few records receive little weight and history can never exceed w_max (≤ 0.5). A mixture never removes
probability from an area the model considers possible, whereas multiplying the two densities would double-count
the distance information. Records of the same profile are used when at least 8 exist; otherwise all profiles are
pooled and this is reported. Every record keeps its source, date and a verified flag.

## 5. Simulation Environment

**Terrain** is generated from a seed. Elevation is the sum of three octaves of Gaussian-smoothed noise (0–600 m);
slope comes from the elevation gradient; vegetation (open / forest / dense) from a second noise field; two rivers
follow steepest descent from high points; trails are planned with A\* over gentle ground from a road-head base camp
through the LKP to a second trailhead. A flood fill marks the cells reachable from base camp; if base camp falls in
an isolated pocket it is moved to the largest connected region.

**Missing person.** The hidden location is drawn from the *true* behaviour profile. In Experiment A this equals the
agent's model. In Experiment B the person wanders 30 % further, with a wider distance spread and weaker terrain
preferences than the agent assumes, to test robustness to a wrong model.

**Search teams** start at base camp, move one cell at a time paying the A\* time cost, and search each cell they
enter. Detection uses *common random numbers*: the k-th search of the true cell uses the same random draw for every
strategy, so luck is identical across strategies.

## 6. Experimental Methodology

### 6.1 Strategies compared

* **Bayesian agent** — this project.
* **Expanding square** — the standard SAR pattern: teams search rings of increasing distance around the LKP.
* **Lawnmower sweep** — the area is divided into one strip per team, each swept row by row (boustrophedon) from
  the corner nearest base camp.

All strategies use the same terrain, person, start point, movement model, detection model, time budget and random
numbers, and all skip cells already searched; only the decision policy differs.

### 6.2 Metrics

* **Success rate** — fraction of scenarios in which the person is found within the budget (primary).
* **Detection AUC** — area under the "fraction found vs time" curve, normalised to [0, 1]; equivalently the mean of
  (1 − t_found / T_max) with not-found scored 0. It rewards finding people sooner.
* Mean time to find (found cases), distance walked, cells revisited.

### 6.3 Protocol

* **Tuning and evaluation are separated.** Design choices (§4.5, §4.6) were made on 60 tuning scenarios from master
  seed 7. All reported results use 300 different scenarios from master seed 2026, fixed before the final run.
* **Paired design.** Each scenario is run with every strategy; profiles cycle child → hiker → elderly.
* **Experiments.** A: model correct. B: model mismatch (+30 %). Ablation: the agent with one component removed at a
  time (300 scenarios). Sensitivity: number of teams (1–4), time budget (4, 8, 12 h) and mismatch level (0, 0.3,
  0.6), 100 scenarios per point.
* **Statistics.** McNemar's exact test on paired success; Wilcoxon signed-rank test on paired time to find; paired
  bootstrap (5,000 resamples) 95 % confidence intervals for differences in success rate and AUC.
* **Reproducibility.** Raw per-episode results are saved as CSV files with the configuration and code version
  (`results/run_meta.json`); re-running reproduces them exactly.

## 7. Results

### 7.1 Main comparison (300 paired scenarios, 3 teams, 8 h)

| Experiment | Strategy | Found | Detection AUC | Mean time if found | Distance walked |
|---|---|---|---|---|---|
| A: model correct | **Bayesian agent** | **39.7 %** | **0.249** | 179 min | 41.0 km |
| | Expanding square | 28.3 % | 0.157 | 213 min | 37.4 km |
| | Lawnmower sweep | 11.7 % | 0.074 | 175 min | 34.0 km |
| B: model mismatch | **Bayesian agent** | **34.0 %** | **0.192** | 209 min | 43.6 km |
| | Expanding square | 19.7 % | 0.110 | 212 min | 39.2 km |
| | Lawnmower sweep | 9.3 % | 0.066 | 138 min | 34.2 km |

| Experiment | Bayesian vs | Success diff (95 % CI) | AUC diff (95 % CI) | McNemar p | Wilcoxon p |
|---|---|---|---|---|---|
| A | Expanding square | +11.3 pp (+6.7, +16.0) | +0.091 (+0.059, +0.124) | 8.2 × 10⁻⁶ | 5.4 × 10⁻⁸ |
| A | Lawnmower sweep | +28.0 pp (+22.0, +34.0) | +0.175 (+0.137, +0.214) | 2 × 10⁻¹⁷ | 4.8 × 10⁻¹⁵ |
| B | Expanding square | +14.3 pp (+9.3, +19.0) | +0.082 (+0.053, +0.112) | 1.8 × 10⁻⁸ | 1.1 × 10⁻⁷ |
| B | Lawnmower sweep | +24.7 pp (+19.0, +30.7) | +0.126 (+0.088, +0.164) | 1.3 × 10⁻¹⁴ | 3.7 × 10⁻⁹ |

![Detection curves](../results/figures/detection_curves.png)

<p class="caption">Figure 1. Fraction of scenarios in which the person has been found, against mission time.</p>

![Success by profile](../results/figures/success_by_profile.png)

<p class="caption">Figure 2. Experiment A success rate by lost-person profile (≈100 scenarios each).</p>

By profile (Experiment A), the Bayesian agent found 35 % of children, 22 % of hikers and 62 % of elderly
subjects, against 31 %, 6 % and 48 % for the expanding square and 10 %, 13 % and 12 % for the lawnmower sweep.

### 7.2 Sensitivity analysis (100 scenarios per point)

| Factor | Level | Bayesian | Expanding square | Lawnmower |
|---|---|---|---|---|
| Search teams | 1 | 20 % | 17 % | 0 % |
| | 2 | 29 % | 21 % | 6 % |
| | 3 | 36 % | 23 % | 10 % |
| | 4 | 48 % | 26 % | 11 % |
| Time budget | 4 h | 23 % | 18 % | 7 % |
| | 8 h | 36 % | 23 % | 10 % |
| | 12 h | 47 % | 34 % | 11 % |
| Model mismatch | 0 | 36 % | 23 % | 10 % |
| | 0.3 | 33 % | 22 % | 10 % |
| | 0.6 | 27 % | 17 % | 9 % |

![Sensitivity](../results/figures/sensitivity.png)

<p class="caption">Figure 3. Success rate as one factor varies (others at 3 teams, 8 h, no mismatch).</p>

### 7.3 Ablation study (300 paired scenarios, Experiment A conditions)

| Variant (one component removed) | Found | AUC | Drop vs full agent (95 % CI) | McNemar p |
|---|---|---|---|---|
| **Full agent** | **39.7 %** | **0.249** | — | — |
| No travel cost (target = most probable cell) | 28.7 % | 0.174 | +11.0 pp (+7.0, +15.3) | 1.1 × 10⁻⁶ |
| Shortlist by P·pd only (no Dijkstra candidates) | 35.3 % | 0.214 | +4.3 pp (+0.7, +8.0) | 0.029 |
| Exclusive coordination (zero instead of discount) | 39.0 % | 0.251 | +0.7 pp (−1.7, +3.0) | 0.77 |
| Distance-only prior (no terrain affinity) | 39.3 % | 0.256 | +0.3 pp (−2.7, +3.3) | 1.0 |
| Naive detection (assume pd = 1) | 39.3 % | 0.231 | +0.3 pp (−4.3, +5.0) | 1.0 |

![Ablation](../results/figures/ablation.png)

<p class="caption">Figure 4. Success-rate drop when each component is removed (paired bootstrap 95 % CIs).</p>

### 7.4 Historical incident records

**Data availability (checked 6 December 2026).** The International Search & Rescue Incident Database (ISRID) is not
publicly downloadable. New York State publishes *Wildland Search and Rescue Missions by NYS Forest Rangers*
(data.ny.gov, dataset u6hu-h7p5): 6,779 incidents from 2 January 2012 to 28 December 2025, 6,773 with found
coordinates and 4,415 involving hiking; 1,926 (28 %) of subjects were found outside the planned search area.
The last known point is recorded only as a place name, so distance travelled cannot be computed, and LostTrail's
terrain is synthetic — **no real records were applied to the model.** The application ships with a clearly
labelled synthetic demonstration set, accepts a team's own records, and keeps the layer off by default.

**Simulation study.** On the 300 held-out scenarios with the person behaving differently from the model (+30 %),
records were simulated from the person's true behaviour or from the wrong population and blended with w_max = 0.5.

| Starting map | Found | Change vs model only (95 % CI) | Person inside high-priority squares |
|---|---|---|---|
| Model only | 34.0 % | — | 40.0 % |
| + 10 relevant records (w = 0.17) | 32.3 % | −1.7 pp (−4.3, +1.0) | — |
| + 50 relevant records (w = 0.36) | 33.0 % | −1.0 pp (−4.0, +2.0) | 46.3 % |
| + 200 relevant records (w = 0.45) | 30.3 % | −3.7 pp (−6.7, −1.0) | 47.0 % |
| + 50 wrong-population records (w = 0.36) | 31.7 % | −2.3 pp (−6.0, +1.3) | — |

![Historical records](../results/figures/history.png)

<p class="caption">Figure 5. Effect of historical records on success rate (simulation study, paired 95 % CIs).</p>

## 8. Discussion

**The agent clearly outperforms both baselines.** Against the expanding square — a strong pattern that already
starts at the LKP — it finds the person 11.3 percentage points more often (a 40 % relative improvement) and sooner
(AUC +0.091); against the lawnmower sweep it finds the person 3.4 times as often. All confidence intervals exclude
zero.

**It is robust to a wrong model.** When the person behaves differently from the agent's assumptions (Experiment B
and the mismatch sensitivity), every strategy does worse, but the agent's lead persists (+14.3 pp over the
expanding square at mismatch 0.3). Bayesian updating corrects a wrong prior with evidence.

**It uses extra resources better.** Adding teams or time helps the agent more than the baselines: from one to four
teams its success rate rises from 20 % to 48 %, while the expanding square rises only from 17 % to 26 %. Utility-based
coordination turns additional teams into additional probability covered, whereas fixed patterns make teams overlap.

**Where the gain comes from (ablation).** Reasoning about travel time is the dominant component: replacing the
utility rule by "go to the most probable cell" costs 11 percentage points. Travel-aware candidate generation adds a
further, smaller benefit: 4.3 pp in success rate and +0.034 in AUC (95 % CI +0.016 to +0.055). Its effect on time
to find is significant (Wilcoxon p = 0.005) even after a Bonferroni correction for the five ablation comparisons
(α = 0.01), while the McNemar p = 0.029 for success rate alone does not survive that correction.

**What did not make a measurable difference.** Three components produced no significant change in this setting, and
we report this rather than claim otherwise:

* *Terrain-aware prior vs distance-only prior.* The distance term dominates the prior, and the Bayesian updates
  quickly reshape the belief, so the terrain multipliers add little here.
* *Imperfect-detection model vs naive elimination.* With detection probabilities of 0.3–0.8 and a large area
  relative to the effort available, re-searching a cell rarely beats searching a fresh one within 8 hours. Modelling
  pd < 1 should matter more when the search area is small relative to effort; the naive agent also reports
  over-confident POS values, which is dangerous for the decision to suspend a search.
* *Discount vs exclusive coordination.* Both prevent duplicated effort; the difference between them is small.

**Historical records: a better map is not always a better plan.** Relevant records moved the starting map closer
to calibration (the person fell inside the 50 % high-priority squares 47 % of the time instead of 40 %), yet they
never increased the number of people found, and with 200 records success fell significantly. Spreading probability
outwards to match where people really go also spreads the plan over ground that three teams cannot reach in eight
hours. Historical information is therefore offered as an optional, capped layer whose influence is always stated.

**Revisits.** The agent revisits fewer cells than the expanding square (160 vs 208 per episode) but more than the
lawnmower (41), because it deliberately crosses searched ground to reach high-utility areas.

**Threats to validity.** The terrain and lost-person parameters are synthetic and illustrative; in Experiment A the
truth follows the agent's own model (Experiment B and the mismatch sensitivity address this); the person is
stationary; detection is independent between passes; there are no false positives; and the person is always inside
the 5 km area (in the NYS data, 28 % of subjects were found outside the planned search area). Absolute success rates are realistic for the workload (three teams can search roughly 15 % of 25 km²
in 8 hours); the relative comparison is the meaningful result.

## 9. Implementation and Testing

**Technology.** Python 3.11; NumPy and SciPy (noise generation, sparse-graph Dijkstra, statistics); pandas and
Matplotlib (experiments and figures); Streamlit and Plotly (dashboard); pytest (tests); Playwright (screenshots and
PDF generation). No paid APIs or services are used, and no language model is involved in any decision.

**Application.** The Streamlit interface was designed for a search coordinator rather than an AI specialist.
The *Search* screen (the *Benchmark* page in version 3) centres on a **3D terrain view** (a small Three.js component written without a build step):
LostTrail's own 50 × 50 elevation grid is upsampled to a smooth 151 × 151 mesh and drawn with a visual-only vertical
exaggeration, an elevation-and-slope colour palette, contour lines every 50 m from the real elevation, ambient
occlusion, a low raking sun with shadows, light fog, a diorama base, instanced low-poly trees on forest cells, rock
outcrops on cliffs, and streams and trails as smoothed lines along their real cell chains — rendering techniques adapted from the author's earlier DisasterReady project, while
the geometry remains exactly the terrain the agent searches. The probability layer is computed in the fragment
shader from the containment field of the current belief at 100 m cell resolution (red: smallest area holding 50 %
of the probability; amber: the next 30 %; boundary lines on the 50 % and 80 % levels) and mixed in before lighting so
the relief stays readable. Searched cells are hatched; team positions, their routes and the last-seen point are drawn from
the simulation, and each update animates the belief from its previous to its new state so the effect of new
evidence is visible. Hovering shows a 500 m square's exact probability; clicking sends the cell to Python, and the
panel shows the square's probability, priority, distance and bearing from the last-seen point, search coverage and
change since the start. The view renders on demand and computes shadows once per scenario, and the application falls back
automatically to a 2D map of the same belief (500 m squares, §4.11) when WebGL or the 3D library is unavailable.
Beside the map, a briefing panel drawn by the same component shows, in order: the mission status, the search clock
and a one-line mission summary; where the probability is (the area holding 50 %, the next 30 % and the remaining
20 %), the ground searched and the cumulative chance of having found the person; the agent's next recommended
action; each team's assignment; the selected square; and, collapsed, what changed in the last update and the
technical details of the current state. The mission controls stay fixed at the bottom of the panel. Users set three
things (who is missing, how many teams, the last-seen square) and have three actions (start/pause, +30 minutes,
restart). A slim top bar holds the four pages (Search, Evidence, Past incidents, Method) and a Settings panel with
the advanced options. The *Evidence* and *Method* pages open with a short plain-language summary; the complete
technical material (confidence intervals, ablation, sensitivity, the historical-records study, equations,
interactive examples and assumptions) is kept in a collapsed *Technical reference* on each page. *Evidence* presents the experiments in plain language with confidence intervals; *Past incidents* summarises
6,779 real New York State Forest Ranger missions (2012–2025, open data) as context for planners — not used by the
agent; 28 % of subjects were found outside the planned search area and 75 % of missions closed the same day; *Method* explains the
reasoning with interactive examples.

**Testing.** 74 automated tests cover: the Bayes update against hand-computed values, the two-pass closed form and
zero-detection invariance; validity of the priors; A\* optimality against Dijkstra on random grids; agreement of the
Dijkstra travel-time field with A\*; terrain reproducibility and robustness across 120 seeds; reachability of the
person and LKP; detection bounds; strict information hiding; deterministic simulations for every strategy and every
ablation variant; valid moves and time budget; correct utility ranking; map squares (exact sums, containment classes, grid references); the historical prior (density normalisation, shrinkage weight, pooling and skipping of bad records, haversine distances, labelling of the synthetic demo set); and the interface helpers (formatting, map labels matching the belief, "what changed" summaries, and figures built from the saved results); the data sent to the 3D view (that it carries the model's real elevation, containment field, searched cells and markers); the briefing panel's state (that its probability areas, search coverage, next action and selected square are taken from the model) and the presence of every Search action in the component; and, for version 3, the real-terrain data (metadata, no voids, streams below their surroundings, passable trails, cliff rule), the opt-in mission model (a normalised distribution, the walking-time limit, every documented input effect, Bayes' rule with an outside share), the explanations (assignment explanations match the agent's decision and its utility), and a regression test that re-runs saved Experiment A scenarios and reproduces their metrics exactly.

The interface was also checked with scripted browser tests (`scripts/check_ui.py`, Playwright with Microsoft Edge,
58 checks): on the version 3 Mission page, the landing, place search, demonstration mission, cell explanations,
entered evidence, time controls, every rail tab, the current-conditions button, 3D, editing and recomputing, choosing
a last-seen point, navigation, three window sizes, and a run with every browser request to the internet blocked (the
mission map works offline); on the Benchmark page, every Search action,
navigation between pages, the manual 2D views, settings keeping their values across page changes, the automatic 2D
fallback with the 3D library blocked, window sizes from 1280 × 720 to 1920 × 1080 and the absence of browser console
errors.

## 10. Version 3: Real Terrain and the Mission Model

**Goal and constraint.** Version 3 moves the agent onto a real Indian mountain area while keeping the evaluated agent
intact: the belief update, utility, candidate generation, A\*, coordination and simulation are unchanged, every new
behaviour is opt-in, and a regression test re-runs saved Experiment A scenarios and reproduces their metrics exactly.

**Data.** The demonstration area is a 7.5 km × 7.5 km square around Triund in the Dhauladhar range (Kangra district,
Himachal Pradesh), from McLeod Ganj and Dharamkot to Indrahar Pass. A reproducible pipeline (`scripts/build_region.py`)
reads Copernicus DEM GLO-30 (30 m, a surface model that includes canopy), ESA WorldCover 10 m 2021 land cover and
OpenStreetMap trails, roads, streams, glaciers and place names (retrieved 6 December 2026), and builds a 75 × 75 grid
of 100 m cells in UTM zone 43N, the same representation the agent already uses. Elevations range from 1,456 m to
4,559 m; 67 % of cells are forest; 11 % are impassable cliffs (median 25 m slope above 45°) unless a mapped trail or
road crosses them. Checks confirm the layers are coherent: stream cells lie on average 35 m below their surroundings
and 90 % of them in the lower half of local relief, against 50 % for a random cell. Two assumptions adapt the terrain
model to real data: mapped trails and roads use a walking gradient capped at 20° (they switchback; without the cap the
hillside slope made trail walking far too slow — with it the model walks from the Galu Devi trailhead to Triund in
2.4 h), and crossing a mapped stream costs 3 minutes.

**Mission model (opt-in).** The starting map becomes P(c) ∝ (1 − s)·D(r)·A(c)·g(τ) + s·S(c). D and A are the v2
distance and terrain-preference terms (roads and villages × 0.2, since someone who reaches one is usually no longer
missing); g is a **walking-time limit** — τ is the least walking time from the last-seen point over the real terrain
at the person's speed (Dijkstra), compared with the time the person could have walked: daylight hours × 0.5 plus dark
hours × 0.15 with a torch or × 0.05 without, darkness being computed from the astronomical sunset at Triund; S is a
**stayed-put** kernel around the last-seen point with share s. The **probability that the person is outside the
mapped area** is estimated from the distance distribution beyond the edge in 36 directions, limited by walking time;
the cells then hold the rest, and Bayes' rule makes the outside share grow after every empty search. Every mission
input has one documented effect: age group selects the behaviour profile; fitness multiplies walking speed
(0.7/1.0/1.2); experience multiplies trail preference (0.8/1.0/1.3); an injury slows walking (× 0.4) and raises the
stayed-put share (+0.35); warm layers raise it in bad weather; bright clothing widens searchers' sweep width (× 1.25);
rain, fog and snow slow walking, reduce sweep width and raise the stayed-put share. The weather can be chosen or
taken from Open-Meteo's current observation for the last-seen point (WMO weather code and visibility mapped to the
four conditions). These values are illustrative
assumptions (we did not find a public dataset of Indian lost-person incidents); `docs/model_v3.md` lists them all.

**Explanations.** Python computes every explanation from the model: for a selected cell, its probability, rank,
comparison with its neighbours and the factors (distance, terrain preference, walking-time limit, stayed-put share,
searches so far) behind it; for each team, the agent's own ranked candidates — chance in the target cell, spotting
chance, walking time, chance of a find along the A\* route, utility, and the runner-up and most probable alternatives
with their rates relative to the chosen option; and the share of the current probability near each named OSM route.
A log lists every search by mission time, team, square and outcome, and the coordinator can enter evidence from
outside the simulation — another party searched a cell and found nothing — which is applied with the same Bayes
update. The browser only draws these values.

**Interface.** The Mission page is map-first: a full-screen topographic map built from the region files (land
cover, hillshade, contours, OSM layers, a 500 m search grid and the probability layer, optional 3D relief) asks where
the person was last seen; a short setup form collects the inputs above; a contextual panel shows the briefing and
explanations. The map uses MapLibre GL JS bundled locally, so the demonstration works without internet. The v2 screen
remains available as the Benchmark page.

**Evaluation on real terrain.** 300 paired scenarios per experiment (master seed 2026), three teams starting at the
Galu Devi trailhead, an 8-hour period, simulated missing people with last-seen points on mapped trails above
2,100 m.

| Experiment | Found | Paired difference (95 % CI) | McNemar p |
|---|---|---|---|
| R1 original agent: Bayesian / expanding square / lawnmower | 34.7 % / 12.7 % / 3.7 % | +22.0 pp (+17.0, +27.3) vs expanding square | 1.3 × 10⁻¹⁶ |
| R2a mission model vs original starting map (model correct) | 47.0 % vs 38.0 % | +9.0 pp (+4.7, +13.3) | 0.00014 |
| R2b same, person wanders 30 % further than assumed | 39.7 % vs 33.0 % | +6.7 pp (+2.3, +11.0) | 0.0045 |

The original agent's advantage over fixed patterns holds on real terrain. In R2 the simulated person follows the
mission model, so R2a measures the value of the new inputs when their assumptions hold; under mismatch (R2b) the gain
shrinks to +6.7 points but remains significant. Limitations: one region; a surface rather than bare-earth DEM; assumed
behaviour and weather effects; weather from a single current observation or the user (no forecast); unverified OSM
completeness; simulated people.

## 11. Conclusion and Future Work

LostTrail is a complete model-based, utility-based intelligent agent. It perceives search outcomes, maintains a
Bayesian belief over a hidden state, reasons about utility and travel time, plans routes with A\*, and coordinates
several teams through a shared belief. In a pre-specified, held-out evaluation of 300 paired scenarios it found the
missing person significantly more often and sooner than both a systematic sweep and the standard expanding-square
pattern, it stayed ahead under model mismatch, and the ablation study identifies travel-time reasoning as the main
source of its advantage.

Version 3 shows that the agent runs unchanged on real Himalayan terrain, keeps its advantage over fixed patterns
there, and gains further when the time since the person was last seen, the chance they stayed put and the chance they
left the area are modelled explicitly.

Future work: a motion model for a moving person (a prediction step P ← P·M before each update, i.e. a Bayes filter);
behaviour parameters and sweep widths measured for Indian terrain instead of assumed; a bare-earth elevation model and
more regions; weather forecasts; drones and thermal cameras as additional sensors with their own detection functions; and
non-myopic planning, for example Monte Carlo tree search over multi-step routes.

## 12. References

1. Koopman, B. O. *Search and Screening: General Principles with Historical Applications.* Pergamon, 1980.
2. Stone, L. D. *Theory of Optimal Search.* Academic Press, 1975.
3. Koester, R. J. *Lost Person Behavior: A Search and Rescue Guide on Where to Look — for Land, Air and Water.*
   dbS Productions, 2008.
4. Tobler, W. *Three Presentations on Geographical Analysis and Modeling.* NCGIA Technical Report 93-1, 1993.
5. Hart, P. E., Nilsson, N. J., Raphael, B. "A Formal Basis for the Heuristic Determination of Minimum Cost
   Paths." *IEEE Transactions on Systems Science and Cybernetics* 4(2), 1968.
6. Dijkstra, E. W. "A Note on Two Problems in Connexion with Graphs." *Numerische Mathematik* 1, 1959.
7. Russell, S., Norvig, P. *Artificial Intelligence: A Modern Approach*, 4th ed. Pearson, 2021.
8. McNemar, Q. "Note on the sampling error of the difference between correlated proportions or percentages."
   *Psychometrika* 12, 1947.
9. New York State Department of Environmental Conservation. *Wildland Search and Rescue Missions by NYS Forest
   Rangers: Beginning 2012.* data.ny.gov, dataset u6hu-h7p5 (data updated 16 Oct 2026; accessed 6 Dec 2026).
10. dbS Productions. *International Search & Rescue Incident Database (ISRID).*
    https://dbs-sar.com/SAR_Research/ISRID.htm (accessed 6 Dec 2026).
11. European Union and ESA (Copernicus). *Copernicus DEM GLO-30* (produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and
    © Airbus Defence and Space GmbH 2014-2018). AWS Open Data, https://registry.opendata.aws/copernicus-dem/
    (accessed 6 Dec 2026).
12. Zanaga, D. et al. *ESA WorldCover 10 m 2021 v200.* Zenodo, 2022. CC BY 4.0. https://esa-worldcover.org/
    (accessed 6 Dec 2026).
13. OpenStreetMap contributors. *OpenStreetMap*, data retrieved through the Overpass API on 6 Dec 2026. ODbL 1.0.
    https://www.openstreetmap.org/copyright
14. Open-Meteo. *Weather Forecast API* (current conditions), CC BY 4.0. https://open-meteo.com (optional; queried
    only when the user asks).

<div class="page-break"></div>

## 13. Appendix A — Application Screenshots

![Search start](../screenshots/01_search_start.png)

<p class="caption">A1. Search screen at the start: the 3D terrain with the probability overlay (red: 50 % of the
probability; amber: the next 30 %), the last-seen point, teams with their first routes, and the briefing panel.</p>

![After 30 minutes](../screenshots/02_search_1h.png)

<p class="caption">A2. After one hour: searched ground and the updated overlay; the panel shows the probability
distribution, ground searched, the chance found so far and the next recommended action.</p>

![Selected square](../screenshots/03_square_selected.png)

<p class="caption">A3. A selected square with its probability, location and change since the start.</p>

![Result](../screenshots/04_search_result.png)

<p class="caption">A4. The person found; the map marks the location.</p>

![Settings](../screenshots/05_settings_history.png)

<p class="caption">A5. Settings with the synthetic historical-records demo switched on (labelled as not real).</p>

![Evidence](../screenshots/06_evidence.png)

<p class="caption">A6. Evidence: held-out results, ablation, sensitivity and the historical-records study.</p>

![Method](../screenshots/07_method.png)

<p class="caption">A7. Method: the reasoning steps and interactive examples.</p>

![2D map](../screenshots/08_map_2d.png)

<p class="caption">A8. The 2D map of the same belief (500 m squares with exact percentages), used offline or without WebGL.</p>

![Past incidents](../screenshots/09_past_incidents.png)

<p class="caption">A9. Past incidents: real NYS Forest Ranger missions (open data), shown as context only.</p>

![Technical reference](../screenshots/10_technical_reference.png)

<p class="caption">A10. Method page with the Technical reference opened (equations and interactive examples).</p>

![Mission landing](../screenshots/11_mission_landing.png)

<p class="caption">A11. Version 3 Mission page: the map-first start on real terrain around Triund.</p>

![Mission demo](../screenshots/12_mission_demo.png)

<p class="caption">A12. The demonstration mission (simulated case): probability grid on real terrain, team routes from the Galu Devi trailhead, and the explained next action.</p>

![Selected cell](../screenshots/13_mission_cell.png)

<p class="caption">A13. A selected 100 m cell: its probability, comparison with its neighbours, terrain facts and the factors behind the estimate.</p>

![Mission setup](../screenshots/14_mission_setup.png)

<p class="caption">A14. Mission setup after choosing the last-seen point: timing with darkness from sunset at Triund, person inputs, and conditions (optionally from Open-Meteo's current observation).</p>

![3D terrain](../screenshots/15_mission_3d.png)

<p class="caption">A15. The same mission over the real relief in 3D.</p>

![Team assignments](../screenshots/16_mission_teams.png)

<p class="caption">A16. Team assignments, each explained from the agent's own ranked candidates.</p>

![Search log](../screenshots/17_mission_log.png)

<p class="caption">A17. The search log: every search by mission time, team, square and outcome, and evidence entered by the coordinator.</p>

## 14. Appendix B — How to Run

```
git clone https://github.com/kvritesh/losttrail.git
cd losttrail
python -m venv .venv
.venv\Scripts\activate                     (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

streamlit run app.py                       dashboard at http://localhost:8501
python -m pytest -q                        74 tests
python scripts/build_region.py             rebuild the Triund region (cached inputs; needs rasterio, pyproj, shapely)
python -m experiments.run_region           real-terrain experiments (results/region/)
python scripts/check_ui.py                 browser checks (app running on port 8517)
python -m experiments.run_experiments      all suites (~9 min on a multi-core machine)
python -m experiments.analyse              statistics and figures in results/
```
