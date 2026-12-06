# LostTrail — viva notes

## 30-second pitch
LostTrail is a model-based, utility-based agent that directs three search teams looking for a lost person. It keeps
a probability map over 2,500 terrain cells, updates it with Bayes' rule after every empty search, and sends each team
where the expected detection per minute is highest, using a Dijkstra travel-time field for candidates and A* for
routes. On 300 held-out paired scenarios it found the person 39.7 % of the time, against 28.3 % for the standard
expanding-square search and 11.7 % for a lawnmower sweep; both differences have 95 % confidence intervals above zero.

## Numbers to remember
| | |
|---|---|
| Grid | 50 × 50 cells of 100 m = 25 km²; 3 teams; 8 h budget |
| Main result (A) | Bayesian 39.7 % · expanding square 28.3 % · lawnmower 11.7 % |
| vs expanding square | +11.3 pp (95 % CI +6.7 to +16.0), McNemar p = 8 × 10⁻⁶; AUC 0.249 vs 0.157 |
| Model mismatch (B) | 34.0 % vs 19.7 % vs 9.3 % |
| 1 → 4 teams | Bayesian 20 % → 48 %; expanding square 17 % → 26 % |
| Ablation | no travel cost −11.0 pp (significant); prob-only shortlist −4.3 pp (significant); prior / detection model / coordination variant: no significant change |
| Tests | 74 passing (plus 58 scripted browser checks, incl. an offline-browser run) |
| Real terrain (Triund, v3) | R1: Bayesian 34.7 % vs expanding square 12.7 % (+22.0 pp); R2a: v3 model 47.0 % vs v2 prior 38.0 % (+9.0 pp, CI +4.7 to +13.3); R2b (mismatch): 39.7 % vs 33.0 % (+6.7 pp, p = 0.0045) |

## Equations to write on the board
| | |
|---|---|
| Prior | P₀(c) = D(r)·A(c)·R(c)/Z, D(r) = f_lognormal(r)/(2πr) |
| Detection | pd = 1 − e^(−W·L/A); open 0.80, forest 0.50, dense 0.30; n passes: 1 − (1 − pd)ⁿ |
| Bayes update | P′(s) = P(s)(1 − pd)/(1 − P(s)pd); P′(c) = P(c)/(1 − P(s)pd) |
| Coordination | P̃(x) = P(x)(1 − pd(x)) for cells on other teams' plans |
| Candidates | top-K by P̃·pd ∪ top-K by P̃·pd/T, T from one Dijkstra run (K = 12) |
| Utility | U = Σ_path P̃(x)pd(x) / T_A*(path) |
| A* | f = g + h; h = t_min·(max(dx,dy) + (√2−1)·min(dx,dy)) |
| Tobler | v = 6·e^(−3.5·(tan θ + 0.05)) km/h |
| POS | 1 − ∏(1 − Pₖ(sₖ)pdₖ) |
| Entropy | H = −Σ P log₂ P (max ≈ 11.3 bits) |

Worked examples: **Bayes**: P = 0.20, pd = 0.5 → 0.111, every other cell × 1/0.9. **Utility**: A (P 0.08, pd 0.5,
10 min) = 0.004/min beats B (P 0.12, pd 0.3, 30 min) = 0.0012/min.

## Likely questions

**Why is it an agent, not just an algorithm?** It runs a perceive → update → decide → act loop. Its internal belief
changes with every percept, and its actions depend on that belief.

**Which agent type?** Model-based (belief over hidden state) and utility-based (expected detection per minute). It is
not a learning agent: no parameters are trained.

**Environment properties?** Partially observable, stochastic, sequential, static, discrete, single agent
controlling 3 teams.

**Why do unsearched cells gain probability?** Normalisation. The evidence "not in s" removes mass from s, and the
rest is rescaled so the total stays 1.

**Missed the person in a searched cell?** pd < 1, so the cell keeps (1 − pd) of its weight and may be revisited.
pd is capped at 0.95 so nothing is ruled out for good.

**Why not just search the most probable cell?** Travel time. The ablation measures it: doing exactly that drops
success from 39.7 % to 28.7 %.

**Why Dijkstra and A\*?** One Dijkstra run gives travel times to all 2,500 cells cheaply, so nearby good cells are
never missed when shortlisting. A* then gives the exact path for each shortlisted cell. Removing the Dijkstra
candidates costs 4.3 pp.

**Is greedy optimal?** Without travel costs, yes (Blackwell: search the cell with the highest P·pd/cost). With travel
costs the problem is NP-hard (orienteering / TSP-like) and the exact POMDP is intractable, so a myopic utility rule
with path lookahead is the principled heuristic.

**Is the heuristic admissible?** Yes. t_min is the cheapest per-cell cost anywhere, and octile distance is the
shortest 8-connected distance, so h never exceeds the true cost. The tests confirm that A* cost equals Dijkstra cost.

**How do the teams coordinate?** They share one belief. When planning for one team, cells on other teams' plans are
discounted to the probability expected after those teams search them, P(1 − pd). This is principled, but the
ablation shows it performs about the same as simply excluding those cells.

**How did you make the comparison fair?**
- Paired design: same terrain, person, start, movement model, detection model and budget for every strategy.
- Common random numbers: the k-th search of the true cell uses the same random draw for every strategy.
- Design tuned on separate seeds (7); results reported only on held-out seeds (2026).

**Which statistics, and why?** McNemar's exact test for paired yes/no success; Wilcoxon signed-rank for paired time
to find; paired bootstrap 95 % confidence intervals for effect sizes. P-values alone hide effect size, so the CIs
are reported too.

**Is the effect real or luck?** 300 paired scenarios. The CI for the gain over the expanding square is
+6.7 to +16.0 pp, entirely above zero.

**Why only ~40 % success?** Three teams can search about 15 % of 25 km² in 8 hours, which is realistic. The
relative gain is what matters, and it grows with more teams or more time (48 % with 4 teams).

**Which parts did not help, and why?** These were reported honestly rather than hidden:
- *Terrain-aware prior:* the distance term dominates and the Bayes updates reshape the belief quickly.
- *Imperfect-detection model:* re-searching rarely beats a fresh cell when the area is large relative to effort.
  It matters for small areas, and for honest POS: the naive agent over-estimates POS, which is dangerous when
  deciding whether to suspend a search.
- *Coordination variant:* both versions already prevent duplicated effort.

**What if your prior is wrong?** Experiment B and the mismatch sensitivity test this. The lead persists
(+14.3 pp at mismatch 0.3), because Bayesian updating corrects the prior with evidence.

**Why do teams revisit cells?** They cross searched ground to reach high-utility areas. They still revisit fewer
cells than the expanding square (160 vs 208 per episode).

**How would you handle a moving person?** Add a prediction step before each update, P ← P·M with a transition
model M. That turns it into a Bayes filter (an HMM forward step).

**Where do the numbers come from?** Sweep widths and profiles are illustrative values inspired by search theory
(Koopman) and lost-person research (Koester, ISRID). The terrain is synthetic. Both are stated in the report.

**How does the agent avoid seeing the truth?** Only `Environment` stores the person. Agents receive `Percept`
objects, and a test fails if agent code references the hidden location.

**Complexity?** A belief update is O(V). One decision costs one Dijkstra plus at most 24 A* runs, each
O(E log V) with V = 2,500 and E ≈ 18,000. An episode takes about 1 second.

## Demo script (3 minutes)
1. **Search** page, 3D terrain: "Red is the smallest area holding half the probability; amber holds the next 30 %."
   Rotate once (drag) and zoom (scroll) to show ridges, valleys, forest and the river. On the panel, point at the
   status strip (status, clock, mission) and *Where the probability is* (how much area holds 50 / 30 / 20 %).
2. Read *Next* at the start: "Team 1 → F8, 2.8 %, 57 min" — chance traded against walking time.
3. Hover a red slope: the tooltip gives the square's exact chance. Click it: *Selected square* shows its chance,
   priority, distance and direction from the last-seen point, coverage and change since the start.
4. Press **+30 min** twice. Searched ground is hatched, the overlay retreats from it, *Searched* and *Chance found
   by now* rise. Open *Details* to show *what changed* and why unsearched squares gained.
5. Pencil → change the profile or number of teams (the search restarts); *Mark as the last-seen location* moves the
   starting point, and the pencil offers the way back.
6. **Settings**: switch the map view to 2D to show the exact square percentages. Turn on the synthetic demo records
   and point at the warning that they are not real.
7. **Evidence**: the bars that are all clear of zero, the ablation, and "can past incidents help?".
8. **Method**: move the Bayes slider.

**Where are the equations and the full results in the app?** Evidence and Method each end with a collapsed
*Technical reference*: benchmark with confidence intervals, ablation, sensitivity, the historical-records study,
the Bayes and utility calculators, the model equations and the assumptions.

## Questions on the new features

**Is the 3D terrain the same terrain the agent searches?** Yes. It is LostTrail's own elevation grid. Only the
vertical scale is exaggerated for display, and that never feeds back into slopes, walking speed or the model. The
rendering style is adapted from DisasterReady, but its terrain generator was deliberately not reused, because that
would have changed the terrain and every experimental result.

**How is the overlay on the mountains computed?** From the containment field of the current belief, at 100 m cell
resolution: each cell's value is the total probability of all cells at least as likely. Below 0.5 is red, below 0.8
is amber. It is evaluated per pixel in the shader and mixed in before lighting, so the slopes stay readable.

**Why no weather on the Benchmark?** That map is synthetic: live weather would be attached to a place that does not
exist. On the real-terrain Mission page weather is chosen, or taken from Open-Meteo's current observation for the
last-seen point, and has documented effects (walking speed, sweep width, sheltering).

**What is the Past incidents page?** Real NYS Forest Ranger missions (6,779, 2012–2025, open data), shown as
context: 28 % of people were found outside the planned search area. The agent does not use them.

**Why does it stay fast?** It renders only when the camera moves or the data changes, shadows are computed once per
scenario, and trees are instanced.

## Questions on the final interface

**How does the 3D screen talk to Python?** The Search screen is one custom Streamlit component (HTML, JavaScript and
three.js, no build step). A button press, mission edit or map click sends a small message such as
`{"action": "advance", "nonce": …}`. Python handles each nonce exactly once, updates the simulation and sends back
the terrain data plus a panel state computed from the model (`panel_state()` in `ui/terrain_view.py`).

**Does the JavaScript compute any probabilities?** No. Every number in the panel — the 50/30/20 % areas, ground
searched, chance found, next action, team assignments, the selected square — comes from Python. A unit test checks
that the panel state matches the model's belief, containment areas and team plans.

**Why build a custom component instead of using Streamlit widgets?** Presentation only: the map and the briefing
update together, the map fills the window, and the mission controls stay fixed. The agent, the Bayesian
calculations and the experiments were not changed.

**What if there is no internet or no WebGL?** The component reports the failure and the app switches to the 2D map
with a notice; the 2D view has the same inputs, actions and information. This was tested by blocking the 3D
library's CDN in the browser.

**How did you test the interface?** 58 pytest tests (including the panel state and the presence of every Search
action), plus `scripts/check_ui.py`: 29 scripted browser checks of every Search action, navigation, the 2D views,
settings keeping their values across page changes, the automatic fallback, window sizes from 1280 × 720 to
1920 × 1080 and browser console errors.


**Why squares and not the raw heatmap?** People plan searches in segments. Each square's value is the exact sum of
the cell probabilities, so nothing is invented. The 100 m detail view is still in Settings.

**What do red/amber/white mean exactly?** Red: the fewest squares holding 50 % of the probability. Amber: the
next squares, up to 80 %. White: the rest. It is a containment definition, the same idea as SAR "probability areas".

**Why is the last-seen square itself not red?** The distance model (lognormal) gives very little probability to
"did not move at all", and the 2πr area correction spreads the probability over rings. Real systems add an explicit
"stayed put" probability. This is listed as a limitation.

**Did you use real historical data?** No, and on purpose. ISRID is not public. The NYS Forest Ranger dataset (6,779
incidents, 2012–2025) has found coordinates but records the last-seen point only as a place name, so distance
travelled cannot be computed. LostTrail's terrain is synthetic anyway. The app accepts a team's own records and ships
a demo set labelled as synthetic.

**How are historical records combined?** P₀ = (1 − w)·P_model + w·P_hist with w = w_max · n/(n + 20). The weight is
small for few records and capped. It is a mixture, not a product, so it cannot zero out areas and does not
double-count distance.

**Did history help?** It made the map better calibrated: the person fell inside the red squares 47 % of the time,
against 40 % for the model alone (ideal 50 %). It did not increase finds, and with 200 records success fell by
3.7 points (CI −6.7 to −1.0), because the plan spreads over ground three teams cannot reach in 8 h. That is why the
layer is off by default.

## Assumptions
Stationary person · no false positives · independent passes · perfect map · person inside the grid · illustrative
parameters · greedy (myopic) decisions.


## Version 3 — demo script (3 minutes)
1. **Mission** opens on the map of Triund: "Real terrain — Copernicus elevation, ESA land cover, OpenStreetMap trails;
   the missing person is simulated." Point at the Data tab if asked what is real.
2. **Load demonstration mission.** Red holds 50 % of the probability, amber the next 30 %. Point at how it follows
   the trails towards Snowline Café and Laka, and stays out of the cliffs.
3. Read **Next recommended action**: chance in the target cell, chance of spotting, walking time from the trailhead,
   chance of a find along the route, and the runner-up / most-probable alternatives with their relative rates.
4. **Click a cell**: probability, rank, comparison with its 8 neighbours, terrain facts, and the factors — distance,
   terrain preference, walking-time limit, stayed-put share.
5. **+30 min** twice: hatched searched cells, *Last update* explains what changed.
6. **Edit** → change weather to snow or mark the person injured → **Compute**: the area shrinks towards the
   last-seen point (slower, more likely to shelter).
7. **3D** to show the relief; **Reasoning** tab for the agent loop, Bayes update and decision rule with numbers.
8. **Evidence** → *On real terrain* table.

## Version 3 — likely questions

**Is the terrain really Triund?** Yes: Copernicus DEM GLO-30 elevation, ESA WorldCover 2021 land cover and OSM
trails, roads, streams and names, processed into a 100 m grid in UTM zone 43N. Checks show streams lie in valleys and
trails are passable. The DEM is a surface model, so forest cells include canopy height.

**What is still simulated?** The missing person, every search outcome and the demonstration case. The behaviour and
weather effects are assumptions; we did not find a public dataset of Indian lost-person incidents to fit them.

**Did you change the agent?** No. The Bayes update, utility, candidates, A\*, coordination and simulation are the
same; a test re-runs saved Experiment A scenarios and gets identical metrics. New behaviour is opt-in.

**How does time since last seen enter?** Dijkstra gives the walking time from the last-seen point to every cell over
the real terrain at the person's speed; cells further than the time they could have walked get little weight. Walking
time = daylight hours × 0.5 + dark hours × 0.15 (torch) or 0.05 (no torch); darkness comes from sunset at Triund.

**What is the probability outside the area?** The share of the distance model beyond the 7.5 km square in 36
directions, limited by walking time. It is part of the total probability, so empty searches inside make it grow —
the model never claims more certainty than it has.

**Why cap the trail slope at 20°?** Trails switchback, so their gradient is gentler than the hillside. Without the
cap trail walking was about 40 % too slow; with it the model takes 2.4 h from the Galu Devi trailhead to Triund.

**Are the route percentages invented?** No: each is the share of the current probability within about 100 m of a
named OSM route. They overlap, so they can add up to more than 100 %.

**What happens when the model is wrong (R2b)?** When the person wanders 30 % further than the model assumes, the
time limit and stayed-put share are partly wrong, so the gain shrinks from +9.0 to +6.7 pp (CI +2.3 to +11.0) but stays
significant (p = 0.0045).

**Does it work offline?** Yes: the map, tiles, contours, OSM layers and MapLibre are local files; a browser check
blocks every internet request and the demonstration still runs.

**Does it use real weather?** Optionally: *Use current conditions here* asks Open-Meteo for the current observation
at the last-seen point (only the coordinates are sent). The WMO weather code and visibility map to clear / rain / fog /
snow; temperature and wind are shown for context only. Offline, the user chooses. No forecast is used.

**Can it take evidence from outside the simulation?** Yes: on a selected cell, *Searched by another team — nothing
found* applies the same Bayes update as the agent's own teams, with that cell's spotting chance, and the Log records
it. The Log also lists every search by time, team, square and outcome.
