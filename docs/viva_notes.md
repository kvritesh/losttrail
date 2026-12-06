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
| Tests | 39 passing |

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
1. **Live mission**, Probability layer: point out the belief heatmap over the terrain, the dotted 50 % / 90 %
   containment contours and the star (last known point).
2. Press **+30 min** twice. The searched corridor turns dark (Bayes update) and the contours shift. Read one row of
   *Why this decision?* aloud: P, pd, walking minutes, utility in % per hour.
3. Turn on **Reveal true location** and press **Run to end**.
4. **Head-to-head**: press **Run both to end** and read the verdict line.
5. **Experiments**: forest plot (all CIs right of zero), then the ablation (travel time matters most).
6. **How it works**: move the Bayes sliders to show probability flowing out of a searched cell.

## Assumptions
Stationary person · no false positives · independent passes · perfect map · person inside the grid · illustrative
parameters · greedy (myopic) decisions.
