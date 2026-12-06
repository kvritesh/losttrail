# LostTrail viva notes

## 30-second pitch
LostTrail is a model-based, utility-based agent that directs 3 search teams looking for a lost person. It keeps a
probability map over 2,500 cells, updates it with Bayes' rule after every empty search, and sends each team where
the expected detection per minute is highest, using A* travel times. Over 100 paired scenarios it found the
person 31 % of the time vs 23 % (expanding square) and 10 % (lawnmower).

## Equations to write on the board
| | |
|---|---|
| Prior | P₀(c) = D(r)·A(c)·R(c)/Z, D(r) = f_lognormal(r)/(2πr) |
| Detection | pd = 1 − e^(−W·L/A); open 0.80, forest 0.50, dense 0.30; n passes: 1 − (1 − pd)ⁿ |
| Bayes update | P′(s) = P(s)(1 − pd)/(1 − P(s)pd); P′(c) = P(c)/(1 − P(s)pd) |
| Utility | U = Σ_path P(x)pd(x) / T_A*(path) |
| A* | f = g + h; h = t_min·(max(dx,dy) + (√2−1)·min(dx,dy)) |
| Tobler | v = 6·e^(−3.5·(tan θ + 0.05)) km/h |
| POS | 1 − ∏(1 − Pₖ(sₖ)pdₖ) |
| Entropy | H = −Σ P log₂ P (max ≈ 11.3 bits) |

Worked examples: Bayes — P = 0.20, pd = 0.5 → 0.111, others ×1/0.9. Utility — A (P 0.08, pd 0.5, 10 min) =
0.004/min beats B (P 0.12, pd 0.3, 30 min) = 0.0012/min.

## Likely questions
**Why is it an agent, not just an algorithm?** It runs a perceive → update → decide → act loop; its internal
belief changes with every percept and its actions depend on that belief.

**Which agent type?** Model-based (belief over hidden state) + utility-based (expected detection per minute).
Not learning — parameters are not trained.

**Environment properties?** Partially observable, stochastic, sequential, static, discrete, single agent
(controlling 3 teams).

**Why do unsearched cells gain probability?** Normalisation: the evidence "not in s" removes mass from s and the
rest is rescaled so the total stays 1.

**What if the person is in a searched cell but was missed?** pd < 1, so that cell keeps (1 − pd) of its weight
and the agent may come back. pd is capped at 0.95 so nothing is ruled out for good.

**Why not just search the most probable cell?** Travel time — see the utility example.

**Is greedy optimal?** Without travel costs, yes (Blackwell: search the cell with highest P·pd/cost). With travel
costs it is NP-hard (orienteering/TSP-like) and the exact POMDP is intractable, so greedy is a principled heuristic.

**Is your heuristic admissible?** Yes: t_min is the cheapest per-cell cost anywhere and octile distance is the
shortest 8-connected distance, so h ≤ true cost. Tested: A* cost = Dijkstra cost on random grids.

**Why K = 12 candidates?** Running A* to all 2,500 cells per decision is wasteful; the best cells by P·pd are
almost always in the top 12. It keeps each decision to a few milliseconds.

**How did you make the comparison fair?** Paired design: same terrain, person, start, movement and detection
model, budget, and the same random numbers for detection (common random numbers). Only the policy differs.

**Why is the success rate only 31 %?** Three teams can search ~15 % of 25 km² in 8 h — that is realistic. The
point is the relative gain: 3× the lawnmower.

**Why isn't the gain over expanding square significant on success rate?** Both search near the LKP first. The
agent is significantly faster (Wilcoxon p = 0.045) and its success-rate lead is 31 % vs 23 % (McNemar p = 0.077);
more scenarios would be needed to confirm that difference. We report it honestly.

**What if your prior is wrong?** Experiment B (person wanders 30 % further, weaker preferences): advantage shrinks
to 27 % vs 22 % but remains, because Bayesian updating corrects the prior with evidence.

**Why do teams revisit cells?** They cross searched ground to reach high-utility areas, and re-searching a
promising cell is rational when pd < 1.

**How would you handle a moving person?** Add a prediction step before each update: P ← P·M (transition model),
making it a Bayes filter / HMM.

**Where do the numbers come from?** Sweep widths and profiles are illustrative values inspired by search theory
(Koopman) and lost-person research (Koester, ISRID); the terrain is synthetic. Stated in the report.

**How does the agent avoid seeing the truth?** Only `Environment` stores the person; agents receive `Percept`
objects. A test fails if agent code references the hidden location.

## Assumptions
Stationary person · no false positives · independent passes · perfect map · person inside the grid ·
illustrative parameters · greedy decisions.
