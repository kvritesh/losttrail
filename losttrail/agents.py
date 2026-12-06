"""Search agents. All share one interface and see only percepts, never the hidden person.

An agent directs N search teams that share one belief map.

BayesianSearchAgent  - model-based, utility-based intelligent agent (ours)
LawnmowerAgent       - baseline: boustrophedon sweep, area split into one strip per team
ExpandingSquareAgent - baseline: rings spiralling outwards from the last known point
"""
import math

import numpy as np

from .belief import BeliefMap
from .pathfinding import astar, travel_times


class Agent:
    name = "agent"

    def __init__(self, terrain, prior, cfg, outside=0.0):
        self.terrain = terrain
        self.cfg = cfg
        n = cfg.n_teams
        # Every agent keeps the same belief tracker so POS/entropy are comparable;
        # only the Bayesian agent uses it to decide. `outside` (opt-in): probability beyond the mapped area.
        self.belief = BeliefMap(prior, outside)
        self.pos = [terrain.base] * n
        self.paths = [[] for _ in range(n)]   # remaining cells of each team's plan
        self.targets = [None] * n
        self.last_decision = None
        self.decisions = {}   # team -> the ranked candidates of its latest decision (for explanations only)
        self.visited = set()

    def observe(self, team, percept):
        """Perceive: a team's position and the search outcome of the cell it just entered."""
        self.pos[team] = percept.position
        self.visited.add(percept.position)
        if not percept.found:
            pd = 1.0 if self.cfg.detection_model == "naive" else self.terrain.pd[percept.position]
            self.belief.update_not_found(percept.position, pd)

    def claimed(self, team):
        """Cells other teams are already heading to or through."""
        out = set()
        for j, path in enumerate(self.paths):
            if j != team:
                out.update(path)
        return out

    def plan(self, team):
        """Make sure `team` has a plan (target and A* path). Returns False if there is nothing useful to do."""
        if not self.paths[team]:
            target = self.choose_target(team)
            self.targets[team] = target
            if target is None:
                return False
            path, _ = astar(self.terrain, self.pos[team], target)
            self.paths[team] = path[1:] if path else []
        return bool(self.paths[team])

    def act(self, team):
        """Return the next neighbouring cell for `team` to move into (and search), or None."""
        if not self.plan(team):
            return None
        return self.paths[team].pop(0)

    def choose_target(self, team):
        raise NotImplementedError


class BayesianSearchAgent(Agent):
    name = "bayesian"

    def choose_target(self, team):
        """Utility-based decision: maximise expected detection probability per minute.

        1. Coordination: cells other teams will search are discounted to the probability
           expected AFTER their search, P(x)(1 - pd(x)) (expected-posterior coordination).
        2. Candidates: top-K cells by P*pd, plus top-K by P*pd / T where T is the travel time
           to every cell from one Dijkstra run, so nearby good cells are never overlooked.
        3. Utility: U = sum_{x in A* path} P(x) pd(x) / T_A*(path); choose the highest U.
        """
        t, cfg = self.terrain, self.cfg
        here = self.pos[team]
        p = self.belief.p.copy()
        for cell in self.claimed(team):
            p[cell] *= (1.0 - t.pd[cell]) if cfg.coordination == "discount" else 0.0
        score = p * t.pd
        score[~t.reachable] = 0.0
        score[here] = 0.0  # a move is required; returning later re-searches it

        k = cfg.k_candidates
        shortlist = set(np.argpartition(score.ravel(), -k)[-k:].tolist())
        if cfg.candidates == "travel":
            times = travel_times(t, here)
            rate = np.where(np.isfinite(times) & (times > 0), score / np.maximum(times, 1e-9), 0.0)
            shortlist |= set(np.argpartition(rate.ravel(), -k)[-k:].tolist())

        candidates = []
        for f in shortlist:
            cell = (f // t.size, f % t.size)
            if score[cell] <= 0:
                continue
            path, minutes = astar(t, here, cell)
            if not path or minutes <= 0:
                continue
            gain = float(sum(p[x] * t.pd[x] for x in dict.fromkeys(path[1:])))
            candidates.append({"team": team, "cell": cell, "P": float(p[cell]), "pd": float(t.pd[cell]),
                               "T": float(minutes), "gain": gain, "U": gain / minutes})
        if cfg.utility == "greedy":  # ablation: goal-based, ignores travel time
            candidates.sort(key=lambda d: (-d["P"] * d["pd"], d["T"]))
        else:
            candidates.sort(key=lambda d: (-d["U"], d["T"]))
        self.last_decision = candidates
        self.decisions[team] = candidates
        if not candidates or candidates[0]["gain"] / candidates[0]["T"] < cfg.utility_eps:
            return None
        return candidates[0]["cell"]


class _OrderedSweepAgent(Agent):
    """Each team visits cells from its own fixed list, skipping cells already searched or
    claimed; a team that finishes its list helps with the others'."""

    def __init__(self, terrain, prior, cfg, outside=0.0):
        super().__init__(terrain, prior, cfg, outside)
        self.lists = [[c for c in lst if terrain.reachable[c]] for lst in self.make_lists()]
        self.n_reachable = int(terrain.reachable.sum())

    def make_lists(self):
        raise NotImplementedError

    def choose_target(self, team):
        if len(self.visited) >= self.n_reachable:
            self.visited = set(self.pos)  # whole area covered: start a second pass
        claimed = self.claimed(team)
        order = self.lists[team] + [c for j, lst in enumerate(self.lists) if j != team for c in lst]
        for cell in order:
            if cell not in self.visited and cell not in claimed and cell != self.pos[team]:
                self.last_decision = [{"team": team, "cell": cell, "rule": "next cell in sweep order"}]
                return cell
        return None


class LawnmowerAgent(_OrderedSweepAgent):
    name = "lawnmower"

    def make_lists(self):
        n, k = self.terrain.size, self.cfg.n_teams
        br, bc = self.terrain.base
        rows = list(range(n)) if br < n / 2 else list(range(n - 1, -1, -1))
        left_first = bc < n / 2
        order = []
        for i, r in enumerate(rows):
            cols = range(n) if (i % 2 == 0) == left_first else range(n - 1, -1, -1)
            order.extend((r, c) for c in cols)
        size = math.ceil(len(order) / k)
        return [order[i * size:(i + 1) * size] for i in range(k)]  # one strip per team


class ExpandingSquareAgent(_OrderedSweepAgent):
    name = "expanding_square"

    def make_lists(self):
        n = self.terrain.size
        lr, lc = self.terrain.lkp
        cells = [(r, c) for r in range(n) for c in range(n)]
        # Ring index (Chebyshev distance) first, then angle around the LKP; teams share it.
        order = sorted(cells, key=lambda p: (max(abs(p[0] - lr), abs(p[1] - lc)),
                                             math.atan2(p[0] - lr, p[1] - lc)))
        return [order] + [[] for _ in range(self.cfg.n_teams - 1)]


AGENTS = {a.name: a for a in (BayesianSearchAgent, LawnmowerAgent, ExpandingSquareAgent)}
