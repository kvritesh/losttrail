"""Search agents. All share one interface and see only percepts, never the hidden person.

An agent directs N search teams that share one belief map.

BayesianSearchAgent  - model-based, utility-based intelligent agent (ours)
LawnmowerAgent       - baseline: boustrophedon sweep, area split into one strip per team
ExpandingSquareAgent - baseline: rings spiralling outwards from the last known point
"""
import math

import numpy as np

from .belief import BeliefMap
from .pathfinding import astar


class Agent:
    name = "agent"

    def __init__(self, terrain, prior, cfg):
        self.terrain = terrain
        self.cfg = cfg
        n = cfg.n_teams
        # Every agent keeps the same belief tracker so POS/entropy are comparable;
        # only the Bayesian agent uses it to decide.
        self.belief = BeliefMap(prior)
        self.pos = [terrain.base] * n
        self.paths = [[] for _ in range(n)]   # remaining cells of each team's plan
        self.targets = [None] * n
        self.last_decision = None
        self.visited = set()

    def observe(self, team, percept):
        """Perceive: a team's position and the search outcome of the cell it just entered."""
        self.pos[team] = percept.position
        self.visited.add(percept.position)
        if not percept.found:
            self.belief.update_not_found(percept.position, self.terrain.pd[percept.position])

    def claimed(self, team):
        """Cells other teams are already heading to or through."""
        out = set()
        for j, path in enumerate(self.paths):
            if j != team:
                out.update(path)
        return out

    def act(self, team):
        """Return the next neighbouring cell for `team` to move into (and search), or None."""
        if not self.paths[team]:
            target = self.choose_target(team)
            self.targets[team] = target
            if target is None:
                return None
            path, _ = astar(self.terrain, self.pos[team], target)
            self.paths[team] = path[1:] if path else []
            if not self.paths[team]:
                return None
        return self.paths[team].pop(0)

    def choose_target(self, team):
        raise NotImplementedError


class BayesianSearchAgent(Agent):
    name = "bayesian"

    def choose_target(self, team):
        """Utility-based decision: maximise expected detection probability per minute.

        U(path to c) = sum_{x in path, x != start, x unclaimed} P(x) * pd(x)  /  T(path)
        Candidates are the top-K reachable, unclaimed cells by P(c) * pd(c); T comes from A*.
        """
        t = self.terrain
        here = self.pos[team]
        claimed = self.claimed(team)
        score = self.belief.p * t.pd
        score[~t.reachable] = 0.0
        score[here] = 0.0  # a move is required; returning later re-searches it
        for cell in claimed:
            score[cell] = 0.0
        k = self.cfg.k_candidates
        flat = np.argpartition(score.ravel(), -k)[-k:]
        candidates = []
        for f in flat:
            cell = (int(f // t.size), int(f % t.size))
            if score[cell] <= 0:
                continue
            path, minutes = astar(t, here, cell)
            if not path or minutes <= 0:
                continue
            cells = [x for x in dict.fromkeys(path[1:]) if x not in claimed]
            gain = float(sum(self.belief.p[x] * t.pd[x] for x in cells))
            candidates.append({"team": team, "cell": cell, "P": float(self.belief.p[cell]),
                               "pd": float(t.pd[cell]), "T": float(minutes), "gain": gain,
                               "U": gain / minutes})
        candidates.sort(key=lambda d: (-d["U"], d["T"]))
        self.last_decision = candidates
        if not candidates or candidates[0]["U"] < self.cfg.utility_eps:
            return None
        return candidates[0]["cell"]


class _OrderedSweepAgent(Agent):
    """Each team visits cells from its own fixed list, skipping cells already searched or
    claimed; a team that finishes its list helps with the others'."""

    def __init__(self, terrain, prior, cfg):
        super().__init__(terrain, prior, cfg)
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
