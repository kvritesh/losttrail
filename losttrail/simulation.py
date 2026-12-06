"""Environment (holds the hidden truth), scenarios, the episode loop and metrics."""
from dataclasses import dataclass

import numpy as np

from .agents import AGENTS
from .belief import build_prior, sample_person
from .config import PROFILES, SimConfig
from .pathfinding import step_cost
from .terrain import generate_terrain


@dataclass(frozen=True)
class Percept:
    t: float
    position: tuple
    found: bool


@dataclass
class Scenario:
    seed: int
    profile: str
    mismatch: float
    terrain: object
    person: tuple
    prior: np.ndarray
    det_seed: int
    outside: float = 0.0      # opt-in: the agent's prior probability that the person is beyond the mapped area


def make_scenario(seed: int, profile: str = "hiker", mismatch: float = 0.0,
                  cfg: SimConfig = SimConfig(), lkp=None) -> Scenario:
    """Independent, reproducible streams for terrain, the person and detection luck.
    `lkp` optionally overrides the last known point (snapped to the nearest reachable cell)."""
    s_terrain, s_person, s_detect = np.random.SeedSequence(seed).spawn(3)
    terrain = generate_terrain(int(s_terrain.generate_state(1)[0]), cfg)
    if lkp is not None:
        reach = np.argwhere(terrain.reachable)
        i = int(np.argmin((reach[:, 0] - lkp[0]) ** 2 + (reach[:, 1] - lkp[1]) ** 2))
        terrain.lkp = (int(reach[i][0]), int(reach[i][1]))
    prof = PROFILES[profile]
    person = sample_person(terrain, prof, np.random.default_rng(s_person), mismatch)
    prior = build_prior(terrain, prof)  # the agent always assumes the nominal profile
    return Scenario(seed, profile, mismatch, terrain, person, prior,
                    int(s_detect.generate_state(1)[0]))


class Environment:
    """The world. Only this class knows where the person is."""

    def __init__(self, scenario: Scenario, n_teams: int):
        self.terrain = scenario.terrain
        self._person = scenario.person
        # Common random numbers: the k-th search of the true cell uses u[k] for every strategy.
        self._u = np.random.default_rng(scenario.det_seed).random(10_000)
        self._k = 0
        self.clock = [0.0] * n_teams
        self.pos = [self.terrain.base] * n_teams

    def _search(self, cell):
        if cell != self._person:
            return False
        u = self._u[self._k]
        self._k += 1
        return bool(u < self.terrain.pd[cell])

    def start(self) -> Percept:
        return Percept(0.0, self.terrain.base, self._search(self.terrain.base))

    def step(self, team, cell) -> Percept:
        cur = self.pos[team]
        assert max(abs(cell[0] - cur[0]), abs(cell[1] - cur[1])) == 1, "moves are to neighbours only"
        assert self.terrain.passable[cell], "cannot enter impassable cell"
        self.clock[team] += step_cost(self.terrain, cur, cell)
        self.pos[team] = cell
        return Percept(self.clock[team], cell, self._search(cell))


class Simulation:
    """One search episode: perceive -> update belief -> decide -> act, until termination.

    Teams move asynchronously; the team with the earliest clock always acts next, so
    percepts reach the shared belief in true time order.
    """

    def __init__(self, scenario: Scenario, agent_name: str = "bayesian", cfg: SimConfig = SimConfig(), prior=None):
        self.scenario = scenario
        self.cfg = cfg
        self.env = Environment(scenario, cfg.n_teams)
        if prior is None:  # an explicit prior (e.g. blended with historical records) takes precedence
            prior = scenario.prior if cfg.prior_terrain else \
                build_prior(scenario.terrain, PROFILES[scenario.profile], use_terrain=False)
        self.prior = prior
        self.agent = AGENTS[agent_name](scenario.terrain, prior, cfg, outside=scenario.outside)
        self.active = [True] * cfg.n_teams
        self.outcome = None
        self.found_time = None
        self.trace = []
        self._handle(0, self.env.start(), None)

    @property
    def done(self):
        return self.outcome is not None

    @property
    def t(self):
        """Mission time = earliest clock among active teams."""
        clocks = [c for c, a in zip(self.env.clock, self.active) if a]
        return min(clocks) if clocks else max(self.env.clock)

    def _handle(self, team, percept, target):
        self.agent.observe(team, percept)
        b = self.agent.belief
        self.trace.append({"t": percept.t, "team": team, "r": percept.position[0], "c": percept.position[1],
                           "found": percept.found, "pos_cum": b.pos_cum, "entropy": b.entropy,
                           "max_p": b.max_p, "target": target})
        if percept.found:
            self.outcome, self.found_time = "FOUND", percept.t
        elif b.pos_cum >= self.cfg.pos_stop:
            self.outcome = "AREA_CLEARED"

    def step(self):
        if self.done:
            return
        team = min((i for i in range(self.cfg.n_teams) if self.active[i]), key=lambda i: self.env.clock[i])
        if self.env.clock[team] >= self.cfg.t_max:
            self.active[team] = False
        else:
            cell = self.agent.act(team)
            if cell is None:
                self.active[team] = False
            else:
                self._handle(team, self.env.step(team, cell), self.agent.targets[team])
        if not self.done and not any(self.active):
            self.outcome = "TIME_EXHAUSTED" if max(self.env.clock) >= self.cfg.t_max else "NO_USEFUL_ACTION"

    def run(self, max_steps=200_000):
        for _ in range(max_steps):
            if self.done:
                break
            self.step()
        return self

    def run_until(self, t):
        while not self.done and self.t < t:
            self.step()
        return self

    def team_paths(self):
        paths = [[self.scenario.terrain.base] for _ in range(self.cfg.n_teams)]
        for s in self.trace[1:]:
            paths[s["team"]].append((s["r"], s["c"]))
        return paths

    def metrics(self) -> dict:
        found = self.outcome == "FOUND"
        km = 0.0
        for path in self.team_paths():
            for a, b in zip(path, path[1:]):
                km += (2 ** 0.5 if a[0] != b[0] and a[1] != b[1] else 1.0) * self.cfg.cell_m / 1000
        cells = [(s["r"], s["c"]) for s in self.trace]
        return {"seed": self.scenario.seed, "profile": self.scenario.profile,
                "mismatch": self.scenario.mismatch, "strategy": self.agent.name,
                "outcome": self.outcome, "found": found,
                "time_min": round(self.found_time, 2) if found else self.cfg.t_max,
                "distance_km": round(km, 2), "searches": len(cells),
                "unique_cells": len(set(cells)), "revisits": len(cells) - len(set(cells)),
                "final_pos_cum": round(self.agent.belief.pos_cum, 4)}
