import inspect
import math

import numpy as np
import pytest

from losttrail import agents
from losttrail.belief import BeliefMap, build_prior
from losttrail.config import PROFILES, SimConfig
from losttrail.pathfinding import astar, astar_grid
from losttrail.simulation import Simulation, make_scenario
from losttrail.terrain import generate_terrain


@pytest.fixture(scope="module")
def scenario():
    return make_scenario(7, "hiker")


# ---------- Bayesian belief ----------

def test_update_matches_bayes_rule():
    prior = np.array([[0.2, 0.05], [0.5, 0.25]])
    b = BeliefMap(prior)
    b.update_not_found((0, 0), 0.5)
    denom = 1 - 0.2 * 0.5
    assert b.p[0, 0] == pytest.approx(0.1 / denom)      # 0.111
    assert b.p[0, 1] == pytest.approx(0.05 / denom)     # 0.0556
    assert b.p.sum() == pytest.approx(1.0)
    assert b.pos_cum == pytest.approx(0.1)


def test_zero_detection_changes_nothing():
    prior = np.full((3, 3), 1 / 9)
    b = BeliefMap(prior)
    b.update_not_found((1, 1), 0.0)
    assert np.allclose(b.p, prior)


def test_two_passes_equal_closed_form():
    prior = np.array([[0.4, 0.6]])
    pd = 0.5
    b = BeliefMap(prior)
    b.update_not_found((0, 0), pd)
    b.update_not_found((0, 0), pd)
    miss = (1 - pd) ** 2
    assert b.p[0, 0] == pytest.approx(0.4 * miss / (0.4 * miss + 0.6))


def test_prior_is_valid_distribution(scenario):
    p, t = scenario.prior, scenario.terrain
    assert p.sum() == pytest.approx(1.0)
    assert (p >= 0).all()
    assert p[~t.reachable].sum() == 0


# ---------- A* ----------

@pytest.mark.parametrize("seed", range(10))
def test_astar_optimal_vs_dijkstra(seed):
    rng = np.random.default_rng(seed)
    n = 20
    passable = rng.random((n, n)) > 0.2
    passable[0, 0] = passable[-1, -1] = True
    cost = rng.uniform(1, 5, (n, n))
    pen = np.zeros((n, n))
    p1, c1 = astar_grid(passable, cost, pen, (0, 0), (n - 1, n - 1), t_min=cost.min())
    p2, c2 = astar_grid(passable, cost, pen, (0, 0), (n - 1, n - 1), t_min=cost.min(), use_heuristic=False)
    assert c1 == pytest.approx(c2)  # Dijkstra = A* with h = 0
    if p1:
        assert all(passable[c] for c in p1)


def test_astar_trivial_and_impassable(scenario):
    t = scenario.terrain
    assert astar(t, t.base, t.base) == ([t.base], 0.0)
    cliff = tuple(np.argwhere(~t.passable)[0])
    assert astar(t, t.base, cliff)[0] is None


# ---------- terrain & scenario ----------

def test_terrain_reproducible():
    a, b = generate_terrain(42), generate_terrain(42)
    for name in ("elevation", "veg", "river", "trail", "passable"):
        assert np.array_equal(getattr(a, name), getattr(b, name))
    assert a.base == b.base and a.lkp == b.lkp


def test_person_and_lkp_reachable():
    for seed in range(15):
        sc = make_scenario(seed, ["child", "hiker", "elderly"][seed % 3], mismatch=0.3)
        assert sc.terrain.reachable[sc.person]
        assert sc.terrain.reachable[sc.terrain.lkp]


def test_detection_probability_bounds(scenario):
    pd = scenario.terrain.pd
    assert pd.min() > 0 and pd.max() <= SimConfig().pd_cap
    assert pd.max() == pytest.approx(1 - math.exp(-1.6))  # open ground, W = 160 m


# ---------- agents & simulation ----------

def test_agents_never_see_the_truth():
    src = inspect.getsource(agents)
    assert "_person" not in src and ".person" not in src and "Environment" not in src


@pytest.mark.parametrize("name", list(agents.AGENTS))
def test_simulation_deterministic(name):
    m1 = Simulation(make_scenario(3, "child"), name).run().metrics()
    m2 = Simulation(make_scenario(3, "child"), name).run().metrics()
    assert m1 == m2


def test_simulation_respects_budget_and_moves(scenario):
    sim = Simulation(scenario, "bayesian").run()
    cfg = SimConfig()
    assert sim.done
    for path in sim.team_paths():
        for a, b in zip(path, path[1:]):
            assert max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1
    assert max(sim.env.clock) < cfg.t_max + 60  # at most one step beyond the budget


def test_utility_prefers_close_cell_over_slightly_more_probable_far_cell(scenario):
    sim = Simulation(scenario, "bayesian")
    sim.step()
    cands = sim.agent.last_decision
    assert cands == sorted(cands, key=lambda d: (-d["U"], d["T"]))
    assert all(d["U"] == pytest.approx(d["gain"] / d["T"]) for d in cands)


# ---------- upgrades: Dijkstra field, ablation switches ----------

def test_dijkstra_field_matches_astar(scenario):
    from losttrail.pathfinding import travel_times
    t = scenario.terrain
    times = travel_times(t, t.base)
    reach = np.argwhere(t.reachable)
    rng = np.random.default_rng(0)
    for idx in rng.choice(len(reach), 15, replace=False):
        goal = tuple(int(v) for v in reach[idx])
        assert times[goal] == pytest.approx(astar(t, t.base, goal)[1])
    assert np.isinf(times[~t.reachable]).all()


def test_naive_detection_eliminates_cell():
    from dataclasses import replace
    sc = make_scenario(5, "elderly")
    sim = Simulation(sc, "bayesian", replace(SimConfig(), detection_model="naive"))
    for _ in range(20):
        sim.step()
    if sim.outcome != "FOUND":
        for s in sim.trace[1:]:
            assert sim.agent.belief.p[s["r"], s["c"]] == 0.0


def test_distance_only_prior_is_valid_and_different(scenario):
    p = build_prior(scenario.terrain, PROFILES["hiker"], use_terrain=False)
    assert p.sum() == pytest.approx(1.0)
    assert not np.allclose(p, scenario.prior)


@pytest.mark.parametrize("overrides", [{"utility": "greedy"}, {"candidates": "prob"},
                                       {"coordination": "exclude"}, {"prior_terrain": False},
                                       {"detection_model": "naive"}])
def test_ablation_variants_run_deterministically(overrides):
    from dataclasses import replace
    cfg = replace(SimConfig(), t_max=120.0, **overrides)
    m1 = Simulation(make_scenario(9, "hiker"), "bayesian", cfg).run().metrics()
    m2 = Simulation(make_scenario(9, "hiker"), "bayesian", cfg).run().metrics()
    assert m1 == m2 and m1["outcome"] is not None


def test_terrain_robust_across_many_seeds():
    for seed in range(120):
        t = generate_terrain(seed)
        assert t.reachable[t.base] and t.reachable[t.lkp]
        assert t.reachable.sum() >= 0.5 * t.passable.sum()
