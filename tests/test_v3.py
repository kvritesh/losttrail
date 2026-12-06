"""Tests for v3: real-terrain region data, the opt-in mission model, explanations, and that v2 results are unchanged."""
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import uniform_filter

from losttrail.behaviour import (BRIGHT_CLOTHING_SWEEP, WEATHER, MissionContext, condition_factors, context_prior,
                                 effects_summary, person_speed, stay_share, walking_hours)
from losttrail.belief import BeliefMap
from losttrail.config import SimConfig
from losttrail.explain import assignment_explanations, cell_explanation, route_shares
from losttrail.region import load_region, lkp_candidates, make_region_scenario, region_terrain
from losttrail.simulation import Simulation, make_scenario
from losttrail.terrain import SWEEP_WIDTH_M, VEG_TIME_MULT

ROOT = Path(__file__).resolve().parent.parent
DEMO_LKP = (44, 41)   # Triund ridge campsites


@pytest.fixture(scope="module")
def region():
    return load_region("triund")


# ------------------------------------------------------------------ v2 is unchanged
def test_synthetic_benchmark_reproduces_saved_results():
    """The first scenarios of Experiment A, re-run with the v3 code, give exactly the saved v2 metrics."""
    saved = pd.read_csv(ROOT / "results" / "experiment_A.csv")
    for _, row in saved[saved.scenario < 2].iterrows():
        sc = make_scenario(int(row.seed), row.profile, float(row.mismatch), SimConfig())
        m = Simulation(sc, row.strategy, SimConfig()).run().metrics()
        assert (m["outcome"], m["searches"], m["unique_cells"], m["final_pos_cum"]) == \
               (row.outcome, row.searches, row.unique_cells, row.final_pos_cum)


def test_original_classes_and_update_unchanged():
    assert SWEEP_WIDTH_M[:3].tolist() == [160.0, 70.0, 35.0] and VEG_TIME_MULT[:3].tolist() == [1.0, 1.4, 2.0]
    rng = np.random.default_rng(1)
    p0 = rng.random((10, 10))
    b = BeliefMap(p0)
    ref = p0 / p0.sum()
    ref[3, 4] *= 0.5
    ref /= ref.sum()
    b.update_not_found((3, 4), 0.5)
    assert np.array_equal(b.p, ref) and b.outside == 0.0


# ------------------------------------------------------------------ real terrain data
def test_region_metadata_and_grid(region):
    meta, a = region
    assert meta["epsg"] == 32643 and meta["n"] == 75 and meta["cell_m"] == 100
    assert a["elevation"].shape == (75, 75) and np.isfinite(a["elevation"]).all()
    assert 1000 < a["elevation"].min() < a["elevation"].max() < 5000
    assert {"elevation", "landcover", "osm"} <= set(meta["sources"])
    names = {x["name"] for x in meta["anchors"]}
    assert {"Galu Devi Mandir", "Triund", "Indrahar Pass"} <= names


def test_streams_follow_valleys_and_trails_are_passable(region):
    _, a = region
    e = a["elevation"].astype(float)
    tpi = e - uniform_filter(e, 5)
    assert tpi[a["stream"]].mean() < -10            # streams lie below their surroundings
    assert (tpi[a["stream"]] < 0).mean() > 0.8
    assert a["passable"][a["trail"] | a["road"]].all()
    assert (a["slope_median_deg"][a["cliff"]] > 45).all()
    assert not a["passable"][a["water"]].any()


def test_region_terrain_feeds_the_unchanged_agent():
    t = region_terrain()
    assert t.size == 75 and t.reachable[t.base] and set(np.unique(t.veg)) <= set(range(7))
    assert ((t.pd > 0) & (t.pd <= t.cfg.pd_cap))[t.passable].all()
    cand = lkp_candidates(t)
    assert len(cand) > 100 and all(t.trail_only[tuple(c)] and t.elevation[tuple(c)] >= 2100 for c in cand)


def test_region_scenarios_are_reproducible():
    a, b = make_region_scenario(5), make_region_scenario(5)
    assert a.terrain.lkp == b.terrain.lkp and a.person == b.person and np.array_equal(a.prior, b.prior)
    assert a.terrain.reachable[a.person]


# ------------------------------------------------------------------ the opt-in mission model
@pytest.fixture(scope="module")
def demo_terrain():
    t = region_terrain(lkp=DEMO_LKP)
    return t


def _mean_dist(p, lkp):
    rr, cc = np.mgrid[0:p.shape[0], 0:p.shape[1]]
    return float((p * np.hypot(rr - lkp[0], cc - lkp[1])).sum())


def test_context_prior_is_a_distribution(demo_terrain):
    p, outside, comps = context_prior(demo_terrain, MissionContext())
    assert p.sum() == pytest.approx(1.0) and (p >= 0).all() and 0 <= outside < 1
    assert p[~demo_terrain.reachable].sum() == 0


def test_walking_time_limit_spreads_with_time(demo_terrain):
    short = context_prior(demo_terrain, MissionContext(hours_since_seen=1.0))[0]
    long = context_prior(demo_terrain, MissionContext(hours_since_seen=8.0))[0]
    assert _mean_dist(long, demo_terrain.lkp) > _mean_dist(short, demo_terrain.lkp)
    _, _, comps = context_prior(demo_terrain, MissionContext(hours_since_seen=1.0))
    far = comps["tau_h"] > 3 * comps["walk_hours"]
    assert comps["g"][far & np.isfinite(comps["tau_h"])].max() < 0.01   # unreachable in the time -> ~no weight


def test_person_factors_have_documented_effects(demo_terrain):
    base = MissionContext(hours_since_seen=4.0)
    assert person_speed(replace(base, fitness="high")) > person_speed(base) > person_speed(replace(base, injured=True))
    assert walking_hours(replace(base, dark_hours=3, torch=True)) > walking_hours(replace(base, dark_hours=3))
    assert stay_share(replace(base, injured=True)) > stay_share(base)
    assert stay_share(replace(base, weather="snow", shelter=True)) > stay_share(replace(base, weather="snow"))
    assert condition_factors(replace(base, weather="fog")) == (WEATHER["fog"][0], WEATHER["fog"][1])
    assert condition_factors(replace(base, bright_clothing=True))[1] == BRIGHT_CLOTHING_SWEEP
    p_inj = context_prior(demo_terrain, replace(base, injured=True))[0]
    p_fit = context_prior(demo_terrain, replace(base, fitness="high"))[0]
    assert _mean_dist(p_inj, demo_terrain.lkp) < _mean_dist(p_fit, demo_terrain.lkp)
    child = context_prior(demo_terrain, replace(base, age_group="child"))[2]["profile"]
    assert child.name == "child"
    assert any("Fog" in s for s in effects_summary(replace(base, weather="fog")))


def test_weather_changes_detection_and_speed():
    clear, fog = region_terrain(), region_terrain(time_factor=WEATHER["fog"][0], sweep_factor=WEATHER["fog"][1])
    m = clear.passable
    assert (fog.pd[m] < clear.pd[m]).all() and (fog.t_cell[m] > clear.t_cell[m]).all()


def test_outside_probability_bayes():
    p0 = np.full((5, 5), 1 / 25)
    b = BeliefMap(p0, outside=0.2)
    assert b.p.sum() + b.outside == pytest.approx(1.0) and b.outside == pytest.approx(0.2)
    before = b.outside
    denom = 1 - b.p[2, 2] * 0.6
    b.update_not_found((2, 2), 0.6)
    assert b.outside == pytest.approx(before / denom) and b.p.sum() + b.outside == pytest.approx(1.0)


def test_outside_grows_near_the_edge_and_with_time():
    edge = region_terrain(lkp=(3, 64))        # near Indrahar Pass, at the northern edge
    inner = region_terrain(lkp=DEMO_LKP)
    ctx = MissionContext(hours_since_seen=8.0)
    assert context_prior(edge, ctx)[1] > context_prior(inner, ctx)[1]
    assert context_prior(edge, MissionContext(hours_since_seen=8.0))[1] >= context_prior(edge, MissionContext(hours_since_seen=1.0))[1]


# ------------------------------------------------------------------ explanations
def test_explanations_match_the_agent():
    ctx = MissionContext(hours_since_seen=4.0, weather="fog")
    sc = make_region_scenario(3, context=ctx, lkp=DEMO_LKP)
    sim = Simulation(sc, "bayesian", SimConfig())
    for i in range(sim.cfg.n_teams):
        sim.agent.plan(i)
    ex = assignment_explanations(sim)
    assigned = [e for e in ex if e["state"] == "assigned"]
    assert assigned
    for e in assigned:
        assert tuple(e["cell"]) == sim.agent.targets[e["team"] - 1]
        assert e["U"] == pytest.approx(e["gain"] / e["T"])
        assert all(a["U_ratio"] <= 1 + 1e-9 for a in e["alternatives"])
        if "hottest" in e:
            assert e["hottest"]["U_ratio"] <= 1 + 1e-9
    _, _, comps = context_prior(sc.terrain, ctx)
    cx = cell_explanation(sc.terrain, sim.agent.belief, sc.prior, comps, DEMO_LKP)
    assert cx["p"] == pytest.approx(float(sim.agent.belief.p[DEMO_LKP])) and cx["factors"]
    shares = route_shares(sc.terrain, sim.agent.belief.p)
    assert shares and all(0 <= s["share"] <= 1 for s in shares)
    assert shares == sorted(shares, key=lambda s: -s["share"])


def test_entered_evidence_is_a_bayes_update():
    from ui.mission_view import DEMO, anchor_cell, build_mission, report_external_search, search_log
    m = build_mission(anchor_cell(DEMO["anchor"]), DEMO["form"], seed=2026)
    b, t = m["sim"].agent.belief, m["sim"].scenario.terrain
    cell = tuple(int(v) for v in np.unravel_index(int(np.argmax(b.p)), b.p.shape))
    p, out, pd = float(b.p[cell]), float(b.outside), float(t.pd[cell])
    report_external_search(m, cell)
    assert b.p[cell] == pytest.approx(p * (1 - pd) / (1 - p * pd))
    assert b.outside == pytest.approx(out / (1 - p * pd)) and b.p.sum() + b.outside == pytest.approx(1.0)
    log = search_log(m)
    assert log["evidence"][0]["square"] and log["evidence"][0]["p_after"] < log["evidence"][0]["p_before"]


def test_weather_codes_map_to_documented_conditions():
    from losttrail.weather import condition_from
    assert condition_from(0) == "clear" and condition_from(3) == "clear"
    assert condition_from(45) == "fog" and condition_from(2, visibility_m=400) == "fog"
    assert condition_from(63) == "rain" and condition_from(81) == "rain" and condition_from(95) == "rain"
    assert condition_from(73) == "snow" and condition_from(86) == "snow"


def test_weather_fetch_failure_raises_for_the_fallback(monkeypatch):
    import urllib.request
    from losttrail import weather

    def offline(*a, **k):
        raise urllib.error.URLError("no network")
    monkeypatch.setattr(urllib.request, "urlopen", offline)
    with pytest.raises(urllib.error.URLError):
        weather.fetch_current(32.26, 76.35)


def test_darkness_hours_are_counted_once():
    from datetime import date
    from ui.mission_view import elapsed_and_dark, sun_times
    d = date(2026, 12, 7)
    rise, sset = sun_times(d, 32.266, 76.352)
    hours, dark, _, _ = elapsed_and_dark("14:30", "18:30", d, 32.266, 76.352)
    assert hours == pytest.approx(4.0) and dark == pytest.approx((18.5 * 60 - sset) / 60)
    assert elapsed_and_dark("10:00", "15:00", d, 32.266, 76.352)[1] == 0.0          # all daylight
    h2, d2, _, _ = elapsed_and_dark("16:00", "08:00", d, 32.266, 76.352)            # across the night
    assert h2 == pytest.approx(16.0) and d2 == pytest.approx((1440 - sset + rise) / 60)
    assert 0 <= d2 <= h2


def test_review_regressions():
    from datetime import date
    from ui.mission_view import STATUS, elapsed_and_dark
    assert {"FOUND", "TIME_EXHAUSTED", "AREA_CLEARED", "NO_USEFUL_ACTION"} <= set(STATUS)      # all real outcomes
    assert elapsed_and_dark("14:30", "14:30", date(2026, 12, 7), 32.266, 76.352)[0] == 0.0       # not 24 h
    ctx = MissionContext(hours_since_seen=8.0)
    t = region_terrain(lkp=(3, 64))
    p, out, comps = context_prior(t, ctx)
    S, s = comps["S"], comps["stay_share"]
    stay_mass = float((p * (1 - out))[S > S.max() * 0.5].sum())                                 # mass near the LKP
    assert out > 0 and stay_mass >= s * float(S[S > S.max() * 0.5].sum()) - 1e-9                 # stayed-put share kept
    rows = {}
    for lkp in ((0, 40), (1, 40)):            # LKP on the edge vs one cell inside: similar outside share
        rows[lkp] = context_prior(region_terrain(lkp=lkp), ctx)[1]
    assert rows[(0, 40)] > 0.5 * rows[(1, 40)]
