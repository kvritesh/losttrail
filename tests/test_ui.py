"""Dashboard helpers: segments, historical prior, formatting, components and figures."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from losttrail.belief import containment_area_km2, containment_map
from losttrail.config import PROFILES
from losttrail.history import blend, build_prior, distance_density, load_incidents, simulated_records
from losttrail.regions import classify, parse_ref, ref, segment_of, segment_probs
from losttrail.simulation import Simulation, make_scenario
from ui import components as ui
from ui import figures as figs

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


@pytest.fixture(scope="module")
def sim():
    s = Simulation(make_scenario(18, "hiker"), "bayesian").run_until(60)
    return s


# ---------- segments ----------

def test_segment_probabilities_are_exact_sums(sim):
    p = sim.agent.belief.p
    seg = segment_probs(p)
    assert seg.shape == (10, 10)
    assert seg.sum() == pytest.approx(1.0)
    assert seg[2, 3] == pytest.approx(p[10:15, 15:20].sum())


def test_priority_classes_follow_containment():
    rng = np.random.default_rng(1)
    seg = rng.random((10, 10)) ** 4
    seg /= seg.sum()
    cls = classify(seg)
    assert seg[cls == 2].sum() >= 0.5 and seg[cls >= 1].sum() >= 0.8
    # high squares are the most likely ones
    assert seg[cls == 2].min() >= seg[cls < 2].max()


def test_grid_references():
    assert ref(5, 4) == "E6" and parse_ref("e6") == (5, 4)
    assert segment_of((27, 22)) == (5, 4)
    with pytest.raises(ValueError):
        parse_ref("Z99")


def test_containment_uniform_and_peaked():
    p = np.full((10, 10), 0.01)
    assert containment_area_km2(p, 0.5, 0.1) == pytest.approx(0.5)
    q = np.zeros((10, 10))
    q[0, 0], q[0, 1] = 0.6, 0.4
    assert containment_area_km2(q, 0.5, 0.1) == pytest.approx(0.01)
    assert containment_map(q)[0, 1] == pytest.approx(1.0)


# ---------- historical records ----------

def test_density_integrates_to_one():
    f = distance_density(np.random.default_rng(0).lognormal(0.4, 0.6, 40))
    r = np.linspace(0.01, 30, 30000)
    assert np.trapezoid(f(r), r) == pytest.approx(1.0, abs=0.01)


def test_shrinkage_weight_and_no_zeroing():
    a = np.full((4, 4), 1 / 16)
    b = np.zeros((4, 4))
    b[0, 0] = 1.0
    p, w = blend(a, b, n=20, w_max=0.4)
    assert w == pytest.approx(0.4 * 20 / 40)
    assert (p > 0).all() and p.sum() == pytest.approx(1.0)
    assert blend(a, b, n=0, w_max=0.4)[1] == 0.0


def test_build_prior_pools_and_skips_bad_rows():
    sc = make_scenario(3, "child")
    recs = load_incidents(pd.DataFrame({"incident_id": ["a", "b", "c"], "profile": ["hiker", "hiker", "child"],
                                        "source": "test", "verified": [True, False, True],
                                        "distance_km": [1.2, -5, 2.0]}))
    prior, s = build_prior(sc.terrain, "child", recs, sc.prior, w_max=0.3)
    assert s.n_used == 2 and s.pooled and any("skipped" in w for w in s.warnings)
    assert prior.sum() == pytest.approx(1.0) and 0 < s.weight < 0.3


def test_coordinates_give_haversine_distance():
    recs = load_incidents(pd.DataFrame({"incident_id": ["x"], "profile": ["hiker"], "source": ["t"], "verified": [1],
                                        "lkp_lat": [44.0], "lkp_lon": [-74.0], "found_lat": [44.01], "found_lon": [-74.0]}))
    assert recs.distance_km.iloc[0] == pytest.approx(1.112, abs=0.01)


def test_demo_records_are_labelled_synthetic():
    recs = load_incidents(ROOT / "data" / "incidents" / "synthetic_demo.csv")
    assert not recs.verified.any()
    assert recs.notes.str.contains("SYNTHETIC").all()


def test_simulated_records_profile():
    recs = simulated_records(PROFILES["hiker"], 30, np.random.default_rng(0))
    assert len(recs) == 30 and recs.usable.all() and not recs.verified.any()


# ---------- presentation ----------

def test_formatting():
    assert ui.fmt_prob(0.00126) == "0.13 %"
    assert ui.fmt_rate(6.36e-4) == "3.82 %/h"
    assert ui.fmt_minutes(101) == "1 h 41 min"


def test_components_render(sim):
    rows = figs.segment_table(sim)
    for html in (ui.status_block(sim), ui.headline(sim), ui.assignments(sim), ui.square_detail(rows[0]),
                 ui.technical_details(sim), ui.legend("priority"), ui.legend("detailed")):
        assert isinstance(html, str) and html.startswith("<") and "\n    " not in html
    assert "red squares" in ui.headline(sim)
    rec = ui.recommendation(sim)
    assert "Team" in rec and "min walk" in rec          # taken from the agent's current assignments
    assert "last seen" in ui.mission_line("hiker", 3, "E6") and "note" not in ui.assignments(sim, note=False)


def test_search_map_labels_match_belief(sim):
    fig = figs.search_map(sim, "priority", selected=(5, 4), reveal=True)
    squares = next(t for t in fig.data if t.name == "squares")
    seg = segment_probs(sim.agent.belief.p)
    cls = classify(seg)
    for (r, c), text in zip(squares.customdata, squares.text):
        if cls[r, c] >= 1:
            assert text.rstrip("%") in (f"{seg[r, c] * 100:.0f}", f"{seg[r, c] * 100:.1f}")
        else:
            assert text == ""
    assert fig.layout.yaxis.scaleanchor == "x" and len(fig.layout.shapes) == 1
    assert len(figs.search_map(sim, "detailed").data) > 8


def test_what_changed_reports_movement():
    s = Simulation(make_scenario(18, "hiker"), "bayesian")
    before = ui.snapshot(s)
    s.run_until(30)
    text = ui.what_changed(before, s)
    assert "without finding the person" in text or s.outcome == "FOUND"


@pytest.mark.skipif(not (RESULTS / "summary.json").exists(), reason="no experiment results")
def test_evidence_figures_use_saved_results():
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    cmp_ = figs.comparison_chart(summary)
    assert list(cmp_.data[0].x) == pytest.approx([t["success_diff"] * 100 for e in ("A", "B")
                                                  for t in summary[e]["tests"]])
    figs.ablation_chart(summary)
    if "history" in summary:
        hist = figs.history_chart(summary["history"])
        assert len(hist.data[0].x) == 4
    figs.sensitivity_chart(pd.read_csv(RESULTS / "sensitivity.csv"))
    figs.detection_curves(pd.read_csv(RESULTS / "experiment_A.csv"))


def test_record_types_are_unmistakable():
    from losttrail.history import HistorySummary
    s = HistorySummary(n_records=42, n_used=24, n_verified=0, weight=0.2, median_km=1.8)
    demo = ui.history_note(s, "the synthetic demonstration set", "demo")
    assert "Synthetic demo data" in demo and "not real incidents" in demo and "did not help" in demo
    up = ui.history_note(HistorySummary(n_used=10, n_verified=4, weight=0.1, median_km=2.0), "mine.csv", "upload")
    assert "Your uploaded records" in up and "4 of 10" in up and "cannot check" in up
    assert "No file uploaded yet" in ui.history_note(None, "", "upload", waiting_for_file=True)
    assert ui.history_note(None, "", "off") == ""
    kinds = ui.record_kinds()
    assert all(k in kinds for k in ("Real public records", "Synthetic demo records", "Your own records", "Not used"))


def test_history_findings_state_both_results():
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    calib = json.loads((RESULTS / "calibration.json").read_text(encoding="utf-8"))
    text = ui.history_findings(calib, summary["history"], 3)
    assert "more accurate" in text and "did not find people sooner" in text
    assert f"{calib['history_200']['person_in_high_priority'] * 100:.0f} %" in text


def test_last_seen_square_explained(sim):
    rows = figs.segment_table(sim)
    assert "last-seen square" in ui.square_detail(rows[0], is_lkp=True)
    assert "last-seen square" not in ui.square_detail(rows[0])


def test_history_note_counts_are_consistent():
    from losttrail.history import HistorySummary
    note = ui.history_note(HistorySummary(n_records=42, n_used=24, weight=0.16, median_km=1.8), "demo", "demo")
    assert "24 of 42 records used" in note
    pooled = ui.history_note(HistorySummary(n_records=5, n_used=5, pooled=True, weight=0.1, median_km=1.0), "f", "upload")
    assert "All 5 records used" in pooled


# ---------- 3D terrain view ----------

def test_terrain_args_carry_real_model_data(sim):
    from ui.terrain_view import terrain_args
    a = terrain_args(sim, selected=(5, 4), reveal=True)
    t = sim.scenario.terrain
    assert np.array(a["elev"]).shape == (50, 50) and np.array(a["cum"]).shape == (50, 50)
    assert np.allclose(a["cum"], np.round(containment_map(sim.agent.belief.p), 4))
    assert np.allclose(np.array(a["seg"]["p"]).sum(), 1.0, atol=1e-3)
    assert a["lkp"] == list(t.lkp) and a["selected"] == [5, 4] and a["person"] == list(sim.scenario.person)
    assert np.array(a["srch"]).sum() == len({(s["r"], s["c"]) for s in sim.trace})
    assert a["terrain_sig"] == terrain_args(sim)["terrain_sig"]  # stable: terrain is rebuilt only when it changes
    assert terrain_args(sim)["person"] is None


def test_terrain_component_files_present():
    html = (ROOT / "ui" / "terrain3d" / "index.html").read_text(encoding="utf-8")
    for needed in ("streamlit:componentReady", "streamlit:setComponentValue", "aCum", "OrbitControls", "error"):
        assert needed in html


# ---------- public records (context only) ----------

def test_public_records_summary_is_consistent():
    from losttrail.public_records import load, summarise
    s = summarise(load())
    assert s["n"] == 6779 and s["first"] == "2012-01-02" and s["last"] == "2025-12-28"
    assert s["outside"] == 1926 and abs(s["outside_share"] - 1926 / 6779) < 1e-9
    assert sum(s["per_year"].values()) == s["n"]
    assert abs(s["same_day"] + s["next_day"] + s["longer"] - 1) < 1e-9
    figs.records_year_chart(s)
    figs.records_activity_chart(s)


def test_trace_paths_cover_rivers_and_trails():
    from ui.terrain_view import trace_paths
    t = make_scenario(18, "hiker").terrain
    for mask in (t.river, t.trail):
        paths = trace_paths(mask)
        covered = {tuple(c) for p in paths for c in p}
        assert covered >= {tuple(x) for x in np.argwhere(mask).tolist()}
        assert all(max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1 for p in paths for a, b in zip(p, p[1:]))



# ---------- Search component: panel data comes from the simulation ----------

def test_panel_state_is_derived_from_the_model(sim):
    from ui.terrain_view import panel_state, team_rows
    km = sim.cfg.cell_m / 1000
    cell = (27, 22)
    ps = panel_state(sim, "hiker", 3, selected_cell=cell)
    reach = sim.scenario.terrain.reachable.sum() * km ** 2
    pr = ps["prob"]
    assert pr["reach"] == pytest.approx(reach)
    assert pr["a50"] + pr["a30"] + pr["a20"] == pytest.approx(reach, abs=0.02)
    assert pr["a50"] == pytest.approx(containment_area_km2(sim.agent.belief.p, 0.5, km))
    assert ps["coverage"]["pos"] == pytest.approx(sim.agent.belief.pos_cum)
    rows = team_rows(sim)
    assert len(rows) == len(sim.agent.pos) == len(ps["team_rows"])
    assigned = [r for r in rows if r["state"] == "assigned"]
    if assigned:
        assert ps["next"] == min(assigned, key=lambda r: r["eta"])
    seg = segment_probs(sim.agent.belief.p)
    assert ps["selected"]["ref"] == ref(*segment_of(cell))
    assert ps["selected"]["p"] == pytest.approx(seg[segment_of(cell)])
    assert ps["elapsed"] <= ps["t_max"] and ps["profile"] == "hiker" and ps["teams"] == 3


def test_search_component_actions_present():
    html = (ROOT / "ui" / "terrain3d" / "index.html").read_text(encoding="utf-8")
    for action in ("toggle_play", "advance", "restart", "select", "set_profile", "set_teams", "mark_lkp", "reset_lkp"):
        assert f'"{action}"' in html
