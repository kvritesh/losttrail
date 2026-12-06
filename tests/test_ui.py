"""Tests for dashboard helpers: formatting, containment areas, verdicts and figure/component construction."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from losttrail.belief import containment_area_km2, containment_map
from losttrail.simulation import Simulation, make_scenario
from ui import components as ui
from ui import figures as figs

RESULTS = Path(__file__).resolve().parent.parent / "results"


def test_formatting():
    assert ui.fmt_prob(0.00126) == "0.13 %"
    assert ui.fmt_prob(0.25) == "25 %"
    assert ui.fmt_rate(6.36e-4) == "3.82 %/h"  # per minute -> percent per hour
    assert ui.fmt_minutes(45) == "45 min"
    assert ui.fmt_minutes(101) == "1 h 41 min"


def test_containment_uniform_and_peaked():
    p = np.full((10, 10), 0.01)
    assert containment_area_km2(p, 0.5, 0.1) == pytest.approx(50 * 0.01)
    assert containment_area_km2(p, 0.9, 0.1) == pytest.approx(90 * 0.01)
    q = np.zeros((10, 10))
    q[0, 0], q[0, 1] = 0.6, 0.4
    assert containment_area_km2(q, 0.5, 0.1) == pytest.approx(0.01)
    cm = containment_map(q)
    assert cm[0, 0] == pytest.approx(0.6) and cm[0, 1] == pytest.approx(1.0)


@pytest.fixture(scope="module")
def sims():
    sc = make_scenario(18, "hiker")
    a = Simulation(sc, "bayesian").run_until(60)
    b = Simulation(sc, "lawnmower").run_until(60)
    return a, b


def test_components_render(sims):
    a, b = sims
    for html in (ui.mission_card(a), ui.kpi_grid(a), ui.inspector(a), ui.team_roster(a), ui.compact_stats(a),
                 ui.inspector(b), ui.header(18, "hiker", 3, 480, 0.0)):
        assert isinstance(html, str) and html.startswith("<")
        assert "\n    " not in html  # no indentation that Markdown could turn into a code block
    assert "%/h" in ui.inspector(a)
    assert "Fixed pattern" in ui.inspector(b)


def test_verdict_is_factual():
    sc = make_scenario(18, "hiker")
    a = Simulation(sc, "bayesian").run()
    b = Simulation(sc, "lawnmower").run()
    head, _ = ui.verdict(a, b)
    if a.outcome == "FOUND" and b.outcome != "FOUND":
        assert head.startswith("Bayesian agent found the person")
    elif a.outcome != "FOUND" and b.outcome != "FOUND":
        assert head.startswith("Neither")


def test_mission_map_layers(sims):
    a, _ = sims
    for layer in ("belief", "terrain"):
        fig = figs.mission_map(a, layer, reveal=True)
        assert len(fig.data) > 8
        assert fig.layout.yaxis.scaleanchor == "x"
    belief = figs.mission_map(a, "belief")
    heat = [t for t in belief.data if t.type == "heatmap" and t.showscale]
    assert heat and np.nanmax(heat[0].z) == pytest.approx(1.0)  # power-scaled belief tops out at 1


@pytest.mark.skipif(not (RESULTS / "summary.json").exists(), reason="no experiment results")
def test_experiment_figures_use_saved_results():
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    forest = figs.forest_plot(summary)
    assert list(forest.data[0].x) == pytest.approx(
        [t["success_diff"] * 100 for e in ("B", "A") for t in summary[e]["tests"][::-1]])
    abl = figs.ablation_chart(summary)
    assert len(abl.data[0].y) == len(summary["ablation"]["tests"])
    figs.sensitivity_chart(pd.read_csv(RESULTS / "sensitivity.csv"))
    figs.detection_curves(pd.read_csv(RESULTS / "experiment_A.csv"))
    figs.profile_chart(summary)
