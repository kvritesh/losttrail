"""Plotly figures for the dashboard. Pure functions of simulation objects / result tables."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from losttrail.belief import containment_map
from losttrail.terrain import VEG_NAMES

from .theme import C, MONO, NAMES, STRATEGY_COLORS, TEAM_COLORS, base_layout

# Inferno stops with an alpha ramp: low probability fades into the terrain, high probability glows.
BELIEF_SCALE = [[0.0, "rgba(20,11,52,0.0)"], [0.15, "rgba(40,11,84,0.10)"], [0.35, "rgba(120,28,109,0.38)"],
                [0.55, "rgba(197,58,83,0.65)"], [0.75, "rgba(244,120,25,0.82)"], [1.0, "rgba(252,255,164,0.95)"]]
GAMMA = 0.6
TERRAIN_SCALE = [[0, "#0B1310"], [0.35, "#1C2A22"], [0.7, "#3F5546"], [1, "#9BB09E"]]
DIM_SCALE = [[0, "#07090C"], [0.5, "#141A22"], [1, "#2E3846"]]


def hillshade(elev, cell_m, azimuth=315.0, altitude=45.0):
    dy, dx = np.gradient(elev, cell_m)
    slope = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    az, alt = np.radians(azimuth), np.radians(altitude)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    return np.clip(hs, 0, 1)


def _mask(m):
    return np.where(m, 1.0, np.nan)


def _layer(mask, color, opacity=1.0, name=None):
    return go.Heatmap(z=_mask(mask), colorscale=[[0, color], [1, color]], showscale=False, opacity=opacity,
                      hoverinfo="skip", name=name)


def mission_map(sim, layer="belief", reveal=False, height=640, show_colorbar=True, show_paths=True):
    """One operational map: terrain hillshade, optional belief overlay, contours, teams and intentions."""
    sc = sim.scenario
    t = sc.terrain
    hs = hillshade(t.elevation, t.cfg.cell_m)
    relief = 0.7 * hs + 0.3 * (t.elevation / t.elevation.max())
    fig = go.Figure()
    terrain_hover = np.dstack([t.elevation, t.slope_deg, np.array(VEG_NAMES, dtype=object)[t.veg]])
    fig.add_trace(go.Heatmap(z=relief, colorscale=DIM_SCALE if layer == "belief" else TERRAIN_SCALE, showscale=False,
                             zsmooth="best", customdata=terrain_hover,
                             hovertemplate="cell %{y},%{x}<br>elevation %{customdata[0]:.0f} m<br>"
                                           "slope %{customdata[1]:.0f}°<br>%{customdata[2]}<extra></extra>"))
    if layer == "terrain":
        fig.add_trace(_layer(t.veg == 2, "#0A2A16", 0.45))
    fig.add_trace(_layer(~t.passable, "#020304", 0.92, "cliff"))
    fig.add_trace(_layer(t.river, C["water"], 0.85, "river"))
    fig.add_trace(_layer(t.trail, C["trail"], 0.9 if layer == "terrain" else 0.55, "trail"))

    if layer == "terrain":
        searched = np.zeros_like(t.passable)
        for s in sim.trace:
            searched[s["r"], s["c"]] = True
        fig.add_trace(_layer(searched, "#FFFFFF", 0.16, "searched"))
    else:
        p = sim.agent.belief.p
        pmax = float(p.max())
        # Power-scaled colour (gamma 0.6): concentrations stand out, low probability fades into the terrain.
        z = np.where(p > 0, (p / pmax) ** GAMMA, np.nan)
        ticks = [0.25, 0.5, 0.75, 1.0]
        hover = np.dstack([p * 100, t.pd, np.array(VEG_NAMES, dtype=object)[t.veg]])
        fig.add_trace(go.Heatmap(
            z=z, zmin=0, zmax=1, colorscale=BELIEF_SCALE, showscale=show_colorbar,
            customdata=hover, hovertemplate="cell %{y},%{x}<br>P = %{customdata[0]:.3f} %<br>"
                                            "pd = %{customdata[1]:.2f} (%{customdata[2]})<extra></extra>",
            colorbar=dict(title=dict(text="P(person) per cell", side="right", font=dict(size=11, color=C["muted"])),
                          thickness=10, len=0.55, x=1.0, xpad=6, outlinewidth=0,
                          tickfont=dict(family=MONO, size=10, color=C["muted"]), tickvals=ticks,
                          ticktext=[f"{pmax * v ** (1 / GAMMA) * 100:.3f} %" for v in ticks])))
        fig.add_trace(go.Contour(
            z=containment_map(p), contours=dict(start=0.5, end=0.9, size=0.4, coloring="lines", showlabels=False),
            line=dict(color="rgba(230,237,243,0.7)", width=1.3, dash="dot", smoothing=1.0), showscale=False,
            hoverinfo="skip"))

    # mission geometry
    fig.add_trace(go.Scatter(x=[t.lkp[1]], y=[t.lkp[0]], mode="markers", hovertemplate="Last known point<extra></extra>",
                             marker=dict(size=17, symbol="star", color="#FDE68A", line=dict(color="#0A0E13", width=1.5))))
    fig.add_trace(go.Scatter(x=[t.base[1]], y=[t.base[0]], mode="markers", hovertemplate="Base camp<extra></extra>",
                             marker=dict(size=13, symbol="square", color="#F8FAFC", line=dict(color="#0A0E13", width=1.5))))
    if show_paths:
        for i, path in enumerate(sim.team_paths()):
            fig.add_trace(go.Scatter(x=[q[1] for q in path], y=[q[0] for q in path], mode="lines", hoverinfo="skip",
                                     line=dict(color=TEAM_COLORS[i], width=2), opacity=0.55))
    for i, (pos, target) in enumerate(zip(sim.agent.pos, sim.agent.targets)):
        if target is not None and sim.agent.paths[i]:
            fig.add_trace(go.Scatter(x=[pos[1], target[1]], y=[pos[0], target[0]], mode="lines+markers",
                                     hovertemplate=f"Team {i + 1} heading to cell {target[0]},{target[1]}<extra></extra>",
                                     line=dict(color=TEAM_COLORS[i], width=1.6, dash="dash"),
                                     marker=dict(size=[0, 15], symbol="circle-open", color=TEAM_COLORS[i],
                                                 line=dict(width=2.2))))
    fig.add_trace(go.Scatter(
        x=[q[1] for q in sim.agent.pos], y=[q[0] for q in sim.agent.pos], mode="markers+text",
        text=[str(i + 1) for i in range(len(sim.agent.pos))], textfont=dict(color="#0A0E13", size=11, family="Inter"),
        hovertemplate=[f"Team {i + 1} at cell {q[0]},{q[1]}<extra></extra>" for i, q in enumerate(sim.agent.pos)],
        marker=dict(size=21, color=TEAM_COLORS[:len(sim.agent.pos)], line=dict(color="#0A0E13", width=1.5))))
    if reveal:
        p_ = sc.person
        fig.add_trace(go.Scatter(x=[p_[1]], y=[p_[0]], mode="markers+text", text=["person"], textposition="top center",
                                 textfont=dict(color=C["red"], size=11), hovertemplate="Missing person (truth)<extra></extra>",
                                 marker=dict(size=15, symbol="x", color=C["red"], line=dict(color="#0A0E13", width=1))))

    n = t.size
    base_layout(fig, height, legend=False, margin=dict(l=0, r=0, t=0, b=0))
    fig.update_xaxes(visible=False, range=[-0.5, n - 0.5], constrain="domain", showgrid=False)
    fig.update_yaxes(visible=False, range=[n - 0.5, -0.5], scaleanchor="x", showgrid=False)
    fig.update_layout(plot_bgcolor=C["bg"], hovermode="closest")
    return fig


def mission_timeline(sims, height=230, title=None):
    """POS over mission time for one or more (label, sim, color) entries; marks detections and the clock."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    single = len(sims) == 1
    for label, sim, color in sims:
        xs = [s["t"] / 60 for s in sim.trace]
        fig.add_trace(go.Scatter(x=xs, y=[s["pos_cum"] * 100 for s in sim.trace], name=f"{label} — POS",
                                 mode="lines", line=dict(color=color, width=2.2, shape="hv"),
                                 fill="tozeroy" if single else None, fillcolor="rgba(245,165,36,0.10)",
                                 hovertemplate="%{x:.2f} h · POS %{y:.1f} %<extra>" + label + "</extra>"), secondary_y=False)
        if single:
            fig.add_trace(go.Scatter(x=xs, y=[s["entropy"] for s in sim.trace], name="Belief entropy (bits)",
                                     mode="lines", line=dict(color=C["slate"], width=1.3, dash="dot"),
                                     hovertemplate="%{x:.2f} h · H %{y:.2f} bits<extra></extra>"), secondary_y=True)
        if sim.outcome == "FOUND":
            fig.add_trace(go.Scatter(x=[sim.found_time / 60], y=[sim.agent.belief.pos_cum * 100], mode="markers",
                                     name=f"{label} — found", showlegend=False,
                                     marker=dict(size=13, symbol="star", color=C["green"],
                                                                          line=dict(color="#0A0E13", width=1)),
                                     hovertemplate="found at %{x:.2f} h<extra>" + label + "</extra>"), secondary_y=False)
    t_max = sims[0][1].cfg.t_max / 60
    base_layout(fig, height, title=title, margin=dict(l=8, r=8, t=30, b=8))
    fig.update_layout(legend=dict(y=1.0, yanchor="bottom", x=1, xanchor="right"))
    if title:
        fig.update_layout(title=dict(y=0.98, yanchor="top"))
    fig.update_xaxes(title_text="mission time (h)", range=[0, t_max], dtick=1)
    fig.update_yaxes(title_text="POS (%)", secondary_y=False, rangemode="tozero")
    fig.update_yaxes(title_text="entropy (bits)", secondary_y=True, showgrid=False, visible=single, tickformat=".3f", nticks=4)
    return fig


def detection_curves(df, height=360):
    grid = np.linspace(0, 480, 241)
    fig = go.Figure()
    for k in NAMES:
        d = df[df.strategy == k]
        times = d[d.found].time_min.values
        fig.add_trace(go.Scatter(x=grid / 60, y=[(times <= g).sum() / len(d) * 100 for g in grid], name=NAMES[k],
                                 line=dict(color=STRATEGY_COLORS[k], width=2.6 if k == "bayesian" else 1.8, shape="hv"),
                                 hovertemplate="%{x:.1f} h · %{y:.1f} % found<extra>" + NAMES[k] + "</extra>"))
    base_layout(fig, height)
    fig.update_xaxes(title_text="mission time (h)", dtick=1)
    fig.update_yaxes(title_text="missing person found (%)", rangemode="tozero")
    return fig


def forest_plot(summary, height=300):
    """Paired success-rate differences (Bayesian minus baseline) with bootstrap 95 % CIs."""
    rows = []
    for e, name in (("A", "model correct"), ("B", "model mismatch")):
        for t in summary[e]["tests"]:
            rows.append((f"vs {NAMES[t['b']]} · {name}", t))
    rows = rows[::-1]
    y = [r[0] for r in rows]
    x = [r[1]["success_diff"] * 100 for r in rows]
    lo = [x_ - r[1]["success_diff_ci"][0] * 100 for x_, r in zip(x, rows)]
    hi = [r[1]["success_diff_ci"][1] * 100 - x_ for x_, r in zip(x, rows)]
    fig = go.Figure(go.Scatter(
        x=x, y=y, mode="markers", marker=dict(size=11, color=C["accent"], symbol="diamond"),
        error_x=dict(type="data", array=hi, arrayminus=lo, color=C["accent"], thickness=2, width=6),
        customdata=[[r[1]["success_diff_ci"][0] * 100, r[1]["success_diff_ci"][1] * 100, r[1]["mcnemar_p"]] for r in rows],
        hovertemplate="%{x:+.1f} pp (95 % CI %{customdata[0]:+.1f} to %{customdata[1]:+.1f})<br>"
                      "McNemar p = %{customdata[2]:.2g}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=C["slate"], width=1, dash="dot"))
    base_layout(fig, height, legend=False, margin=dict(l=8, r=8, t=10, b=8))
    fig.update_xaxes(title_text="gain in success rate (percentage points)", rangemode="tozero")
    fig.update_yaxes(tickfont=dict(size=12, color=C["text"]))
    return fig


ABL_LABELS = {"no_travel_cost": "Ignore travel time (go to most probable cell)",
              "prob_only_shortlist": "Shortlist by P·pd only (no Dijkstra field)",
              "exclusive_coordination": "Exclusive instead of discounted coordination",
              "distance_only_prior": "Distance-only prior (no terrain affinity)",
              "naive_detection": "Naive detection (assume pd = 1)"}


def ablation_chart(summary, height=300):
    tests = sorted(summary["ablation"]["tests"], key=lambda t: t["success_diff"])
    y = [ABL_LABELS[t["b"]] for t in tests]
    x = [t["success_diff"] * 100 for t in tests]
    sig = [t["success_diff_ci"][0] > 0 for t in tests]
    fig = go.Figure(go.Bar(
        x=x, y=y, orientation="h", marker=dict(color=[C["accent"] if s else "#3A4757" for s in sig]),
        error_x=dict(type="data", array=[t["success_diff_ci"][1] * 100 - v for t, v in zip(tests, x)],
                     arrayminus=[v - t["success_diff_ci"][0] * 100 for t, v in zip(tests, x)],
                     color=C["text"], thickness=1.4, width=5),
        customdata=[[t["success_diff_ci"][0] * 100, t["success_diff_ci"][1] * 100, t["mcnemar_p"]] for t in tests],
        hovertemplate="removing it costs %{x:+.1f} pp<br>95 % CI %{customdata[0]:+.1f} to %{customdata[1]:+.1f}"
                      "<br>McNemar p = %{customdata[2]:.2g}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=C["slate"], width=1))
    base_layout(fig, height, legend=False, margin=dict(l=8, r=8, t=10, b=8))
    fig.update_xaxes(title_text="drop in success rate when removed (pp, 95 % CI)")
    fig.update_yaxes(tickfont=dict(size=12, color=C["text"]))
    return fig


FACTORS = {"teams": "search teams", "budget_h": "time budget (h)", "mismatch": "model mismatch"}


def sensitivity_chart(sens, height=330):
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=[FACTORS[f] for f in FACTORS])
    for col, f in enumerate(FACTORS, start=1):
        d = sens[sens.factor == f]
        for k in NAMES:
            g = d[d.variant == k].groupby("level").found.agg(["mean", "count"])
            fig.add_trace(go.Scatter(x=g.index, y=g["mean"] * 100, mode="lines+markers", name=NAMES[k],
                                     legendgroup=k, showlegend=col == 1,
                                     line=dict(color=STRATEGY_COLORS[k], width=2.4 if k == "bayesian" else 1.6),
                                     marker=dict(size=7), customdata=g["count"],
                                     hovertemplate="%{x}: %{y:.0f} % found (n = %{customdata})<extra>" + NAMES[k] + "</extra>"),
                          row=1, col=col)
    base_layout(fig, height, margin=dict(l=8, r=8, t=70, b=8))
    fig.update_layout(legend=dict(y=1.22, yanchor="bottom", x=0))
    fig.update_yaxes(title_text="found (%)", row=1, col=1, rangemode="tozero")
    for a in fig.layout.annotations:
        a.font = dict(size=12, color=C["text"])
    return fig


def profile_chart(summary, height=280):
    bp = summary["A"]["by_profile"]
    profs = ["child", "hiker", "elderly"]
    fig = go.Figure()
    for k in NAMES:
        fig.add_trace(go.Bar(x=[p.title() for p in profs], y=[bp[k][p] * 100 for p in profs], name=NAMES[k],
                             marker_color=STRATEGY_COLORS[k],
                             hovertemplate="%{x}: %{y:.0f} % found<extra>" + NAMES[k] + "</extra>"))
    base_layout(fig, height)
    fig.update_layout(barmode="group", bargap=0.25)
    fig.update_yaxes(title_text="found (%)")
    return fig
