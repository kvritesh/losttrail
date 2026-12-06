"""Plotly figures. Pure functions of simulation objects and saved results — no Streamlit calls."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from losttrail.regions import SEG, bearing_from, classify, ref, segment_probs

from .theme import C, NAMES, STRATEGY_COLORS, base_layout

HIGH_FILL, MEDIUM_FILL = "rgba(194,65,12,0.42)", "rgba(232,162,58,0.32)"
DETAIL_SCALE = [[0, "rgba(255,255,255,0)"], [0.2, "rgba(254,217,118,0.35)"], [0.45, "rgba(253,141,60,0.55)"],
                [0.7, "rgba(227,26,28,0.65)"], [1, "rgba(128,0,38,0.78)"]]


def hillshade(elev, cell_m, azimuth=315.0, altitude=45.0):
    dy, dx = np.gradient(elev, cell_m)
    slope = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    az, alt = np.radians(azimuth), np.radians(altitude)
    return np.clip(np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect), 0, 1)


def _mask_layer(mask, color, opacity=1.0):
    return go.Heatmap(z=np.where(mask, 1.0, np.nan), colorscale=[[0, color], [1, color]], showscale=False,
                      opacity=opacity, hoverinfo="skip")


def searched_mask(sim):
    m = np.zeros_like(sim.scenario.terrain.passable)
    for s in sim.trace:
        m[s["r"], s["c"]] = True
    return m


def segment_table(sim):
    """Per-segment numbers used by the map hover, the side panel and tests."""
    t = sim.scenario.terrain
    km = t.cfg.cell_m / 1000
    p = sim.agent.belief.p
    seg_p, seg_p0 = segment_probs(p), segment_probs(sim.prior)
    cls = classify(seg_p)
    searched = segment_probs(searched_mask(sim).astype(float)) / SEG ** 2
    forest = segment_probs((t.veg > 0).astype(float)) / SEG ** 2
    n = seg_p.shape[0]
    rows = []
    for r in range(n):
        for c in range(n):
            center = (r * SEG + SEG // 2, c * SEG + SEG // 2)
            dist, direction = bearing_from(t.lkp, center, km)
            rows.append({"r": r, "c": c, "ref": ref(r, c), "p": float(seg_p[r, c]), "p0": float(seg_p0[r, c]),
                         "cls": int(cls[r, c]), "searched": float(searched[r, c]), "forest": float(forest[r, c]),
                         "dist_km": dist, "dir": direction})
    return rows


def _pct(p):
    return f"{p * 100:.0f}%" if p >= 0.01 else f"{p * 100:.1f}%"


def search_map(sim, style="priority", selected=None, reveal=False, show_teams=True, height=640):
    t = sim.scenario.terrain
    n = t.size
    fig = go.Figure()
    # --- geography: vegetation tint, relief shading, contours, water, trails, cliffs
    veg = np.where(t.veg == 1, 1.0, np.where(t.veg == 2, 2.0, np.nan))
    fig.add_trace(go.Heatmap(z=veg, zmin=1, zmax=2, showscale=False, hoverinfo="skip",
                             colorscale=[[0, "rgba(127,163,107,0.13)"], [1, "rgba(86,128,72,0.24)"]]))
    shade = 1 - hillshade(t.elevation, t.cfg.cell_m)
    fig.add_trace(go.Heatmap(z=shade, zsmooth="best", showscale=False, hoverinfo="skip",
                             colorscale=[[0, "rgba(70,55,35,0)"], [1, "rgba(70,55,35,0.26)"]]))
    lo, hi = float(t.elevation.min()), float(t.elevation.max())
    for size, width, alpha in ((50, 0.6, 0.30), (200, 1.1, 0.45)):
        col = f"rgba(138,90,43,{alpha})"
        fig.add_trace(go.Contour(z=t.elevation, contours=dict(start=np.ceil(lo / size) * size, end=hi, size=size,
                                                              coloring="lines"),
                                 colorscale=[[0, col], [1, col]], line=dict(width=width, smoothing=1.1),
                                 showscale=False, hoverinfo="skip"))
    fig.add_trace(_mask_layer(t.river, C["water"], 0.9))
    fig.add_trace(_mask_layer(t.trail, C["trail"], 0.75))
    fig.add_trace(_mask_layer(~t.passable, C["cliff"], 0.42))
    fig.add_trace(_mask_layer(searched_mask(sim), C["navy"], 0.22))

    # --- probability
    rows = segment_table(sim)
    centers = [c * SEG + SEG // 2 for c in range(n // SEG)]
    if style == "priority":
        cls = np.array([r["cls"] for r in rows]).reshape(n // SEG, n // SEG)
        fig.add_trace(go.Heatmap(z=cls, x=centers, y=centers, zmin=0, zmax=2, showscale=False, hoverinfo="skip",
                                 colorscale=[[0, "rgba(0,0,0,0)"], [0.33, "rgba(0,0,0,0)"], [0.34, MEDIUM_FILL],
                                             [0.66, MEDIUM_FILL], [0.67, HIGH_FILL], [1, HIGH_FILL]]))
    else:
        p = sim.agent.belief.p
        fig.add_trace(go.Heatmap(z=(p / p.max()) ** 0.6, zmin=0, zmax=1, colorscale=DETAIL_SCALE, showscale=False,
                                 hoverinfo="skip"))
    labels = [_pct(r["p"]) if r["cls"] >= 1 else "" for r in rows]
    hover = [f"<b>Square {r['ref']}</b> · {_pct(r['p'])} chance<br>"
             f"{['Low', 'Medium', 'High'][r['cls']]} priority · {r['dist_km']:.1f} km {r['dir']} of last seen<br>"
             f"was {_pct(r['p0'])} at the start · {r['searched'] * 100:.0f}% of the square searched"
             for r in rows]
    fig.add_trace(go.Scatter(
        x=[r["c"] * SEG + SEG // 2 for r in rows], y=[r["r"] * SEG + SEG // 2 for r in rows], mode="markers+text",
        text=labels, textfont=dict(size=11, color=C["ink"], family="IBM Plex Sans"),
        marker=dict(size=34, symbol="square", color="rgba(0,0,0,0)"), customdata=[[r["r"], r["c"]] for r in rows],
        hovertext=hover, hoverinfo="text", name="squares"))

    # --- selection, last known point, teams, truth
    if selected is not None:
        r0, c0 = selected
        fig.add_shape(type="rect", x0=c0 * SEG - 0.5, x1=c0 * SEG + SEG - 0.5, y0=r0 * SEG - 0.5, y1=r0 * SEG + SEG - 0.5,
                      line=dict(color=C["ink"], width=2.5))
    if show_teams:
        for i, (pos, target) in enumerate(zip(sim.agent.pos, sim.agent.targets)):
            if target is not None and sim.agent.paths[i]:
                fig.add_trace(go.Scatter(x=[pos[1], target[1]], y=[pos[0], target[0]], mode="lines", hoverinfo="skip",
                                         line=dict(color=C["navy"], width=1.6, dash="dot")))
        fig.add_trace(go.Scatter(
            x=[q[1] for q in sim.agent.pos], y=[q[0] for q in sim.agent.pos], mode="markers+text",
            text=[str(i + 1) for i in range(len(sim.agent.pos))], textfont=dict(color="#FFFFFF", size=10),
            marker=dict(size=17, color=C["navy"], line=dict(color="#FFFFFF", width=1.5)), hoverinfo="text",
            hovertext=[f"Team {i + 1}" for i in range(len(sim.agent.pos))]))
    fig.add_trace(go.Scatter(x=[t.lkp[1]], y=[t.lkp[0]], mode="markers+text", text=["Last seen"],
                             textposition="top center", textfont=dict(size=12, color=C["ink"], family="IBM Plex Sans"),
                             marker=dict(size=14, symbol="diamond", color=C["ink"], line=dict(color="#FFFFFF", width=2)),
                             hoverinfo="text", hovertext=["Last known location"]))
    if sim.outcome == "FOUND":
        f = (sim.trace[-1]["r"], sim.trace[-1]["c"])
        fig.add_trace(go.Scatter(x=[f[1]], y=[f[0]], mode="markers+text", text=["Found here"],
                                 textposition="bottom center", textfont=dict(size=12, color=C["green"]),
                                 marker=dict(size=18, symbol="circle", color=C["green"], line=dict(color="#FFFFFF", width=2.5)),
                                 hoverinfo="text", hovertext=["Where the team found the person"]))
    if reveal:
        p_ = sim.scenario.person
        fig.add_trace(go.Scatter(x=[p_[1]], y=[p_[0]], mode="markers+text", text=["Person (demo)"],
                                 textposition="bottom center", textfont=dict(size=11, color=C["red"]),
                                 marker=dict(size=13, symbol="x", color=C["red"], line=dict(color="#FFFFFF", width=1)),
                                 hoverinfo="text", hovertext=["True location — never shown to the agent"]))

    base_layout(fig, height, legend=False, margin=dict(l=26, r=6, t=26, b=6))
    grid = dict(showgrid=False, ticks="", zeroline=False, minor=dict(tickvals=[k * SEG - 0.5 for k in range(1, n // SEG)],
                                                                    showgrid=True, gridcolor="rgba(29,35,43,0.13)"))
    fig.update_xaxes(range=[-0.5, n - 0.5], tickvals=centers, ticktext=[chr(65 + k) for k in range(n // SEG)],
                     side="top", constrain="domain", fixedrange=True, **grid)
    fig.update_yaxes(range=[n - 0.5, -0.5], tickvals=centers, ticktext=[str(k + 1) for k in range(n // SEG)],
                     scaleanchor="x", fixedrange=True, **grid)
    fig.update_layout(plot_bgcolor="#F7F3EA", hovermode="closest", dragmode=False, clickmode="event+select")
    return fig


# ------------------------------------------------------------------ evidence charts

def pos_timeline(sims, height=240):
    fig = go.Figure()
    for label, sim, color in sims:
        fig.add_trace(go.Scatter(x=[s["t"] / 60 for s in sim.trace], y=[s["pos_cum"] * 100 for s in sim.trace],
                                 name=label, mode="lines", line=dict(color=color, width=2.2, shape="hv"),
                                 hovertemplate="%{x:.1f} h · %{y:.1f} %<extra>" + label + "</extra>"))
        if sim.outcome == "FOUND":
            fig.add_trace(go.Scatter(x=[sim.found_time / 60], y=[sim.agent.belief.pos_cum * 100], mode="markers",
                                     showlegend=False, marker=dict(size=11, symbol="star", color=C["green"]),
                                     hovertemplate="found at %{x:.1f} h<extra>" + label + "</extra>"))
    base_layout(fig, height)
    fig.update_xaxes(title_text="hours into the search", range=[0, sims[0][1].cfg.t_max / 60], dtick=1)
    fig.update_yaxes(title_text="chance found so far (%)", rangemode="tozero")
    return fig


def detection_curves(df, height=340):
    grid = np.linspace(0, 480, 241)
    fig = go.Figure()
    for k in NAMES:
        d = df[df.strategy == k]
        times = d[d.found].time_min.values
        fig.add_trace(go.Scatter(x=grid / 60, y=[(times <= g).sum() / len(d) * 100 for g in grid], name=NAMES[k],
                                 line=dict(color=STRATEGY_COLORS[k], width=2.6 if k == "bayesian" else 1.8, shape="hv"),
                                 hovertemplate="%{x:.1f} h · %{y:.1f} % found<extra>" + NAMES[k] + "</extra>"))
    base_layout(fig, height)
    fig.update_xaxes(title_text="hours into the search", dtick=1)
    fig.update_yaxes(title_text="people found (%)", rangemode="tozero")
    return fig


def _interval_chart(labels, diffs, cis, ps, height, xtitle):
    sig = [lo > 0 or hi < 0 for lo, hi in cis]
    fig = go.Figure(go.Bar(
        x=diffs, y=labels, orientation="h", marker=dict(color=[C["high"] if s else "#CFC8BA" for s in sig]),
        error_x=dict(type="data", array=[hi - d for d, (lo, hi) in zip(diffs, cis)],
                     arrayminus=[d - lo for d, (lo, hi) in zip(diffs, cis)], color=C["ink"], thickness=1.3, width=5),
        customdata=[[lo, hi, p] for (lo, hi), p in zip(cis, ps)],
        hovertemplate="%{x:+.1f} points<br>95 % CI %{customdata[0]:+.1f} to %{customdata[1]:+.1f}"
                      "<br>McNemar p = %{customdata[2]:.2g}<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=C["muted"], width=1))
    base_layout(fig, height, legend=False, margin=dict(l=8, r=8, t=10, b=8))
    fig.update_xaxes(title_text=xtitle)
    fig.update_yaxes(tickfont=dict(size=12, color=C["ink"]), autorange="reversed")
    return fig


def comparison_chart(summary, height=260):
    rows = [(f"vs {NAMES[t['b']]} · {cond}", t) for e, cond in (("A", "model right"), ("B", "model wrong"))
            for t in summary[e]["tests"]]
    return _interval_chart([r[0] for r in rows], [r[1]["success_diff"] * 100 for r in rows],
                           [(r[1]["success_diff_ci"][0] * 100, r[1]["success_diff_ci"][1] * 100) for r in rows],
                           [r[1]["mcnemar_p"] for r in rows], height, "extra people found per 100 searches")


ABL_LABELS = {"no_travel_cost": "Ignore walking time", "prob_only_shortlist": "No travel-time shortlist (Dijkstra)",
              "exclusive_coordination": "Simpler team coordination", "distance_only_prior": "Ignore terrain in the prior",
              "naive_detection": "Assume every search is perfect"}


def ablation_chart(summary, height=250):
    tests = sorted(summary["ablation"]["tests"], key=lambda t: -t["success_diff"])
    return _interval_chart([ABL_LABELS[t["b"]] for t in tests], [t["success_diff"] * 100 for t in tests],
                           [(t["success_diff_ci"][0] * 100, t["success_diff_ci"][1] * 100) for t in tests],
                           [t["mcnemar_p"] for t in tests], height, "fewer people found per 100 searches without it")


HIST_LABELS = {"history_10": "10 simulated records (true behaviour)", "history_50": "50 simulated records (true behaviour)",
               "history_200": "200 simulated records (true behaviour)",
               "misleading_50": "50 simulated records (wrong population)"}


def history_chart(hist, height=230):
    order = list(HIST_LABELS)
    tests = sorted([t for t in hist["tests"] if t["b"] in HIST_LABELS], key=lambda t: order.index(t["b"]))
    # each test is (model_only − variant); the variant's gain is the negative
    return _interval_chart([HIST_LABELS[t["b"]] for t in tests], [-t["success_diff"] * 100 for t in tests],
                           [(-t["success_diff_ci"][1] * 100, -t["success_diff_ci"][0] * 100) for t in tests],
                           [t["mcnemar_p"] for t in tests], height, "change in people found per 100 searches")


FACTORS = {"teams": "search teams", "budget_h": "hours available", "mismatch": "how wrong the model is"}


def sensitivity_chart(sens, height=300):
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=[FACTORS[f] for f in FACTORS])
    for col, f in enumerate(FACTORS, start=1):
        d = sens[sens.factor == f]
        for k in NAMES:
            g = d[d.variant == k].groupby("level").found.agg(["mean", "count"])
            fig.add_trace(go.Scatter(x=g.index, y=g["mean"] * 100, mode="lines+markers", name=NAMES[k], legendgroup=k,
                                     showlegend=col == 1, marker=dict(size=7), customdata=g["count"],
                                     line=dict(color=STRATEGY_COLORS[k], width=2.4 if k == "bayesian" else 1.6),
                                     hovertemplate="%{x}: %{y:.0f} % found (n = %{customdata})<extra>" + NAMES[k] + "</extra>"),
                          row=1, col=col)
    base_layout(fig, height, margin=dict(l=8, r=8, t=70, b=8))
    fig.update_layout(legend=dict(y=1.22, yanchor="bottom", x=0))
    fig.update_yaxes(title_text="people found (%)", row=1, col=1, rangemode="tozero")
    for a in fig.layout.annotations:
        a.font = dict(size=12, color=C["ink"])
    return fig


# ------------------------------------------------------------------ public records (context only)

def records_year_chart(summ, height=250):
    years = list(summ["per_year"])
    fig = go.Figure(go.Bar(x=years, y=list(summ["per_year"].values()), marker_color=C["navy"],
                           hovertemplate="%{x}: %{y} missions<extra></extra>"))
    base_layout(fig, height, legend=False, margin=dict(l=8, r=8, t=10, b=8))
    fig.update_xaxes(dtick=1, tickangle=0)
    fig.update_yaxes(title_text="missions per year")
    return fig


def records_activity_chart(summ, height=250):
    acts = list(summ["activities"])[::-1]
    vals = [summ["activities"][a]["outside"] * 100 for a in acts]
    ns = [summ["activities"][a]["n"] for a in acts]
    fig = go.Figure(go.Bar(x=vals, y=acts, orientation="h", marker_color=C["high"], customdata=ns,
                           text=[f"{v:.0f} %" for v in vals], textposition="outside",
                           hovertemplate="%{y}: %{x:.0f} % found outside the planned area (n = %{customdata})<extra></extra>"))
    base_layout(fig, height, legend=False, margin=dict(l=8, r=30, t=10, b=8))
    fig.update_xaxes(title_text="found outside the planned search area (%)", range=[0, max(vals) * 1.25])
    fig.update_yaxes(tickfont=dict(size=12, color=C["ink"]))
    return fig
