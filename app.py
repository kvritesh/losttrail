"""LostTrail command centre (Streamlit).  Run:  streamlit run app.py"""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from losttrail.config import PROFILES, SimConfig
from losttrail.simulation import Simulation, make_scenario

st.set_page_config(page_title="LostTrail Command Centre", page_icon="🧭", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 1.6rem; padding-bottom: 1rem;}
div[data-testid="stMetric"] {background:#161B22; border:1px solid #30363D; border-radius:10px; padding:10px 14px;}
div[data-testid="stMetricValue"] {font-size:1.45rem;}
</style>""", unsafe_allow_html=True)

RESULTS = Path(__file__).parent / "results"
AMBER, CYAN, TEAM_COLORS = "#F2A33A", "#38BDF8", ["#F2A33A", "#38BDF8", "#A78BFA", "#34D399"]
NAMES = {"bayesian": "Bayesian agent", "expanding_square": "Expanding square", "lawnmower": "Lawnmower sweep"}


# ---------------- figures ----------------

def _layout(fig, title):
    fig.update_layout(template="plotly_dark", title=dict(text=title, x=0.01, font=dict(size=15)),
                      margin=dict(l=5, r=5, t=40, b=5), height=470, paper_bgcolor="#0E1117",
                      plot_bgcolor="#0E1117", legend=dict(orientation="h", y=-0.02, font=dict(size=11)))
    fig.update_xaxes(visible=False, constrain="domain")
    fig.update_yaxes(visible=False, autorange="reversed", scaleanchor="x")
    return fig


def _cells(mask):
    rc = np.argwhere(mask)
    return rc[:, 1], rc[:, 0]


def _overlay(fig, sim, reveal, show_paths=True):
    t = sim.scenario.terrain
    if show_paths:
        for i, path in enumerate(sim.team_paths()):
            fig.add_trace(go.Scatter(x=[p[1] for p in path], y=[p[0] for p in path], mode="lines",
                                     line=dict(color=TEAM_COLORS[i], width=2), opacity=0.85,
                                     name=f"Team {i + 1}", showlegend=False))
    for i, p in enumerate(sim.agent.pos):
        fig.add_trace(go.Scatter(x=[p[1]], y=[p[0]], mode="markers", name=f"Team {i + 1}",
                                 marker=dict(size=13, color=TEAM_COLORS[i], line=dict(color="white", width=1.5))))
    targets = [tg for tg in sim.agent.targets if tg is not None]
    if targets:
        fig.add_trace(go.Scatter(x=[p[1] for p in targets], y=[p[0] for p in targets], mode="markers",
                                 name="Targets", marker=dict(size=16, symbol="circle-open", color="white",
                                                             line=dict(width=2))))
    fig.add_trace(go.Scatter(x=[t.lkp[1]], y=[t.lkp[0]], mode="markers", name="Last known point",
                             marker=dict(size=16, symbol="star", color="#FDE047")))
    fig.add_trace(go.Scatter(x=[t.base[1]], y=[t.base[0]], mode="markers", name="Base camp",
                             marker=dict(size=13, symbol="square", color="#F8FAFC")))
    if reveal:
        p = sim.scenario.person
        fig.add_trace(go.Scatter(x=[p[1]], y=[p[0]], mode="markers", name="Missing person (truth)",
                                 marker=dict(size=16, symbol="x", color="#EF4444", line=dict(width=1))))


def terrain_fig(sim, reveal):
    t = sim.scenario.terrain
    gy, gx = np.gradient(t.elevation)
    shade = np.clip(0.55 + 0.04 * (gx - gy), 0, 1) * 0.6 + 0.4 * (t.elevation / t.elevation.max())
    fig = go.Figure(go.Heatmap(z=shade, colorscale=[[0, "#0B1A12"], [0.5, "#2F4F3A"], [1, "#B7C9A8"]],
                               showscale=False, hoverinfo="skip"))
    veg_dense = np.where(t.veg == 2, 1.0, np.nan)
    fig.add_trace(go.Heatmap(z=veg_dense, colorscale=[[0, "#052e16"], [1, "#052e16"]], opacity=0.45,
                             showscale=False, hoverinfo="skip"))
    for mask, color, name, size in ((~t.passable, "#111111", "Cliff (impassable)", 7),
                                    (t.river, "#3B82F6", "River", 6), (t.trail, "#D6A35C", "Trail", 5)):
        x, y = _cells(mask)
        fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name=name, hoverinfo="skip",
                                 marker=dict(size=size, symbol="square", color=color)))
    searched = np.zeros_like(t.passable)
    for s in sim.trace:
        searched[s["r"], s["c"]] = True
    x, y = _cells(searched)
    fig.add_trace(go.Scatter(x=x, y=y, mode="markers", name="Searched", hoverinfo="skip",
                             marker=dict(size=7, symbol="square", color="rgba(242,163,58,0.28)")))
    _overlay(fig, sim, reveal)
    return _layout(fig, "Terrain & operations")


def belief_fig(sim, reveal, title="Belief map  P(person in cell)  — log scale"):
    p = sim.agent.belief.p
    z = np.log10(np.where(p > 0, p, np.nan))
    fig = go.Figure(go.Heatmap(z=z, colorscale="Inferno", zmin=-7, zmax=float(np.nanmax(z)),
                               colorbar=dict(title="log₁₀ P", thickness=12),
                               customdata=p, hovertemplate="row %{y}, col %{x}<br>P = %{customdata:.2e}<extra></extra>"))
    _overlay(fig, sim, reveal, show_paths=False)
    return _layout(fig, title)


def series_fig(sims, key, title, ytitle):
    fig = go.Figure()
    for label, sim, color in sims:
        fig.add_trace(go.Scatter(x=[s["t"] / 60 for s in sim.trace], y=[s[key] for s in sim.trace],
                                 mode="lines", name=label, line=dict(color=color, width=2)))
    fig.update_layout(template="plotly_dark", title=dict(text=title, x=0.01, font=dict(size=14)), height=260,
                      margin=dict(l=5, r=5, t=36, b=5), paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
                      xaxis_title="hours", yaxis_title=ytitle, legend=dict(orientation="h", y=1.15))
    return fig


def kpis(sim, cols):
    b, cfg = sim.agent.belief, sim.cfg
    status = {"FOUND": "🟢 FOUND", "TIME_EXHAUSTED": "🔴 TIME UP", "AREA_CLEARED": "🟡 AREA CLEARED",
              "NO_USEFUL_ACTION": "⚪ STOPPED", None: "🔵 SEARCHING"}[sim.outcome]
    shown_t = sim.found_time if sim.outcome == "FOUND" else min(sim.t, cfg.t_max)
    vals = [("Status", status), ("Mission time", f"{shown_t:.0f} / {cfg.t_max:.0f} min"),
            ("Cumulative POS", f"{b.pos_cum:.3f}"), ("Max cell P", f"{b.max_p:.4f}"),
            ("Entropy", f"{b.entropy:.2f} bits"), ("Searches", f"{len(sim.trace)}")]
    for col, (k, v) in zip(cols, vals):
        col.metric(k, v)


# ---------------- state ----------------

def get_sim(key, seed, profile, mismatch, strategy, cfg):
    sig = (seed, profile, mismatch, strategy, cfg)
    if st.session_state.get(key + "_sig") != sig:
        st.session_state[key] = Simulation(make_scenario(seed, profile, mismatch, cfg), strategy, cfg)
        st.session_state[key + "_sig"] = sig
    return st.session_state[key]


with st.sidebar:
    st.markdown("## 🧭 LostTrail")
    st.caption("Intelligent Bayesian search & rescue agent")
    seed = int(st.number_input("Scenario seed", 0, 99999, 18, step=1))
    profile = st.selectbox("Lost-person profile", list(PROFILES), index=1)
    strategy = st.selectbox("Strategy (Live tab)", list(NAMES), format_func=NAMES.get)
    n_teams = st.slider("Search teams", 1, 4, 3)
    t_max = st.slider("Time budget (hours)", 2, 12, 8) * 60.0
    mismatch = 0.3 if st.toggle("Model mismatch (+30 %)", False,
                                help="The person follows a different profile than the agent assumes.") else 0.0
    reveal = st.toggle("Reveal true location", False, help="The agent never sees this.")
    cfg = replace(SimConfig(), n_teams=n_teams, t_max=t_max)

st.markdown("### LostTrail Command Centre")
tab_live, tab_h2h, tab_exp, tab_how = st.tabs(["🛰️ Live mission", "⚔️ Head-to-head", "📊 Experiments", "🧠 How it works"])

# ---------------- live mission ----------------
with tab_live:
    sim = get_sim("live", seed, profile, mismatch, strategy, cfg)
    b1, b2, b3, b4, _ = st.columns([1, 1, 1, 1, 3])
    if b1.button("▶ Step", use_container_width=True):
        sim.step()
    if b2.button("⏩ +30 min", use_container_width=True):
        sim.run_until(sim.t + 30)
    if b3.button("⏭ Run to end", use_container_width=True):
        sim.run()
    if b4.button("↺ Reset", use_container_width=True):
        st.session_state.pop("live_sig", None)
        st.rerun()
    kpis(sim, st.columns(6))
    c1, c2 = st.columns(2)
    c1.plotly_chart(terrain_fig(sim, reveal), use_container_width=True, key="terrain")
    c2.plotly_chart(belief_fig(sim, reveal), use_container_width=True, key="belief")

    d1, d2 = st.columns([1.1, 1])
    with d1:
        st.markdown("##### Why this decision?")
        dec = sim.agent.last_decision
        if dec and "U" in dec[0]:
            df = pd.DataFrame(dec[:6])
            df["cell"] = df.cell.astype(str)
            df["team"] = df.team + 1
            df.insert(0, "chosen", ["✓"] + [""] * (len(df) - 1))
            st.dataframe(df[["chosen", "team", "cell", "P", "pd", "T", "gain", "U"]].style.format(
                {"P": "{:.2e}", "pd": "{:.2f}", "T": "{:.1f}", "gain": "{:.2e}", "U": "{:.2e}"}),
                hide_index=True, use_container_width=True)
            st.caption("U = Σ P(x)·pd(x) along the A* path ÷ travel minutes T. "
                       "The highest U is chosen, not the highest P.")
        elif dec:
            st.info(f"Baseline rule: {dec[0]['rule']} → cell {dec[0]['cell']}. The belief map is ignored.")
        else:
            st.caption("Press ▶ Step to see the first decision.")
    with d2:
        st.plotly_chart(series_fig([(NAMES[strategy], sim, AMBER)], "pos_cum", "Cumulative probability of success",
                                   "POS"), use_container_width=True, key="chart1")
        st.plotly_chart(series_fig([(NAMES[strategy], sim, CYAN)], "entropy", "Belief entropy", "bits"),
                        use_container_width=True, key="chart2")

# ---------------- head-to-head ----------------
with tab_h2h:
    rival = st.radio("Compare the Bayesian agent with", ["lawnmower", "expanding_square"],
                     format_func=NAMES.get, horizontal=True)
    sa = get_sim("h2h_a", seed, profile, mismatch, "bayesian", cfg)
    sb = get_sim("h2h_b", seed, profile, mismatch, rival, cfg)
    h1, h2, h3, _ = st.columns([1, 1, 1, 4])
    if h1.button("⏩ +30 min (both)", use_container_width=True):
        target = max(sa.t, sb.t) + 30
        sa.run_until(target)
        sb.run_until(target)
    if h2.button("⏭ Run both to end", use_container_width=True):
        sa.run()
        sb.run()
    if h3.button("↺ Reset both", use_container_width=True):
        st.session_state.pop("h2h_a_sig", None)
        st.session_state.pop("h2h_b_sig", None)
        st.rerun()
    l, r = st.columns(2)
    for col, s in ((l, sa), (r, sb)):
        with col:
            st.markdown(f"#### {NAMES[s.agent.name]}")
            kpis(s, st.columns(3) + st.columns(3))
            st.plotly_chart(belief_fig(s, reveal, "Belief map (log scale)"), use_container_width=True,
                            key="h2h_belief_" + s.agent.name)
    st.plotly_chart(series_fig([(NAMES["bayesian"], sa, AMBER), (NAMES[rival], sb, CYAN)], "pos_cum",
                               "Cumulative probability of success (same scenario, same luck)", "POS"),
                    use_container_width=True, key="chart4")

# ---------------- experiments ----------------
with tab_exp:
    if not (RESULTS / "summary.json").exists():
        st.warning("Run `python -m experiments.run_experiments` and `python -m experiments.analyse` first.")
    else:
        summary = json.loads((RESULTS / "summary.json").read_text())
        meta = json.loads((RESULTS / "run_meta.json").read_text())
        exp = st.radio("Experiment", ["A", "B"], horizontal=True,
                       format_func=lambda e: "A — agent model correct" if e == "A" else "B — model mismatch (+30 %)")
        s = summary[exp]
        cols = st.columns(3)
        for col, k in zip(cols, NAMES):
            col.metric(NAMES[k], f"{s[k]['success_rate']:.0%} found",
                       f"mean {s[k]['mean_time_min']:.0f} min · AUC {s[k]['auc']:.3f}", delta_color="off")
        df = pd.read_csv(RESULTS / f"experiment_{exp}.csv")
        grid = np.linspace(0, 480, 241)
        fig = go.Figure()
        for k, color in zip(NAMES, (AMBER, CYAN, "#94A3B8")):
            times = df[(df.strategy == k) & df.found].time_min.values
            n = (df.strategy == k).sum()
            fig.add_trace(go.Scatter(x=grid / 60, y=[(times <= g).sum() / n * 100 for g in grid],
                                     line=dict(color=color, width=2.5 if k == "bayesian" else 1.8, shape="hv"),
                                     name=NAMES[k]))
        fig.update_layout(template="plotly_dark", height=380, paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
                          title=f"Detection curve — {meta['n_scenarios']} paired scenarios",
                          xaxis_title="mission time (hours)", yaxis_title="found (%)",
                          margin=dict(l=5, r=5, t=40, b=5))
        st.plotly_chart(fig, use_container_width=True, key="chart5")
        st.markdown("##### Paired statistical tests (same terrain, person and detection luck)")
        st.dataframe(pd.DataFrame([{"Bayesian vs": NAMES[t["vs"]], "only Bayesian found": t["only_bayesian_found"],
                                    "only rival found": t[f"only_{t['vs']}_found"],
                                    "McNemar p": f"{t['mcnemar_p']:.2g}", "Wilcoxon p": f"{t['wilcoxon_p']:.2g}"}
                                   for t in s["tests"]]), hide_index=True, use_container_width=True)
        st.caption(f"Master seed {meta['master_seed']} · {meta['n_scenarios']} scenarios · "
                   f"{meta['config']['n_teams']} teams · {meta['config']['t_max'] / 60:.0f} h budget · "
                   f"generated {meta['timestamp']}")

# ---------------- how it works ----------------
with tab_how:
    a, b = st.columns(2)
    with a:
        st.markdown("""
#### PEAS
| | |
|---|---|
| **Performance** | P(find within budget), time to find, distance |
| **Environment** | 50×50 grid of 100 m cells, hidden stationary person |
| **Actuators** | move each team to a neighbouring cell (entering = searching) |
| **Sensors** | team GPS position, found / not found, terrain map |

Environment: partially observable · stochastic · sequential · static · discrete.
Agent type: **model-based, utility-based** (keeps a belief over the hidden state, maximises expected utility).

#### Agent loop
1. **Perceive** the search outcome of the cell a team entered
2. **Update** the belief with Bayes' rule
3. **Decide** the target with the highest expected detection per minute (A* travel time)
4. **Act**: move along the A* path, searching every cell
""")
    with b:
        st.markdown("#### Key equations")
        st.markdown("Prior (distance × terrain affinity × reachable)")
        st.latex(r"P_0(c)=\tfrac{1}{Z}\,\frac{f_{\mathrm{LogN}}(r_c)}{2\pi r_c}\,A(c)\,R(c)")
        st.markdown("Detection probability (Koopman)")
        st.latex(r"p_d(c)=1-e^{-W(c)\,L/A}")
        st.markdown("Bayesian update after an unsuccessful search of cell s")
        st.latex(r"P'(s)=\frac{P(s)(1-p_d)}{1-P(s)p_d},\qquad P'(c)=\frac{P(c)}{1-P(s)p_d}")
        st.markdown("Utility of a candidate path")
        st.latex(r"U=\frac{\sum_{x\in\text{path}}P(x)\,p_d(x)}{T_{A^*}(\text{path})}")
        st.markdown("Cumulative probability of success")
        st.latex(r"POS=1-\prod_k\bigl(1-P_k(s_k)\,p_d(s_k)\bigr)")
