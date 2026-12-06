"""LostTrail — Bayesian search & rescue planning console (Streamlit).   Run:  streamlit run app.py"""
import json
import math
import random
from dataclasses import replace
from pathlib import Path

import pandas as pd
import streamlit as st

from losttrail.config import PROFILES, SimConfig
from losttrail.simulation import Simulation, make_scenario
from ui import components as ui
from ui import figures as figs
from ui.theme import C, CSS, NAMES, PLOT_CONFIG, STRATEGY_COLORS

st.set_page_config(page_title="LostTrail · SAR planning console", page_icon="🧭", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)
RESULTS = Path(__file__).parent / "results"


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def chart(fig, key):
    st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG, key=key)


@st.cache_data(show_spinner=False)
def load_results():
    if not (RESULTS / "summary.json").exists():
        return None
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    meta = json.loads((RESULTS / "run_meta.json").read_text(encoding="utf-8"))
    dfs = {e: pd.read_csv(RESULTS / f"experiment_{e}.csv") for e in ("A", "B")}
    sens = pd.read_csv(RESULTS / "sensitivity.csv") if (RESULTS / "sensitivity.csv").exists() else None
    return summary, meta, dfs, sens


def get_sim(key, seed, profile, mismatch, strategy, cfg):
    sig = (seed, profile, mismatch, strategy, cfg)
    if st.session_state.get(key + "_sig") != sig:
        st.session_state[key] = Simulation(make_scenario(seed, profile, mismatch, cfg), strategy, cfg)
        st.session_state[key + "_sig"] = sig
        if key == "live":
            st.session_state.playing = False
    return st.session_state[key]


def _random_seed():
    st.session_state.seed = random.randint(0, 9999)


# ---------------------------------------------------------------- sidebar: mission setup
st.session_state.setdefault("seed", 18)
with st.sidebar:
    html(ui.section("Mission setup", "Scenario", "Every control rebuilds the same reproducible scenario for all tabs."))
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    seed = int(c1.number_input("Scenario seed", 0, 99999, step=1, key="seed"))
    c2.button("", icon=":material/casino:", on_click=_random_seed, help="Random scenario", use_container_width=True)
    profile = st.segmented_control("Lost-person profile", list(PROFILES), default="hiker", format_func=str.title,
                                   key="profile") or "hiker"
    n_teams = st.slider("Search teams", 1, 4, 3)
    hours = st.slider("Time budget (hours)", 2, 12, 8)
    mismatch = 0.3 if st.toggle("Model mismatch (+30 %)", help="The hidden person wanders 30 % further and cares "
                                "less about terrain than the agent assumes — a robustness test.") else 0.0
    reveal = st.toggle("Reveal true location", help="Shows the hidden person on the maps. The agent never sees it.")
    html(f'<div class="lt-note" style="margin-top:14px">The agent only receives search outcomes (found / not found). '
         f'Source: <a href="https://github.com/kvritesh/losttrail" style="color:{C["muted"]}">github.com/kvritesh/losttrail</a></div>')

cfg = replace(SimConfig(), n_teams=n_teams, t_max=hours * 60.0)
html(ui.header(seed, profile, n_teams, cfg.t_max, mismatch))
tab_live, tab_h2h, tab_exp, tab_how = st.tabs([":material/radar: Live mission", ":material/compare_arrows: Head-to-head",
                                               ":material/monitoring: Experiments", ":material/schema: How it works"])

MAP_LEGEND = [("Team (number) and path", C["accent"], "dot"), ("Current target", C["teal"], "ring"),
              ("Last known point", "#FDE68A", "star"), ("Base camp", "#F8FAFC", "sq"), ("Trail", C["trail"], "line"),
              ("River", C["water"], "sq"), ("Cliff (impassable)", "#2A3340", "sq")]

# ---------------------------------------------------------------- live mission
with tab_live:
    @st.fragment(run_every=0.5 if st.session_state.get("playing") else None)
    def live_console():
        b = st.columns([1.5, 1.35, 0.95, 0.85, 0.95, 1.05, 0.85], vertical_alignment="bottom")
        strategy = b[0].selectbox("Search strategy", list(NAMES), format_func=NAMES.get, key="strategy")
        layer = b[1].segmented_control("Map layer", ["belief", "terrain"], default="belief", key="layer",
                                       format_func={"belief": "Probability", "terrain": "Terrain"}.get) or "belief"
        sim = get_sim("live", seed, profile, mismatch, strategy, cfg)
        if st.session_state.get("playing"):
            sim.run_until(sim.t + 5)
            if sim.done:
                st.session_state.playing = False
                st.rerun()
        playing = st.session_state.get("playing", False)
        b = b[2:]
        if b[0].button("Pause" if playing else "Play", icon=":material/pause:" if playing else ":material/play_arrow:",
                       type="primary", use_container_width=True, disabled=sim.done,
                       help="Advance 5 mission-minutes every half second"):
            st.session_state.playing = not playing
            st.rerun()
        if b[1].button("Step", icon=":material/skip_next:", use_container_width=True, disabled=sim.done,
                       help="One team moves one cell"):
            sim.step()
        if b[2].button("+30 min", icon=":material/fast_forward:", use_container_width=True, disabled=sim.done):
            sim.run_until(sim.t + 30)
        if b[3].button("Run to end", icon=":material/last_page:", use_container_width=True, disabled=sim.done):
            sim.run()
        if b[4].button("Reset", icon=":material/restart_alt:", use_container_width=True):
            st.session_state.pop("live_sig", None)
            st.session_state.playing = False
            st.rerun()

        left, right = st.columns([1.62, 1], gap="large")
        with left:
            chart(figs.mission_map(sim, layer, reveal, height=575), "live_map")
            extra = [("50 % / 90 % containment", "#E6EDF3", "line")] if layer == "belief" else \
                [("Searched", "#4A525C", "sq"), ("Dense forest", "#1F4A2C", "sq")]
            if reveal:
                extra.append(("Missing person (truth)", C["red"], "dot"))
            html(ui.legend(MAP_LEGEND + extra))
            chart(figs.mission_timeline([(NAMES[strategy], sim, STRATEGY_COLORS[strategy])], height=230,
                                        title="Search progress"), "live_timeline")
        with right:
            html(ui.mission_card(sim))
            html(ui.kpi_grid(sim))
            html(ui.inspector(sim))
            html(ui.team_roster(sim))

    live_console()

# ---------------------------------------------------------------- head-to-head
with tab_h2h:
    h1, h2 = st.columns([1.2, 4.3], vertical_alignment="bottom")
    rival = h1.selectbox("Compare the Bayesian agent with", ["expanding_square", "lawnmower"], format_func=NAMES.get)
    sa = get_sim("h2h_a", seed, profile, mismatch, "bayesian", cfg)
    sb = get_sim("h2h_b", seed, profile, mismatch, rival, cfg)
    with h2:
        b = st.columns([1, 1.2, 1, 3])
        if b[0].button("+30 min", icon=":material/fast_forward:", use_container_width=True, key="h2h_30"):
            target = max(sa.t, sb.t) + 30
            sa.run_until(target)
            sb.run_until(target)
        if b[1].button("Run both to end", icon=":material/last_page:", type="primary", use_container_width=True):
            sa.run()
            sb.run()
        if b[2].button("Reset", icon=":material/restart_alt:", use_container_width=True, key="h2h_reset"):
            st.session_state.pop("h2h_a_sig", None)
            st.session_state.pop("h2h_b_sig", None)
            st.rerun()
    head, sub = ui.verdict(sa, sb)
    html(f'<div class="lt-verdict">{head}<div class="sub">{sub}</div></div>')
    l, r = st.columns(2, gap="large")
    for col, s, key in ((l, sa, "h2h_map_a"), (r, sb, "h2h_map_b")):
        with col:
            color = STRATEGY_COLORS[s.agent.name]
            html(f'<div class="lt-row" style="margin:4px 0 8px"><span style="font-size:1.05rem;font-weight:700;'
                 f'color:{color}">{NAMES[s.agent.name]}</span>{ui.status_pill(s.outcome)}</div>')
            html(ui.compact_stats(s))
            chart(figs.mission_map(s, "belief", reveal, height=470, show_colorbar=False), key)
    html(ui.legend(MAP_LEGEND + [("50 % / 90 % containment", "#E6EDF3", "line")]))
    chart(figs.mission_timeline([(NAMES["bayesian"], sa, C["accent"]), (NAMES[rival], sb, STRATEGY_COLORS[rival])],
                                height=260, title="Probability of success over time — same terrain, person and luck"),
          "h2h_timeline")

# ---------------------------------------------------------------- experiments
with tab_exp:
    data = load_results()
    if data is None:
        st.info("No results yet. Run `python -m experiments.run_experiments` then `python -m experiments.analyse`.")
    else:
        summary, meta, dfs, sens = data
        n = meta["n_scenarios"]
        html(ui.section("Held-out evaluation", f"{n} paired scenarios",
                        f"Every strategy searched the same {n} scenarios — same terrain, same hidden person and the same "
                        f"detection random numbers — with {meta['config']['n_teams']} teams and an "
                        f"{meta['config']['t_max'] / 60:.0f}-hour budget. Design choices were tuned on separate seeds "
                        f"(master seed {meta['dev_master_seed']}); these results use master seed {meta['eval_master_seed']}."))
        exp = st.segmented_control("Condition", ["A", "B"], default="A", key="exp",
                                   format_func={"A": "A · agent model correct", "B": "B · model mismatch +30 %"}.get) or "A"
        s = summary[exp]["strategies"]
        cols = st.columns(3)
        for col, k in zip(cols, NAMES):
            col.markdown(ui.stat_card(NAMES[k], f"{s[k]['success_rate'] * 100:.1f} %",
                                      f"found within budget · detection AUC {s[k]['auc']:.3f}", STRATEGY_COLORS[k]),
                         unsafe_allow_html=True)
        c1, c2 = st.columns([1.35, 1], gap="large")
        with c1:
            html('<div class="lt-label" style="margin-top:14px">Detection curve — share of scenarios solved by each '
                 'point in the mission</div>')
            chart(figs.detection_curves(dfs[exp]), f"det_{exp}")
        with c2:
            html('<div class="lt-label" style="margin-top:14px">Paired gain of the Bayesian agent (95 % bootstrap CI)</div>')
            chart(figs.forest_plot(summary, height=300), "forest")
            tA = summary["A"]["tests"][0]
            html(f'<div class="lt-verdict" style="margin-top:4px">Every interval lies to the right of zero.'
                 f'<div class="sub">Against the expanding square (condition A) the agent finds the person '
                 f'{tA["success_diff"] * 100:+.1f} pp more often (CI {tA["success_diff_ci"][0] * 100:+.1f} to '
                 f'{tA["success_diff_ci"][1] * 100:+.1f}; McNemar p = {tA["mcnemar_p"]:.1g}).</div></div>')

        if "ablation" in summary:
            html(ui.section("Ablation", "Which parts of the agent matter?",
                            "The full agent is re-run on the same scenarios with one component removed at a time. "
                            "Amber bars: the 95 % confidence interval excludes zero."))
            a1, a2 = st.columns([1.6, 1], gap="large")
            with a1:
                chart(figs.ablation_chart(summary), "ablation")
            with a2:
                tests = {t["b"]: t for t in summary["ablation"]["tests"]}
                nt, ps = tests["no_travel_cost"], tests["prob_only_shortlist"]
                html(f'<div class="lt-card"><h4>Findings</h4><div class="lt-label" style="line-height:1.6">'
                     f'<b style="color:{C["text"]}">Travel-time reasoning is the main source of the gain:</b> going to the '
                     f'most probable cell instead costs {nt["success_diff"] * 100:.1f} pp.<br><br>'
                     f'<b style="color:{C["text"]}">The Dijkstra candidate shortlist adds</b> '
                     f'{ps["success_diff"] * 100:.1f} pp.<br><br>'
                     f'The terrain-aware prior, the imperfect-detection model and the coordination variant made no '
                     f'significant difference in this setting — reported, not hidden.</div></div>')
        if sens is not None:
            html(ui.section("Sensitivity", "Does the advantage hold when conditions change?",
                            f"{meta['n_sensitivity']} scenarios per point. Each panel varies one factor; the others stay "
                            f"at 3 teams, 8 hours and no mismatch."))
            chart(figs.sensitivity_chart(sens), "sensitivity")
        html(ui.section("Breakdown", "Success by lost-person profile (condition A)"))
        p1, p2 = st.columns([1.6, 1], gap="large")
        with p1:
            chart(figs.profile_chart(summary), "profiles")
        with p2:
            with st.expander("Statistical methods", expanded=True):
                st.markdown("- **Paired design** with common random numbers: only the policy differs.\n"
                            "- **McNemar's exact test** on paired found / not-found outcomes.\n"
                            "- **Wilcoxon signed-rank** on paired time to find.\n"
                            "- **Paired bootstrap** (5,000 resamples) for 95 % CIs of differences.\n"
                            "- **Detection AUC** = mean of (1 − t / T) with not-found scored 0.")
        html(f'<div class="lt-note">Generated {meta["timestamp"]} · raw per-episode CSVs in results/ · '
             f'reproduce with python -m experiments.run_experiments</div>')

# ---------------------------------------------------------------- how it works
_STEPS = [("1 · PERCEIVE", "Search outcome", "found / not found", C["blue"]),
          ("2 · UPDATE", "Bayes' rule", "belief over 2,500 cells", C["accent"]),
          ("3 · COORDINATE", "Discount plans", "P·(1 − pd) for others", C["violet"]),
          ("4 · SHORTLIST", "Dijkstra field", "P·pd and P·pd / T", C["teal"]),
          ("5 · DECIDE", "Utility via A*", "max Σ P·pd / T", C["accent"])]
_boxes = "".join(
    f'<rect x="{205 + i * 160}" y="50" width="134" height="96" rx="12" fill="{C["surface"]}" stroke="{col}"/>'
    f'<text x="{272 + i * 160}" y="80" fill="{col}" font-size="12" font-weight="700" text-anchor="middle">{num}</text>'
    f'<text x="{272 + i * 160}" y="103" fill="{C["text"]}" font-size="14" font-weight="700" text-anchor="middle">{a}</text>'
    f'<text x="{272 + i * 160}" y="124" fill="{C["muted"]}" font-size="12" text-anchor="middle">{b_}</text>'
    for i, (num, a, b_, col) in enumerate(_STEPS))
_gaps = [(161, 203)] + [(341 + i * 160, 363 + i * 160) for i in range(4)] + [(981, 1008)]
_arrows = "".join(f'<line x1="{a}" y1="98" x2="{b_}" y2="98" stroke="{C["muted"]}" stroke-width="1.6" '
                  f'marker-end="url(#ar)"/>' for a, b_ in _gaps)
ARCH_SVG = (
    f'<svg viewBox="0 0 1160 230" width="100%" role="img" aria-label="Agent cycle: perceive, update, coordinate, '
    f'shortlist, decide, act" style="font-family:Inter,sans-serif">'
    f'<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
    f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{C["muted"]}"/></marker></defs>'
    f'<text x="85" y="34" fill="{C["faint"]}" font-size="11" text-anchor="middle">knows the truth</text>'
    f'<text x="600" y="34" fill="{C["faint"]}" font-size="11" text-anchor="middle">agent — sees only percepts</text>'
    f'<line x1="200" y1="40" x2="1000" y2="40" stroke="{C["border"]}" stroke-dasharray="3 4"/>'
    f'<rect x="10" y="50" width="150" height="96" rx="12" fill="{C["surface2"]}" stroke="{C["border_hi"]}"/>'
    f'<text x="85" y="90" fill="{C["text"]}" font-size="15" font-weight="700" text-anchor="middle">Environment</text>'
    f'<text x="85" y="112" fill="{C["muted"]}" font-size="12" text-anchor="middle">terrain · hidden person</text>'
    f'<text x="85" y="129" fill="{C["muted"]}" font-size="12" text-anchor="middle">detection luck</text>'
    f'{_boxes}'
    f'<rect x="1010" y="50" width="140" height="96" rx="12" fill="{C["surface2"]}" stroke="{C["border_hi"]}"/>'
    f'<text x="1080" y="90" fill="{C["text"]}" font-size="15" font-weight="700" text-anchor="middle">6 · Act</text>'
    f'<text x="1080" y="112" fill="{C["muted"]}" font-size="12" text-anchor="middle">walk the A* path,</text>'
    f'<text x="1080" y="129" fill="{C["muted"]}" font-size="12" text-anchor="middle">search every cell</text>'
    f'{_arrows}'
    f'<path d="M1080 148 V196 H85 V150" fill="none" stroke="{C["muted"]}" stroke-width="1.6" stroke-dasharray="5 5" '
    f'marker-end="url(#ar)"/>'
    f'<text x="582" y="218" fill="{C["muted"]}" font-size="12" text-anchor="middle">every cell a team enters produces '
    f'a new percept — the loop repeats until the person is found or time runs out</text></svg>')

with tab_how:
    html(ui.section("Architecture", "A model-based, utility-based agent",
                    "The agent keeps a belief over where the person could be (its internal model), updates it from "
                    "evidence and chooses actions by expected utility. Only the environment knows the truth."))
    html(f'<div class="lt-card" style="padding:18px">{ARCH_SVG}</div>')
    p1, p2 = st.columns(2, gap="large")
    with p1:
        st.markdown("""
| PEAS | |
|---|---|
| **Performance** | P(find within budget), time to find, distance |
| **Environment** | 50 × 50 grid of 100 m cells, hidden stationary person |
| **Actuators** | move each team one cell; entering a cell searches it |
| **Sensors** | team GPS, found / not found, terrain map |
""")
    with p2:
        st.markdown("""
| Environment property | Value |
|---|---|
| Observability | partially observable |
| Determinism | stochastic (pd < 1) |
| Episodes | sequential |
| Dynamics | static (stationary person) |
| State and actions | discrete |
""")

    html(ui.section("Step 2 · Belief update", "Bayes' rule after an empty search",
                    "Try it: a cell holds probability P(s) and is searched with detection probability pd. Nothing is found."))
    q1, q2 = st.columns([1, 1.3], gap="large")
    with q1:
        ps = st.slider("Prior probability of the searched cell, P(s)", 0.01, 0.90, 0.20, 0.01)
        pd_ = st.slider("Detection probability of the search, pd", 0.05, 0.95, 0.50, 0.05)
        st.latex(r"P'(s)=\frac{P(s)\,(1-p_d)}{1-P(s)\,p_d}\qquad P'(c)=\frac{P(c)}{1-P(s)\,p_d}")
    with q2:
        denom = 1 - ps * pd_
        post = ps * (1 - pd_) / denom
        html(f'<div class="lt-calc">P(not found) = 1 − {ps:.2f} × {pd_:.2f} = <span class="hl">{denom:.3f}</span><br>'
             f'P′(s) = {ps:.2f} × {1 - pd_:.2f} / {denom:.3f} = <span class="hl">{post:.3f}</span> (was {ps:.2f})<br>'
             f'every other cell × 1 / {denom:.3f} = <span class="hl">× {1 / denom:.3f}</span></div>')
        html(f'<div class="lt-label" style="margin-top:14px">Searched cell — before (grey) and after (amber)</div>'
             f'<div class="lt-bar" style="height:12px"><span style="width:{ps * 100:.0f}%;background:{C["slate"]}"></span></div>'
             f'<div class="lt-bar" style="height:12px;margin-top:-6px"><span style="width:{post * 100:.0f}%;'
             f'background:{C["accent"]}"></span></div><div class="lt-note">Evidence moves probability out of the '
             f'searched cell into the rest of the map. Because pd &lt; 1, the cell is never ruled out.</div>')

    html(ui.section("Step 5 · Decision", "Utility = expected detection per minute",
                    "Edit two candidate targets. The agent picks the higher utility, not the higher probability."))
    u1, u2, u3 = st.columns([1, 1, 1.2], gap="large")
    vals = {}
    for col, name, d in ((u1, "A", (0.08, 0.5, 10.0)), (u2, "B", (0.12, 0.3, 30.0))):
        with col:
            html(f'<div class="lt-label" style="font-weight:700;color:{C["text"]}">Candidate {name}</div>')
            p_ = st.number_input(f"P ({name})", 0.001, 1.0, d[0], 0.01, key=f"u_p{name}")
            q_ = st.number_input(f"pd ({name})", 0.05, 0.95, d[1], 0.05, key=f"u_d{name}")
            t_ = st.number_input(f"Travel minutes ({name})", 1.0, 300.0, d[2], 1.0, key=f"u_t{name}")
            vals[name] = p_ * q_ / t_
    with u3:
        best = max(vals, key=vals.get)
        st.latex(r"U=\frac{\sum_{x\in\text{path}}P(x)\,p_d(x)}{T_{A^*}(\text{path})}")
        html(f'<div class="lt-calc">U(A) = {vals["A"] * 6000:.2f} %/h<br>U(B) = {vals["B"] * 6000:.2f} %/h<br>'
             f'→ the agent chooses <span class="hl">{best}</span></div><div class="lt-note">In the full agent the sum '
             f'runs over every cell on the A* path, because teams search as they walk.</div>')

    html(ui.section("Steps 3–4 · Coordination and pathfinding", "Dijkstra finds candidates, A* plans the route"))
    e1, e2 = st.columns(2, gap="large")
    with e1:
        st.markdown("**Expected-posterior coordination** — when planning for one team, cells on other teams' plans "
                    "count only with the probability that will remain after they are searched:")
        st.latex(r"\tilde P(x)=P(x)\,\bigl(1-p_d(x)\bigr)")
        st.markdown("**Candidate shortlist** — one Dijkstra run gives the travel time T to all 2,500 cells; the agent "
                    "keeps the top-K cells by P̃·pd **and** by P̃·pd / T, so nearby good cells are never overlooked.")
        st.latex(r"\mathcal{C}=\operatorname{top}_K(\tilde P\,p_d)\;\cup\;\operatorname{top}_K(\tilde P\,p_d/T)")
    with e2:
        st.markdown("**A\\*** returns the fastest route to each candidate. Walking speed follows Tobler's hiking "
                    "function; forest × 1.4, dense × 2.0, trails × 0.7, rivers + 10 min.")
        st.latex(r"v=6\,e^{-3.5\,(\tan\theta+0.05)}\ \text{km/h}")
        st.markdown("The heuristic never overestimates (admissible), so A\\* returns optimal routes:")
        st.latex(r"h(n)=t_{\min}\bigl(\max(d_x,d_y)+(\sqrt2-1)\min(d_x,d_y)\bigr)")

    html(ui.section("Detection and evidence", "How likely is one search to spot the person?"))
    d1, d2 = st.columns([1, 1.3], gap="large")
    with d1:
        w = st.slider("Sweep width W in metres (open 160 · forest 70 · dense 35)", 10, 250, 70, 5)
        st.latex(r"p_d=1-e^{-W L/A}\qquad POS=1-\prod_k\bigl(1-P_k(s_k)\,p_d(s_k)\bigr)")
    with d2:
        pdw = min(1 - math.exp(-w / 100), 0.95)
        html(f'<div class="lt-calc">pd = 1 − exp(−{w} × 100 / 10 000) = <span class="hl">{pdw:.2f}</span><br>'
             f'two passes: 1 − (1 − {pdw:.2f})² = <span class="hl">{1 - (1 - pdw) ** 2:.2f}</span></div>'
             f'<div class="lt-note">Koopman\'s random-search formula with track length L = 100 m and cell area '
             f'A = 10 000 m². pd is capped at 0.95.</div>')
