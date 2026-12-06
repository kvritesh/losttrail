"""LostTrail — search planning for missing people in wild terrain (Streamlit).   Run:  streamlit run app.py

Search    the map and a plain-language briefing (what a coordinator needs)
Evidence  does it work? held-out experiments, ablation, sensitivity, historical-records study
Method    how the agent reasons, with interactive examples
Settings  (top right) simulation, map detail, historical records and demo options
"""
import hashlib
import io
import json
import random
from dataclasses import replace
from pathlib import Path

import pandas as pd
import streamlit as st

from losttrail.belief import containment_map
from losttrail.config import PROFILES, SimConfig
from losttrail.history import build_prior as history_prior
from losttrail.history import load_incidents
from losttrail.regions import ref, segment_center, segment_of
from losttrail.simulation import Simulation, make_scenario
from ui import components as ui
from ui import figures as figs
from ui.terrain_view import terrain_view
from ui.theme import C, CSS, NAMES, PLOT_CONFIG, STRATEGY_COLORS

st.set_page_config(page_title="LostTrail", page_icon="🧭", layout="wide", initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)
ROOT = Path(__file__).parent
RESULTS, DEMO = ROOT / "results", ROOT / "data" / "incidents" / "synthetic_demo.csv"
ss = st.session_state
for k, v in {"seed": 18, "profile": "hiker", "teams": 3, "hours": 8, "strategy": "bayesian", "mismatch": False,
             "reveal": False, "map_style": "3d", "hist_mode": "off", "hist_w": 0.3, "lkp_override": None,
             "playing": False, "snap": None}.items():
    ss.setdefault(k, v)


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def chart(fig, key, **kw):
    return st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG, key=key, **kw)


@st.cache_data(show_spinner=False)
def load_results():
    if not (RESULTS / "summary.json").exists():
        return None
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    meta = json.loads((RESULTS / "run_meta.json").read_text(encoding="utf-8"))
    dfs = {e: pd.read_csv(RESULTS / f"experiment_{e}.csv") for e in ("A", "B")}
    sens = pd.read_csv(RESULTS / "sensitivity.csv") if (RESULTS / "sensitivity.csv").exists() else None
    calib = json.loads((RESULTS / "calibration.json").read_text()) if (RESULTS / "calibration.json").exists() else None
    return summary, meta, dfs, sens, calib


@st.cache_data(show_spinner=False)
def demo_records():
    return load_incidents(DEMO)


# ------------------------------------------------------------------ mission state
def _records():
    """(records DataFrame or None, label, synthetic?, error)."""
    if ss.hist_mode == "demo":
        return demo_records(), "the synthetic demonstration set", True, None
    if ss.hist_mode == "upload" and ss.get("hist_file") is not None:
        try:
            return load_incidents(io.BytesIO(ss.hist_file.getvalue())), ss.hist_file.name, False, None
        except Exception as e:  # malformed upload: explain, fall back to the model
            return None, ss.hist_file.name, False, str(e)
    return None, "", False, None


def _mission_key():
    upload = ss.get("hist_file")
    digest = hashlib.md5(upload.getvalue()).hexdigest() if (ss.hist_mode == "upload" and upload is not None) else ""
    return (ss.seed, ss.profile, ss.teams, ss.hours, ss.strategy, ss.mismatch, ss.lkp_override, ss.hist_mode,
            round(ss.hist_w, 3), digest)


def get_mission():
    key = _mission_key()
    if ss.get("mission_key") != key:
        cfg = replace(SimConfig(), n_teams=ss.teams, t_max=ss.hours * 60.0)
        sc = make_scenario(ss.seed, ss.profile, 0.3 if ss.mismatch else 0.0, cfg, lkp=ss.lkp_override)
        records, label, synthetic, error = _records()
        prior, hsum = sc.prior, None
        if records is not None:
            prior, hsum = history_prior(sc.terrain, ss.profile, records, sc.prior, w_max=ss.hist_w)
        sim = Simulation(sc, ss.strategy, cfg, prior=prior)
        for i in range(cfg.n_teams):
            sim.agent.plan(i)  # show the first assignments before anyone moves
        ss.sim, ss.hist, ss.hist_error = sim, (hsum, label, ss.hist_mode), error
        ss.mission_key, ss.snap, ss.playing = key, None, False
    return ss.sim


def _random_seed():
    ss.seed = random.randint(0, 9999)
    ss.lkp_override = None


# ------------------------------------------------------------------ header and settings
top_l, top_r = st.columns([5, 1], vertical_alignment="center")
top_l.markdown(ui.brand(), unsafe_allow_html=True)
with top_r.popover("Settings", icon=":material/tune:", use_container_width=True):
    st.markdown("**Map**")
    st.radio("Map view", ["3d", "priority", "detailed"], key="map_style",
             format_func={"3d": "3D terrain", "priority": "2D map — priority squares",
                          "detailed": "2D map — detailed probability"}.get,
             help="The 2D map works without internet access and on computers without 3D graphics.")
    st.markdown("**Historical incident records**")
    st.radio("Which past incidents should shape the starting map?", list(ui.HIST_OPTIONS), key="hist_mode",
             format_func=ui.HIST_OPTIONS.get)
    st.caption("**Real public records** cannot be used on this map: the public data we found does not record where "
               "people were last seen as coordinates, and this map is synthetic. Details on the Evidence tab.")
    if ss.hist_mode == "upload":
        st.file_uploader("Your incident records (CSV, format in data/incidents/TEMPLATE.csv)", type="csv",
                         key="hist_file")
        st.caption("LostTrail cannot check uploaded records. They count as verified only if your file marks them so.")
    st.slider("Maximum influence of historical records", 0.0, 0.5, key="hist_w", step=0.05,
              disabled=ss.hist_mode == "off",
              help="Upper limit on the share of the starting map that comes from past incidents. The actual share "
                   "shrinks when there are few records: w = max × n / (n + 20).")
    st.caption("Tested result: in simulation, records matching real behaviour made the starting map better calibrated "
               "but did not help teams find people sooner — so this is off by default.")
    st.markdown("**Simulation**")
    st.slider("Search time available (hours)", 2, 12, key="hours")
    st.selectbox("Planning method", list(NAMES), key="strategy", format_func=NAMES.get,
                 help="Compare LostTrail with two fixed search patterns.")
    st.toggle("Person behaves differently from the model (+30 % distance)", key="mismatch")
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    c1.number_input("Scenario", 0, 99999, step=1, key="seed", help="Reproducible terrain and hidden person.")
    c2.button("", icon=":material/casino:", on_click=_random_seed, help="Random scenario", use_container_width=True)
    st.toggle("Show the person's true location (demo only)", key="reveal")

tab_search, tab_evidence, tab_records, tab_method = st.tabs(["Search", "Evidence", "Past incidents", "Method"])

# ------------------------------------------------------------------ search
with tab_search:
    @st.fragment(run_every=0.6 if ss.playing else None)
    def search_view():
        if ss.profile is None:
            ss.profile = "hiker"
        if ss.teams is None:
            ss.teams = 3
        sim = get_mission()
        if ss.playing:
            sim.run_until(sim.t + 5)
            if sim.done:
                ss.playing = False
                st.rerun()
        view, notice, clicked = ss.map_style, "", None
        if view == "3d":
            val = ss.get("terrain3d") or {}
            if val.get("error"):
                ss.map3d_failed = True
            if ss.get("map3d_failed"):
                view, notice = "priority", ("The 3D view is not available in this browser (it needs WebGL and "
                                            "internet access for the 3D library), so the 2D map is shown.")
            elif "r" in val:
                clicked = (int(val["r"]), int(val["c"]))
        if view == "3d":
            selected = segment_of(clicked) if clicked else None
        else:
            sel_state = ss.get("map")
            pts = (sel_state or {}).get("selection", {}).get("points", []) if sel_state else []
            selected = tuple(pts[0]["customdata"]) if pts and pts[0].get("customdata") else None
        rows = {(r["r"], r["c"]): r for r in figs.segment_table(sim)}

        left, right = st.columns([1.75, 1], gap="large")
        with right:
            html('<div class="lt-h">Missing person</div>')
            st.segmented_control("Who is missing?", list(PROFILES), key="profile", format_func=str.title,
                                 label_visibility="collapsed")
            st.segmented_control("Search teams available", [1, 2, 3, 4], key="teams",
                                 format_func=lambda n: f"{n} team" + ("s" if n > 1 else ""))
            lkp_ref = ref(*segment_of(sim.scenario.terrain.lkp))
            html(f'<div class="lt-sub">Last seen in square <span class="lt-ref">{lkp_ref}</span>'
                 f'{" (moved by you)" if ss.lkp_override else ""}. To change it, click a square on the map.</div>')
            html('<hr class="lt-rule">')
            html(ui.status_block(sim))
            html(ui.headline(sim, view))
            if not sim.done:
                html(ui.situation(sim))
            if sim.done:
                if st.button("New search on this scenario", icon=":material/restart_alt:", use_container_width=True):
                    ss.pop("mission_key", None)
                    st.rerun()
            else:
                b1, b2, b3 = st.columns([1.2, 1, 1])
                if b1.button("Pause" if ss.playing else ("Start search" if len(sim.trace) <= 1 else "Continue"),
                             icon=":material/pause:" if ss.playing else ":material/play_arrow:", type="primary",
                             use_container_width=True, help="Advance the search continuously"):
                    if not ss.playing:
                        ss.snap = ui.snapshot(sim)
                    ss.playing = not ss.playing
                    st.rerun()
                if b2.button("+30 min", icon=":material/fast_forward:", use_container_width=True,
                             help="Advance the search by 30 minutes"):
                    ss.snap = ui.snapshot(sim)
                    sim.run_until(sim.t + 30)
                if b3.button("Restart", icon=":material/restart_alt:", use_container_width=True):
                    ss.pop("mission_key", None)
                    st.rerun()
            change = ui.what_changed(ss.snap, sim)
            if change:
                html('<div class="lt-h">What changed</div>' + change)
            html('<div class="lt-h">Team assignments</div>')
            html(ui.assignments(sim))
            if selected in rows:
                html('<div class="lt-h">Selected square</div>')
                spot = float(containment_map(sim.agent.belief.p)[clicked]) if clicked else None
                html(ui.square_detail(rows[selected], is_lkp=segment_of(sim.scenario.terrain.lkp) == selected,
                                      spot_cum=spot))
                if st.button(f"Mark {rows[selected]['ref']} as the last-seen location", icon=":material/place:",
                             use_container_width=True, help="Moves the last-seen point to this square and restarts"):
                    ss.lkp_override = segment_center(selected)
                    ss.pop("map", None)
                    ss.pop("terrain3d", None)
                    st.rerun()
            if ss.lkp_override is not None:
                if st.button("Back to the reported last-seen location", use_container_width=True):
                    ss.lkp_override = None
                    st.rerun()
            hsum, label, mode = ss.hist
            if ss.get("hist_error"):
                html(f'<div class="lt-callout warn">Could not read {label}: {ss.hist_error}. '
                     f'Using the behaviour model only.</div>')
            html(ui.history_note(hsum, label, mode, waiting_for_file=mode == "upload" and ss.get("hist_file") is None))
            with st.expander("Technical details"):
                html(ui.technical_details(sim))
        with left:
            if notice:
                html(f'<div class="lt-callout">{notice}</div>')
            if view == "3d":
                terrain_view(sim, selected, ss.reveal, key="terrain3d", height=700)
            else:
                fig = figs.search_map(sim, view, selected, ss.reveal, show_teams=True, height=730)
                fig.update_traces(selector=dict(type="scatter"), selected=dict(marker=dict(opacity=1)),
                                  unselected=dict(marker=dict(opacity=1)))
                chart(fig, "map", on_select="rerun", selection_mode="points")
            html(ui.legend(view))

    search_view()

# ------------------------------------------------------------------ evidence
with tab_evidence:
    data = load_results()
    if data is None:
        st.info("No experiment results yet. Run `python -m experiments.run_experiments` and "
                "`python -m experiments.analyse`.")
    else:
        summary, meta, dfs, sens, calib = data
        n = meta["n_scenarios"]
        sA = summary["A"]["strategies"]
        html(ui.section("Does LostTrail find people sooner?",
                        f"{n} simulated searches that LostTrail had never seen during development. Every method searched "
                        f"exactly the same terrain for exactly the same hidden person, with {meta['config']['n_teams']} "
                        f"teams and {meta['config']['t_max'] / 60:.0f} hours."))
        html(ui.figures_row([(f"{sA[k]['success_rate'] * 100:.0f} %", f"found by {NAMES[k]}", STRATEGY_COLORS[k])
                             for k in NAMES]))
        c1, c2 = st.columns([1.3, 1], gap="large")
        with c1:
            chart(figs.detection_curves(dfs["A"]), "ev_curve")
            html('<div class="lt-note">Share of the searches in which the person had been found, hour by hour.</div>')
        with c2:
            chart(figs.comparison_chart(summary), "ev_cmp")
            t = summary["A"]["tests"][0]
            html(f'<div class="lt-note">Extra people found per 100 searches, with 95 % confidence intervals. All bars '
                 f'are clear of zero: against the standard expanding-square pattern LostTrail finds '
                 f'{t["success_diff"] * 100:.0f} more people per 100 searches ({t["success_diff_ci"][0] * 100:.0f} to '
                 f'{t["success_diff_ci"][1] * 100:.0f}). "Model wrong" means the person behaved differently from what '
                 f'LostTrail assumed.</div>')

        if "ablation" in summary:
            html(ui.section("What makes it work",
                            "Each part of the planner was switched off in turn and the same searches were repeated."))
            a1, a2 = st.columns([1.3, 1], gap="large")
            with a1:
                chart(figs.ablation_chart(summary), "ev_abl")
            with a2:
                tests = {t["b"]: t for t in summary["ablation"]["tests"]}
                html(f'<div class="lt-sub" style="margin-top:12px">Taking walking time into account matters most: without '
                     f'it, {tests["no_travel_cost"]["success_diff"] * 100:.0f} fewer people are found per 100 searches. '
                     f'Shortlisting candidate areas by travel time adds about '
                     f'{tests["prob_only_shortlist"]["success_diff"] * 100:.0f} more. The other parts (grey) made no '
                     f'measurable difference in these tests.</div>')
        if sens is not None:
            html(ui.section("Does the advantage hold?",
                            f"The same comparison with more or fewer teams, more or less time, and a person who behaves "
                            f"increasingly unlike the model ({meta['n_sensitivity']} searches per point)."))
            chart(figs.sensitivity_chart(sens), "ev_sens")

        if "history" in summary:
            h = summary["history"]
            html(ui.section("Can past incidents help?",
                            "Records of earlier missing-person cases (where people were last seen and where they were "
                            "found) could, in principle, improve the starting map. Three kinds of records are involved, "
                            "and they are never mixed up:"))
            html(ui.record_kinds())
            h1, h2 = st.columns([1.3, 1], gap="large")
            with h1:
                chart(figs.history_chart(h), "ev_hist")
                html(f'<div class="lt-note">Simulation study on {h["n"]} searches in which the person behaved '
                     f'differently from the model. All records in this test were generated by the simulator.</div>')
            with h2:
                if calib:
                    html(ui.history_findings(calib, h, meta["config"]["n_teams"]))

        html(ui.section("Try it on the current scenario",
                        "Run LostTrail and a fixed search pattern on the scenario shown on the Search tab."))
        k1, k2 = st.columns([1, 3], vertical_alignment="bottom")
        rival = k1.selectbox("Compare with", ["expanding_square", "lawnmower"], format_func=NAMES.get)
        if k2.button("Run both searches", icon=":material/play_arrow:"):
            base = get_mission()
            sa = Simulation(base.scenario, "bayesian", base.cfg, prior=base.prior).run()
            sb = Simulation(base.scenario, rival, base.cfg, prior=base.prior).run()
            ss.compare = (sa, sb)
        if ss.get("compare"):
            sa, sb = ss.compare
            html(f'<div class="lt-headline" style="margin:8px 0">{ui.verdict(sa, sb)}</div>')
            chart(figs.pos_timeline([(NAMES[sa.agent.name], sa, STRATEGY_COLORS[sa.agent.name]),
                                     (NAMES[sb.agent.name], sb, STRATEGY_COLORS[sb.agent.name])]), "ev_tl")
        with st.expander("How these numbers were produced"):
            st.markdown(f"- Tuned on separate scenarios (seed {meta['dev_master_seed']}); evaluated on held-out "
                        f"scenarios (seed {meta['eval_master_seed']}).\n"
                        "- Paired design with common random numbers: only the planning method differs.\n"
                        "- McNemar's exact test (found / not found), Wilcoxon signed-rank (time to find), paired "
                        "bootstrap 95 % confidence intervals (5,000 resamples).\n"
                        "- Raw per-search results are in `results/`; the report gives full tables.")

# ------------------------------------------------------------------ past incidents (real public data, context only)
@st.cache_data(show_spinner=False)
def records_summary():
    from losttrail.public_records import load, summarise
    try:
        return summarise(load())
    except Exception:
        return None


with tab_records:
    rs = records_summary()
    if rs is None:
        st.info("The public records snapshot (data/public/) could not be read.")
    else:
        html(ui.section("What past searches tell us",
                        f"Real missions by New York State Forest Rangers, {rs['first'][:4]}–{rs['last'][:4]}, from the "
                        f"state's open data portal. Shown for context only: LostTrail's agent does not use these records, "
                        f"and they describe one region, not the world."))
        html(ui.figures_row([(f"{rs['n']:,}", "missions recorded", C["ink"]),
                             (f"{rs['outside_share'] * 100:.0f} %", "found outside the planned search area", C["high"]),
                             (f"{rs['same_day'] * 100:.0f} %", "closed on the same day", C["navy"]),
                             (f"{rs['median_age']:.0f}", "median age of the person", C["ink"])]))
        r1, r2 = st.columns([1.2, 1], gap="large")
        with r1:
            html('<div class="lt-h">Missions per year</div>')
            chart(figs.records_year_chart(rs), "rec_year")
        with r2:
            html('<div class="lt-h">Found outside the planned area, by activity</div>')
            chart(figs.records_activity_chart(rs), "rec_act")
        top = list(rs["situations"].items())[:5]
        html(f'<div class="lt-sub" style="margin-top:6px"><b>What it means for planning.</b> Even experienced rangers '
             f'found {rs["outside_share"] * 100:.0f} % of people outside the area they had planned to search — a reason to '
             f'keep some probability outside the drawn map, which LostTrail does not yet do. Most missions were resolved '
             f'quickly ({rs["same_day"] * 100:.0f} % the same day, {rs["next_day"] * 100:.0f} % the next day). The most '
             f'common situations were ' + ", ".join(f"{k.lower()} ({v:,})" for k, v in top) + '.</div>')
        html(f'<div class="lt-note" style="margin-top:10px">Source: New York State Department of Environmental '
             f'Conservation, <a href="https://data.ny.gov/d/u6hu-h7p5">Wildland Search and Rescue Missions by NYS Forest '
             f'Rangers: Beginning 2012</a> (data updated 16 Oct 2026, retrieved 6 Dec 2026). Dates are at day resolution; '
             f'{rs["excluded_spans"]} implausible date spans were excluded from durations. The extract has no outcome '
             f'field, so found/not-found rates are not shown. Details: data/public/SOURCE.md.</div>')

# ------------------------------------------------------------------ method
_STEPS = [("1", "Start from experience", "Lost-person behaviour and terrain give a first map of likely places."),
          ("2", "Learn from every search", "An empty search lowers that spot and raises everywhere else (Bayes' rule)."),
          ("3", "Weigh chance against walking", "Each team goes where it expects to find the person soonest."),
          ("4", "Plan the route", "Dijkstra shortlists reachable areas; A* finds the fastest path over the terrain.")]
_cards = "".join(
    f'<g transform="translate({20 + i * 285},20)"><rect width="265" height="118" rx="8" fill="#FFFFFF" '
    f'stroke="{C["line_hi"]}"/><text x="18" y="34" font-size="22" font-weight="700" fill="{C["high"]}">{n}</text>'
    f'<text x="46" y="33" font-size="15" font-weight="700" fill="{C["ink"]}">{t}</text>'
    f'<foreignObject x="18" y="46" width="232" height="66"><div xmlns="http://www.w3.org/1999/xhtml" '
    f'style="font:13px IBM Plex Sans,sans-serif;color:{C["muted"]};line-height:1.4">{d}</div></foreignObject></g>'
    + (f'<path d="M{287 + i * 285} 79 l14 0" stroke="{C["muted"]}" stroke-width="1.6" marker-end="url(#a)"/>'
       if i < 3 else "")
    for i, (n, t, d) in enumerate(_STEPS))
LOOP_SVG = (f'<svg viewBox="0 0 1160 190" width="100%" role="img" aria-label="LostTrail reasoning steps" '
            f'style="font-family:IBM Plex Sans,sans-serif"><defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{C["muted"]}"/></marker>'
            f'</defs>{_cards}<path d="M1010 140 V172 H160 V142" fill="none" stroke="{C["muted"]}" stroke-width="1.4" '
            f'stroke-dasharray="4 4" marker-end="url(#a)"/><text x="585" y="186" font-size="12" fill="{C["muted"]}" '
            f'text-anchor="middle">teams search as they walk — every result feeds back into the map</text></svg>')

with tab_method:
    html(ui.section("How LostTrail thinks",
                    "LostTrail is a model-based, utility-based AI agent. It keeps a probability map of where the person "
                    "could be, updates it after every search, and chooses each team's next move by expected benefit. "
                    "It only ever sees search results — never the person's true location."))
    html(LOOP_SVG)
    m1, m2 = st.columns(2, gap="large")
    with m1:
        html(ui.section("An empty search is still information",
                        "A square with chance P(s) is searched; the team would spot the person with probability pd. "
                        "Nothing is found."))
        ps = st.slider("Chance the person is in the searched square", 0.01, 0.90, 0.20, 0.01)
        pd_ = st.slider("Chance the search would spot them if they were there", 0.05, 0.95, 0.50, 0.05)
        denom = 1 - ps * pd_
        html(f'<div class="lt-calc">new chance for that square = {ps:.2f} × {1 - pd_:.2f} / {denom:.3f} = '
             f'<span class="hl">{ps * (1 - pd_) / denom:.3f}</span><br>every other square × '
             f'<span class="hl">{1 / denom:.3f}</span></div>')
        st.latex(r"P'(s)=\frac{P(s)(1-p_d)}{1-P(s)\,p_d}\qquad P'(c)=\frac{P(c)}{1-P(s)\,p_d}")
    with m2:
        html(ui.section("Close and likely beats far and likely",
                        "Two candidate areas. LostTrail picks the higher expected detection per minute of walking."))
        u = {}
        for name, d in (("A", (0.08, 0.5, 10.0)), ("B", (0.12, 0.3, 30.0))):
            cA, cB, cC = st.columns(3)
            p_ = cA.number_input(f"Chance {name}", 0.001, 1.0, d[0], 0.01, key=f"mp{name}")
            q_ = cB.number_input(f"Spot prob. {name}", 0.05, 0.95, d[1], 0.05, key=f"mq{name}")
            t_ = cC.number_input(f"Walk min {name}", 1.0, 300.0, d[2], 1.0, key=f"mt{name}")
            u[name] = p_ * q_ / t_
        best = max(u, key=u.get)
        html(f'<div class="lt-calc">A: {u["A"] * 6000:.2f} % per hour · B: {u["B"] * 6000:.2f} % per hour → '
             f'send the team to <span class="hl">{best}</span></div>')
        st.latex(r"U=\frac{\sum_{x\in\text{path}}P(x)\,p_d(x)}{T_{A^*}(\text{path})}")
    with st.expander("The full model (for technical readers)"):
        e1, e2 = st.columns(2, gap="large")
        with e1:
            st.markdown("**Starting map** — distance from the last-seen point (lognormal, per profile) times terrain "
                        "preferences (trails, streams, steep ground):")
            st.latex(r"P_0(c)=\tfrac{1}{Z}\,\frac{f(r_c)}{2\pi r_c}\,A(c)\,R(c)")
            st.markdown("**Optional historical records** — blended with shrinkage so a few records cannot dominate:")
            st.latex(r"P_0=(1-w)\,P_{\text{model}}+w\,P_{\text{hist}},\quad w=w_{\max}\frac{n}{n+20}")
            st.markdown("**Detection** (Koopman), with sweep width W by vegetation:")
            st.latex(r"p_d=1-e^{-WL/A}")
        with e2:
            st.markdown("**Team coordination** — cells another team will search count only with what will remain:")
            st.latex(r"\tilde P(x)=P(x)\,(1-p_d(x))")
            st.markdown("**Candidates** — one Dijkstra run gives walking time T to every cell:")
            st.latex(r"\operatorname{top}_K(\tilde P p_d)\cup\operatorname{top}_K(\tilde P p_d/T)")
            st.markdown("**Routes** — A* with Tobler's hiking speed and an admissible octile heuristic:")
            st.latex(r"v=6e^{-3.5(\tan\theta+0.05)}\ \text{km/h},\quad h(n)=t_{\min}\,d_{\text{octile}}(n)")
        st.markdown("**Map squares** are 500 m × 500 m; a square's percentage is the exact sum of the cell "
                    "probabilities inside it. *High priority* squares are the fewest squares that together hold "
                    "50 % of the probability; *medium* bring the total to 80 %.")
