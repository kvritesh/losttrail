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
from ui.terrain_view import panel_state, terrain_view
from ui import mission_view as mv_ui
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
# Re-assert the values of widgets that live in popovers (Settings, 2D "Edit") on every full run. Otherwise, after a
# full rerun such as a page change, a popover that has not been opened yet mounts its widgets from their built-in
# defaults (e.g. 2 h, scenario 0) and sends those back, silently changing the mission.
for k in ("map_style", "hist_mode", "hist_w", "hours", "strategy", "mismatch", "seed", "reveal", "profile", "teams"):
    ss[k] = ss[k]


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
PAGES = ["Mission", "Benchmark", "Evidence", "Past incidents", "Method"]
_pending = ss.pop("pending_page", None)          # navigation requested from inside the mission map
if _pending in PAGES:
    ss.page = _pending
if ss.get("page") not in PAGES:
    ss.page = "Mission"
with st.container(key="topbar"):
    tb1, tb2, tb3 = st.columns([1.15, 6, 1.05], vertical_alignment="center")
    tb1.markdown('<div class="lt-word">LostTrail</div>', unsafe_allow_html=True)
    page = tb2.radio("Navigation", PAGES, horizontal=True, label_visibility="collapsed", key="page")
    settings = tb3.popover("Settings", icon=":material/tune:", use_container_width=True)
with settings:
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


# ------------------------------------------------------------------ mission (v3: real terrain, full-screen map)
MISSION_CSS = """<style>
[data-testid="stLayoutWrapper"]:has(> .st-key-topbar), .st-key-topbar { display: none !important; }
.stMainBlockContainer, .block-container { padding: 0 !important; }
.stMainBlockContainer [data-testid="stVerticalBlock"] { gap: 0 !important; }
iframe[title*="losttrail_mapview"] { display: block; }
</style>"""
FORM_KEYS = {"last_seen": str, "now": str, "age_group": str, "fitness": str, "experience": str, "injured": bool,
             "shelter": bool, "torch": bool, "bright_clothing": bool, "weather": str, "teams": int, "note": str}


def _clean_form(raw, previous):
    form = dict(previous)
    for k, typ in FORM_KEYS.items():
        if isinstance(raw, dict) and k in raw:
            try:
                form[k] = typ(raw[k]) if typ is not str else str(raw[k])[:300]
            except (TypeError, ValueError):
                pass
    for k in ("last_seen", "now"):
        try:
            mv_ui._minutes(form[k])
        except (ValueError, KeyError):
            form[k] = previous.get(k, mv_ui.DEFAULT_FORM[k])
    if form.get("teams") not in (1, 2, 3, 4):
        form["teams"] = 3
    return form


if page == "Mission":
    st.markdown(MISSION_CSS, unsafe_allow_html=True)

    @st.fragment(run_every=0.6 if ss.get("mv", {}).get("playing") else None)
    def mission_page():
        mv = ss.setdefault("mv", {"stage": "landing", "lkp": None, "form": dict(mv_ui.DEFAULT_FORM), "m": None,
                                  "selected": None, "playing": False, "reveal": False})
        val = ss.get("mission_map") or {}
        act = {}
        if val.get("nonce") and val.get("nonce") != ss.get("mv_nonce"):
            ss.mv_nonce, act = val["nonce"], val          # each action is handled exactly once
        kind, m = act.get("action"), mv["m"]
        n = 75

        def cell_arg():
            r, c = int(act.get("r", -1)), int(act.get("c", -1))
            return (r, c) if 0 <= r < n and 0 <= c < n else None

        if kind == "nav" and act.get("page") in PAGES:
            ss.pending_page = act["page"]
            st.rerun(scope="app")
        elif kind == "load_demo":
            lkp = mv_ui.anchor_cell(mv_ui.DEMO["anchor"])
            form = dict(mv_ui.DEMO["form"])
            mv.update(stage="active", lkp=lkp, form=form, m=mv_ui.build_mission(lkp, form, seed=2026), selected=None,
                      playing=False)
        elif kind == "set_lkp" and cell_arg():
            from losttrail.region import region_terrain, snap_to_reachable
            mv.update(stage="setup", lkp=snap_to_reachable(region_terrain(), cell_arg()), m=None, selected=None,
                      playing=False)
        elif kind == "set_form":
            mv["form"] = _clean_form(act.get("form"), mv["form"])
        elif kind == "fetch_weather" and mv["lkp"]:
            from losttrail.region import load_region
            from losttrail.weather import fetch_current
            mv["form"] = _clean_form(act.get("form"), mv["form"])
            lon, lat = mv_ui.cell_center(mv["lkp"])
            try:
                obs = fetch_current(lat, lon, float(load_region("triund")[1]["elevation"][mv["lkp"]]))
                mv["form"]["weather"] = obs["condition"]
                mv["weather_obs"] = obs
            except Exception as e:  # noqa: BLE001 - offline or service unavailable: the user chooses manually
                mv["weather_obs"] = {"error": f"Could not reach Open-Meteo ({type(e).__name__}). Choose the conditions "
                                              f"yourself; the demonstration works offline."}
        elif kind == "compute" and mv["lkp"]:
            mv["form"] = _clean_form(act.get("form"), mv["form"])
            mv.update(m=mv_ui.build_mission(mv["lkp"], mv["form"]), stage="active", selected=None, playing=False)
            obs = mv.get("weather_obs")
            mv["m"]["weather_obs"] = obs if obs and not obs.get("error") and obs["condition"] == mv["form"]["weather"] else None
        elif kind == "edit" and mv["lkp"]:
            mv.update(stage="setup", playing=False)
        elif kind == "new_mission":
            mv.update(stage="landing", lkp=None, m=None, selected=None, playing=False, form=dict(mv_ui.DEFAULT_FORM),
                      weather_obs=None)
        elif kind == "restart" and m:
            mv.update(m=mv_ui.build_mission(mv["lkp"], mv["form"], seed=m["seed"]), selected=None, playing=False)
        elif kind == "select" and m:
            mv["selected"] = cell_arg()
        elif kind == "external_search" and m and cell_arg():
            m["snap"] = mv_ui.snapshot(m)
            mv_ui.report_external_search(m, cell_arg())
        elif kind == "advance" and m and not m["sim"].done:
            m["snap"] = mv_ui.snapshot(m)
            m["sim"].run_until(m["sim"].t + 30)
        elif kind == "toggle_play" and m and not m["sim"].done:
            if not mv["playing"]:
                m["snap"] = mv_ui.snapshot(m)
            mv["playing"] = not mv["playing"]
            st.rerun()
        elif mv["playing"] and m:
            m["sim"].run_until(m["sim"].t + 5)
        m = mv["m"]
        if mv["playing"] and m and m["sim"].done:
            mv["playing"] = False
            st.rerun()
        state = mv_ui.mission_state(mv["stage"], mv["lkp"], mv["form"], m, mv["selected"], mv["playing"], mv["reveal"])
        state["weather_obs"] = (m or {}).get("weather_obs") if mv["stage"] == "active" else mv.get("weather_obs")
        mv_ui.mapview(state, key="mission_map")

    mission_page()

# ------------------------------------------------------------------ benchmark (v2 search screen on synthetic terrain)
if page == "Benchmark":
    @st.fragment(run_every=0.6 if ss.playing else None)
    def search_view():
        if ss.profile is None:
            ss.profile = "hiker"
        if ss.teams is None:
            ss.teams = 3
        if ss.map_style == "3d" and not ss.get("map3d_failed"):
            # ---- the Search screen is one component: it sends user actions, Python owns all state and logic
            val = ss.get("search_ui") or {}
            if val.get("error"):
                ss.map3d_failed = True
                st.rerun()
            act = {}
            if val.get("nonce") and val.get("nonce") != ss.get("ui_nonce"):
                ss.ui_nonce, act = val["nonce"], val     # each action is handled exactly once
            kind = act.get("action")
            if kind == "set_profile" and act.get("value") in PROFILES:
                ss.profile = act["value"]
            elif kind == "set_teams" and act.get("value") in (1, 2, 3, 4):
                ss.teams = int(act["value"])
            elif kind == "mark_lkp" and ss.get("selected_cell"):
                ss.lkp_override, ss.selected_cell = segment_center(segment_of(ss.selected_cell)), None
            elif kind == "reset_lkp":
                ss.lkp_override = None
            elif kind == "restart":
                ss.pop("mission_key", None)
                ss.selected_cell = None
            sim = get_mission()
            if kind == "toggle_play" and not sim.done:
                if not ss.playing:
                    ss.snap = ui.snapshot(sim)
                ss.playing = not ss.playing
                st.rerun()
            if kind == "advance" and not sim.done:
                ss.snap = ui.snapshot(sim)
                sim.run_until(sim.t + 30)
            elif kind == "select":
                ss.selected_cell = (int(act["r"]), int(act["c"]))
            elif ss.playing:
                sim.run_until(sim.t + 5)
            if ss.playing and sim.done:
                ss.playing = False
                st.rerun()
            cell = ss.get("selected_cell")
            hsum, label, mode = ss.hist
            hist_html = ui.history_note(hsum, label, mode, waiting_for_file=mode == "upload" and ss.get("hist_file") is None)
            if ss.get("hist_error"):
                hist_html = (f'<div class="lt-callout warn">Could not read {label}: {ss.hist_error}. Using the behaviour '
                             f'model only.</div>') + hist_html
            terrain_view(sim, segment_of(cell) if cell else None, ss.reveal, key="search_ui",
                         panel=panel_state(sim, ss.profile, ss.teams, ss.playing, ss.lkp_override is not None,
                                           cell, ss.snap, hist_html))
            return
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

        left, right = st.columns([2.5, 1], gap="large")
        with right:
            lkp_ref = ref(*segment_of(sim.scenario.terrain.lkp))
            html('<div class="lt-h" style="margin-top:2px;border-top:none;padding-top:0">Situation</div>')
            m1, m2 = st.columns([3, 1], vertical_alignment="center")
            m1.markdown(ui.mission_line(ss.profile, ss.teams, lkp_ref, ss.lkp_override is not None),
                        unsafe_allow_html=True)
            with m2.popover("Edit", use_container_width=True):
                st.segmented_control("Who is missing?", list(PROFILES), key="profile", format_func=str.title)
                st.segmented_control("Search teams available", [1, 2, 3, 4], key="teams",
                                     format_func=lambda n: f"{n} team" + ("s" if n > 1 else ""))
                st.caption("To move the last-seen point, click a square on the map and choose "
                           "“Mark as the last-seen location”.")
                if ss.lkp_override is not None and st.button("Back to the reported last-seen location",
                                                             use_container_width=True):
                    ss.lkp_override = None
                    st.rerun()
            html(ui.headline(sim, view))
            html('<div class="lt-h">Search progress</div>')
            html(ui.status_block(sim))
            if not sim.done:
                html(ui.situation(sim))
            rec = ui.recommendation(sim)
            if rec:
                html('<div class="lt-h">Recommendation</div>' + rec)
            if sim.done:
                if st.button("New search on this scenario", icon=":material/restart_alt:", use_container_width=True):
                    ss.pop("mission_key", None)
                    st.rerun()
            else:
                b1, b2, b3 = st.columns([1.25, 1, 1])
                if b1.button("Pause" if ss.playing else ("Start search" if len(sim.trace) <= 1 else "Continue"),
                             icon=":material/pause:" if ss.playing else ":material/play_arrow:", type="primary",
                             use_container_width=True, help="Advance the search continuously"):
                    if not ss.playing:
                        ss.snap = ui.snapshot(sim)
                    ss.playing = not ss.playing
                    st.rerun()
                if b2.button("+30 min", use_container_width=True, help="Advance the search by 30 minutes"):
                    ss.snap = ui.snapshot(sim)
                    sim.run_until(sim.t + 30)
                if b3.button("Restart", use_container_width=True):
                    ss.pop("mission_key", None)
                    st.rerun()
            html('<div class="lt-h">Teams</div>')
            html(ui.assignments(sim, note=False))
            change = ui.what_changed(ss.snap, sim)
            if change:
                html('<div class="lt-h">Last update</div>' + change)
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
if page == "Evidence":
    data = load_results()
    if data is None:
        st.info("No experiment results yet. Run `python -m experiments.run_experiments` and "
                "`python -m experiments.analyse`.")
    else:
        summary, meta, dfs, sens, calib = data
        n = meta["n_scenarios"]
        sA = summary["A"]["strategies"]
        t0 = summary["A"]["tests"][0]
        html(ui.section("Does LostTrail find people sooner?",
                        f"We ran {n} simulated searches that LostTrail had never seen during development. Every method "
                        f"searched exactly the same terrain for exactly the same hidden person, with "
                        f"{meta['config']['n_teams']} teams and {meta['config']['t_max'] / 60:.0f} hours."))
        html(ui.figures_row([(f"{sA[k]['success_rate'] * 100:.0f} %", f"found by {NAMES[k]}", STRATEGY_COLORS[k])
                             for k in NAMES]))
        e1, e2 = st.columns([1.6, 1], gap="large")
        with e1:
            chart(figs.detection_curves(dfs["A"], height=320), "ev_curve")
        with e2:
            html(f'<div class="lt-sub" style="margin-top:22px;font-size:.95rem">LostTrail found '
                 f'<b>{t0["success_diff"] * 100:.0f} more people per 100 searches</b> than the standard '
                 f'expanding-square pattern, and found them sooner. The advantage held with fewer or more teams, with '
                 f'less or more time, and when the person behaved differently from what LostTrail assumed.</div>'
                 f'<div class="lt-note" style="margin-top:10px">The chart shows the share of searches in which the '
                 f'person had been found, hour by hour. These are simulations on synthetic terrain, not field '
                 f'results.</div>')

        reg_path = RESULTS / "region" / "summary.json"
        if reg_path.exists():
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            ex = reg["experiments"]
            html(ui.section("On real terrain: Triund, Himachal Pradesh",
                            f"The same comparison on real elevation, land cover and mapped trails (Copernicus DEM, ESA "
                            f"WorldCover, OpenStreetMap), {reg['n_scenarios']} paired scenarios. Teams start at the Galu "
                            f"Devi trailhead; the missing person is simulated."))
            r1 = ex["R1"]["found"]
            html(ui.figures_row([(f"{r1['bayesian'] * 100:.0f} %", "found by LostTrail (Bayesian)", STRATEGY_COLORS["bayesian"]),
                                 (f"{r1['expanding_square'] * 100:.0f} %", "found by Expanding square", STRATEGY_COLORS["expanding_square"]),
                                 (f"{r1['lawnmower'] * 100:.0f} %", "found by Lawnmower sweep", STRATEGY_COLORS["lawnmower"])]))
            rows = []
            label = {"R1": "Original model (v2)", "R2a": "v3 mission model, model correct", "R2b": "v3 mission model, person wanders 30 % further"}
            for k in ("R1", "R2a", "R2b"):
                for c in ex[k]["comparisons"]:
                    rows.append({"Experiment": label[k], "Comparison": f"{NAMES.get(c['a'], c['a'])} vs {NAMES.get(c['b'], c['b'])}",
                                 "Found (a)": f"{ex[k]['found'][c['a']] * 100:.1f} %", "Found (b)": f"{ex[k]['found'][c['b']] * 100:.1f} %",
                                 "Difference": f"{c['diff_pp']:+.1f} pp", "95 % CI": f"{c['ci_pp'][0]:+.1f} to {c['ci_pp'][1]:+.1f}",
                                 "McNemar p": f"{c['mcnemar_p']:.2g}"})
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            html('<div class="lt-note" style="margin-top:6px">v3 = the Bayesian agent with the opt-in mission model '
                 '(walking-time limit, stayed-put share, probability outside the area, person and weather inputs); v2 = '
                 'the same agent with the original starting map. Absolute rates depend on the terrain and the 8-hour '
                 'period; the paired differences are the meaningful result. Simulated people on real terrain, not field '
                 'results.</div>')

        html(ui.section("Try it on the current scenario",
                        "Run LostTrail and a fixed search pattern on the scenario shown on the Benchmark page."))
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

        html('<div style="height:10px"></div>')
        with st.expander("Technical reference — confidence intervals, ablation, sensitivity and the "
                         "historical-records study"):
            html('<div class="lt-note" style="margin-bottom:6px">For evaluators and technical readers. Full tables are '
                 'in the report; raw per-search results are in results/.</div>')
            x1, x2, x3, x4, x5 = st.tabs(["Benchmark", "Ablation study", "Sensitivity analysis",
                                          "Historical-records study", "How it was measured"])
            with x1:
                c1, c2 = st.columns([1, 1], gap="large")
                with c1:
                    html('<div class="lt-h">Paired differences with 95 % confidence intervals</div>')
                    chart(figs.comparison_chart(summary), "ev_cmp")
                    html(f'<div class="lt-note">Extra people found per 100 searches. All intervals are clear of zero: '
                         f'against the expanding square LostTrail finds {t0["success_diff"] * 100:.1f} more '
                         f'({t0["success_diff_ci"][0] * 100:.1f} to {t0["success_diff_ci"][1] * 100:.1f}; McNemar '
                         f'p = {t0["mcnemar_p"]:.1g}, Wilcoxon p = {t0["wilcoxon_p"]:.1g}). "Model wrong" = the person '
                         f'behaved differently from what LostTrail assumed (+30 % distance).</div>')
                with c2:
                    html('<div class="lt-h">Detection curve when the model is wrong (experiment B)</div>')
                    chart(figs.detection_curves(dfs["B"], height=260), "ev_curve_b")
                rows_ = [{"Experiment": e, "Method": NAMES[k],
                          "Found": f"{summary[e]['strategies'][k]['success_rate']:.1%}",
                          "Detection AUC": f"{summary[e]['strategies'][k]['auc']:.3f}",
                          "Mean distance (km)": f"{summary[e]['strategies'][k]['mean_distance_km']:.1f}"}
                         for e in ("A", "B") for k in NAMES]
                st.dataframe(pd.DataFrame(rows_), hide_index=True, use_container_width=True)
            with x2:
                if "ablation" in summary:
                    a1, a2 = st.columns([1.3, 1], gap="large")
                    with a1:
                        chart(figs.ablation_chart(summary), "ev_abl")
                    with a2:
                        tests = {t["b"]: t for t in summary["ablation"]["tests"]}
                        html(f'<div class="lt-sub" style="margin-top:12px">Each part of the planner was switched off in '
                             f'turn and the same {n} searches were repeated. Taking walking time into account matters '
                             f'most: without it, {tests["no_travel_cost"]["success_diff"] * 100:.0f} fewer people are '
                             f'found per 100 searches. Shortlisting candidate areas by travel time (Dijkstra) adds about '
                             f'{tests["prob_only_shortlist"]["success_diff"] * 100:.0f} more. The other parts (grey) '
                             f'made no measurable difference in these tests.</div>')
            with x3:
                if sens is not None:
                    html(f'<div class="lt-sub">The same comparison with more or fewer teams, more or less time, and a '
                         f'person who behaves increasingly unlike the model ({meta["n_sensitivity"]} searches per '
                         f'point).</div>')
                    chart(figs.sensitivity_chart(sens), "ev_sens")
            with x4:
                if "history" in summary:
                    h = summary["history"]
                    html('<div class="lt-sub">Records of earlier missing-person cases could, in principle, improve the '
                         'starting map. Three kinds of records are involved, and they are never mixed up:</div>')
                    html(ui.record_kinds())
                    h1, h2 = st.columns([1.3, 1], gap="large")
                    with h1:
                        chart(figs.history_chart(h), "ev_hist")
                        html(f'<div class="lt-note">Simulation study on {h["n"]} searches in which the person behaved '
                             f'differently from the model. All records in this test were generated by the '
                             f'simulator.</div>')
                    with h2:
                        if calib:
                            html(ui.history_findings(calib, h, meta["config"]["n_teams"]))
            with x5:
                st.markdown(f"- Tuned on separate scenarios (seed {meta['dev_master_seed']}); evaluated on held-out "
                            f"scenarios (seed {meta['eval_master_seed']}).\n"
                            "- Paired design with common random numbers: only the planning method differs.\n"
                            "- McNemar's exact test (found / not found), Wilcoxon signed-rank (time to find), paired "
                            "bootstrap 95 % confidence intervals (5,000 resamples).\n"
                            "- Detection AUC = mean of (1 − t / T), with not-found scored 0.\n"
                            "- Raw per-search results are in `results/`; the report gives full tables.")

# ------------------------------------------------------------------ past incidents (real public data, context only)
@st.cache_data(show_spinner=False)
def records_summary():
    from losttrail.public_records import load, summarise
    try:
        return summarise(load())
    except Exception:
        return None


if page == "Past incidents":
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
_STEPS = [("1", "Estimate", "Where do lost people usually go? Distance from the last-seen point and the terrain give "
                           "a first map of likely places."),
          ("2", "Update", "Every search that finds nothing is evidence: that ground becomes less likely and "
                         "everywhere else a little more likely."),
          ("3", "Choose", "Each team is sent where it expects to find the person soonest: a likely place that is "
                         "also quick to reach."),
          ("4", "Coordinate", "All teams share one map, so no two teams are sent to the same ground, and each "
                             "takes the fastest route there.")]
_cards = "".join(
    f'<g transform="translate({20 + i * 285},20)"><rect width="265" height="150" rx="8" fill="#FFFFFF" '
    f'stroke="{C["line_hi"]}"/><text x="18" y="36" font-size="22" font-weight="700" fill="{C["high"]}">{n_}</text>'
    f'<text x="46" y="35" font-size="16" font-weight="700" fill="{C["ink"]}">{t_}</text>'
    f'<foreignObject x="18" y="50" width="232" height="96"><div xmlns="http://www.w3.org/1999/xhtml" '
    f'style="font:13.5px IBM Plex Sans,sans-serif;color:{C["muted"]};line-height:1.45">{d_}</div></foreignObject></g>'
    + (f'<path d="M{287 + i * 285} 95 l14 0" stroke="{C["muted"]}" stroke-width="1.6" marker-end="url(#a)"/>'
       if i < 3 else "")
    for i, (n_, t_, d_) in enumerate(_STEPS))
LOOP_SVG = (f'<svg viewBox="0 0 1160 222" width="100%" role="img" aria-label="How LostTrail works in four steps" '
            f'style="font-family:IBM Plex Sans,sans-serif;max-width:1240px"><defs><marker id="a" viewBox="0 0 10 10" '
            f'refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" '
            f'fill="{C["muted"]}"/></marker></defs>{_cards}<path d="M1010 172 V204 H160 V174" fill="none" '
            f'stroke="{C["muted"]}" stroke-width="1.4" stroke-dasharray="4 4" marker-end="url(#a)"/>'
            f'<text x="585" y="218" font-size="12" fill="{C["muted"]}" text-anchor="middle">teams search as they walk — '
            f'every result feeds back into the map</text></svg>')

if page == "Method":
    html(ui.section("How LostTrail works",
                    "LostTrail keeps a map of where the missing person could be, learns from every search, and tells "
                    "each team where to look next. It only ever sees search results — never the person’s true "
                    "location."))
    html(LOOP_SVG)
    html('<div class="lt-sub" style="margin:6px 0 14px;max-width:900px">On the map, <b>red</b> marks the smallest area '
         'that holds half of the probability and <b>amber</b> the next 30 %. As teams search, hatched ground shows '
         'where they have looked, and the colours move towards places that have not been searched yet.</div>')
    html(ui.section("On real terrain: the v3 mission model",
                    "The Mission page runs the same agent on real terrain around Triund. Each mission input changes "
                    "the model in one documented way; all values below are model assumptions, not measurements."))
    from losttrail import behaviour as bh
    eff = pd.DataFrame([
        {"Input": "Time since last seen, darkness, torch", "Effect": f"Walking time available = daylight hours x {bh.WALK_FRACTION['day']} + dark hours x {bh.WALK_FRACTION['night_torch']} (torch) or {bh.WALK_FRACTION['night']} (none); cells further than that in walking time get little weight"},
        {"Input": "Age group", "Effect": "Chooses the behaviour profile (child, hiker, elderly): distance distribution and terrain preferences"},
        {"Input": "Fitness", "Effect": f"Walking speed x {bh.FITNESS_SPEED['low']} / {bh.FITNESS_SPEED['average']} / {bh.FITNESS_SPEED['high']}"},
        {"Input": "Hiking experience", "Effect": f"Trail preference x {bh.EXPERIENCE_TRAIL['novice']} / {bh.EXPERIENCE_TRAIL['some']} / {bh.EXPERIENCE_TRAIL['experienced']}"},
        {"Input": "Injured", "Effect": f"Walking speed x {bh.INJURED_SPEED}; stayed-put share +{bh.STAY_INJURED}"},
        {"Input": "Warm layers or shelter", "Effect": f"In bad weather, stayed-put share +{bh.STAY_SHELTER_BAD_WEATHER}"},
        {"Input": "Bright clothing", "Effect": f"Searchers' sweep width x {bh.BRIGHT_CLOTHING_SWEEP}"},
        {"Input": "Weather (rain / fog / snow; chosen, or current conditions from Open-Meteo)", "Effect": "Walking time x " + " / ".join(f"{bh.WEATHER[w][0]}" for w in ("rain", "fog", "snow")) + "; sweep width x " + " / ".join(f"{bh.WEATHER[w][1]}" for w in ("rain", "fog", "snow")) + "; stayed-put +" + " / ".join(f"{bh.WEATHER[w][2]}" for w in ("rain", "fog", "snow"))},
        {"Input": "Roads and villages", "Effect": f"Probability x {bh.BUILT_ROAD_AFFINITY}: someone who reaches one is usually no longer missing"},
        {"Input": "Mapped area edge", "Effect": "Probability outside the 7.5 km square, from the distance model in 36 directions limited by walking time; it grows as searches inside find nothing"},
    ])
    st.dataframe(eff, hide_index=True, use_container_width=True)
    html('<div class="lt-note">Data: Copernicus DEM GLO-30 (30 m surface model), ESA WorldCover 10 m 2021 (CC BY 4.0), '
         'OpenStreetMap (ODbL). Model grid 75 x 75 cells of 100 m in UTM zone 43N. Details: docs/model_v3.md and '
         'data/regions/triund/SOURCES.md.</div>')
    with st.expander("Technical reference — equations, interactive examples and assumptions"):
        html('<div class="lt-note" style="margin-bottom:6px">For evaluators and technical readers. LostTrail is a '
             'model-based, utility-based AI agent (Bayesian belief state, expected-utility decisions, Dijkstra and A* '
             'planning).</div>')
        y1, y2, y3, y4 = st.tabs(["Belief update", "Decision rule", "Model equations", "Assumptions"])
        with y1:
            q1, q2 = st.columns([1, 1.1], gap="large")
            with q1:
                html('<div class="lt-sub"><b>An empty search is still information.</b> A cell with probability P(s) is '
                     'searched; the team would spot the person with probability p<sub>d</sub>. Nothing is found.</div>')
                ps = st.slider("Chance the person is in the searched cell, P(s)", 0.01, 0.90, 0.20, 0.01)
                pd_ = st.slider("Chance the search would spot them if they were there, pd", 0.05, 0.95, 0.50, 0.05)
            with q2:
                denom = 1 - ps * pd_
                st.latex(r"P'(s)=\frac{P(s)(1-p_d)}{1-P(s)\,p_d}\qquad P'(c)=\frac{P(c)}{1-P(s)\,p_d}")
                html(f'<div class="lt-calc">P(not found) = 1 − {ps:.2f} × {pd_:.2f} = <span class="hl">{denom:.3f}</span>'
                     f'<br>new chance for that cell = {ps:.2f} × {1 - pd_:.2f} / {denom:.3f} = '
                     f'<span class="hl">{ps * (1 - pd_) / denom:.3f}</span><br>every other cell × '
                     f'<span class="hl">{1 / denom:.3f}</span></div>')
                st.markdown("Cumulative probability of success and belief entropy:")
                st.latex(r"POS=1-\prod_k\bigl(1-P_k(s_k)\,p_d(s_k)\bigr)\qquad H=-\sum_c P(c)\log_2 P(c)")
        with y2:
            html('<div class="lt-sub"><b>Close and likely beats far and likely.</b> LostTrail picks the higher expected '
                 'detection per minute of walking, summed along the A* path because teams search as they walk.</div>')
            u = {}
            for name, d in (("A", (0.08, 0.5, 10.0)), ("B", (0.12, 0.3, 30.0))):
                cA, cB, cC, _ = st.columns([1, 1, 1, 2])
                p_ = cA.number_input(f"Chance {name}", 0.001, 1.0, d[0], 0.01, key=f"mp{name}")
                q_ = cB.number_input(f"Spot prob. {name}", 0.05, 0.95, d[1], 0.05, key=f"mq{name}")
                t_ = cC.number_input(f"Walk min {name}", 1.0, 300.0, d[2], 1.0, key=f"mt{name}")
                u[name] = p_ * q_ / t_
            best = max(u, key=u.get)
            html(f'<div class="lt-calc" style="max-width:640px">A: {u["A"] * 6000:.2f} % per hour · B: '
                 f'{u["B"] * 6000:.2f} % per hour → send the team to <span class="hl">{best}</span></div>')
            st.latex(r"U=\frac{\sum_{x\in\text{path}}\tilde P(x)\,p_d(x)}{T_{A^*}(\text{path})}")
            st.markdown("Without travel costs, searching the cell with the highest P·pd / cost is provably optimal "
                        "(Blackwell). With travel the problem is NP-hard, so a myopic utility rule with path "
                        "lookahead is used.")
        with y3:
            e1, e2 = st.columns(2, gap="large")
            with e1:
                st.markdown("**Starting map** — distance from the last-seen point (lognormal, per profile) times "
                            "terrain preferences (trails, streams, steep ground), on reachable cells:")
                st.latex(r"P_0(c)=\tfrac{1}{Z}\,\frac{f(r_c)}{2\pi r_c}\,A(c)\,R(c)")
                st.markdown("**Optional historical records** — blended with shrinkage so a few records cannot dominate:")
                st.latex(r"P_0=(1-w)\,P_{\text{model}}+w\,P_{\text{hist}},\quad w=w_{\max}\frac{n}{n+20}")
                st.markdown("**Detection** (Koopman), sweep width W by vegetation (open 0.80, forest 0.50, dense 0.30):")
                st.latex(r"p_d=1-e^{-WL/A}")
            with e2:
                st.markdown("**Team coordination** — cells another team will search count only with what will remain:")
                st.latex(r"\tilde P(x)=P(x)\,(1-p_d(x))")
                st.markdown("**Candidates** — one Dijkstra run gives walking time T to every cell:")
                st.latex(r"\operatorname{top}_K(\tilde P p_d)\cup\operatorname{top}_K(\tilde P p_d/T)")
                st.markdown("**Routes** — A* with Tobler's hiking speed and an admissible octile heuristic:")
                st.latex(r"v=6e^{-3.5(\tan\theta+0.05)}\ \text{km/h},\quad h(n)=t_{\min}\,d_{\text{octile}}(n)")
            st.markdown("**Map squares** are 500 m × 500 m; a square's percentage is the exact sum of the cell "
                        "probabilities inside it. The red area is the smallest set of cells holding 50 % of the "
                        "probability; amber brings the total to 80 %. **Termination:** person found, time used, "
                        "cumulative POS ≥ 0.95, or no useful action.")
        with y4:
            st.markdown("- **PEAS** — Performance: chance of finding the person in time, time to find, distance. "
                        "Environment: 50 × 50 grid of 100 m cells with a hidden, stationary person. Actuators: move each "
                        "team one cell (entering a cell searches it). Sensors: team positions, found / not found, the "
                        "terrain map.\n"
                        "- **Environment**: partially observable, stochastic, sequential, static, discrete.\n"
                        "- The person does not move; there are no false positives; search passes are independent.\n"
                        "- The map is known perfectly and is synthetic; profile parameters are illustrative.\n"
                        "- The person is assumed to be inside the 5 km area (in real NYS data 28 % were found outside "
                        "the planned search area).\n"
                        "- The distance model gives the last-seen square itself a low chance; a real deployment would "
                        "add an explicit “stayed put” probability.\n"
                        "- Decisions are greedy (myopic), not globally optimal.")
