"""Plain-language HTML pieces for the search console (pure functions; render with st.markdown(..., unsafe_allow_html=True))."""
from html import escape

import numpy as np

from losttrail.belief import containment_area_km2
from losttrail.pathfinding import step_cost
from losttrail.regions import priority_summary, ref, segment_of, segment_probs

from .theme import C, NAMES

STATUS = {None: ("Searching", C["navy"]), "FOUND": ("Person found", C["green"]),
          "TIME_EXHAUSTED": ("Search time used up", C["red"]), "AREA_CLEARED": ("Area searched thoroughly", C["medium"]),
          "NO_USEFUL_ACTION": ("Teams stood down", C["grey"])}


def fmt_prob(p):
    pct = p * 100
    if pct >= 10:
        return f"{pct:.0f} %"
    if pct >= 0.01:
        return f"{pct:.2f} %"
    return f"{pct:.1e} %"


def fmt_rate(u_per_min):
    return f"{u_per_min * 6000:.2f} %/h"


def fmt_minutes(m):
    m = float(m)
    if m < 60:
        return f"{m:.0f} min"
    return f"{int(m // 60)} h {int(round(m % 60)):02d} min"


def _md(html):
    return " ".join(line.strip() for line in html.strip().splitlines())


def brand():
    return _md('<div class="lt-top"><div class="lt-word">Lost<span>Trail</span></div>'
               '<div class="lt-desc">Search planning for missing people in wild terrain</div></div>')


def elapsed(sim):
    return sim.found_time if sim.outcome == "FOUND" else min(sim.t, sim.cfg.t_max)


def status_block(sim):
    label, color = STATUS[sim.outcome]
    e = elapsed(sim)
    return _md(f"""
    <div class="lt-clock"><span class="lt-status" style="color:{color}"><i style="background:{color}"></i>{label}</span>
      <span><b>{fmt_minutes(e)}</b> of {sim.cfg.t_max / 60:.0f} h</span></div>
    <div class="lt-track" role="progressbar" aria-label="search time used" aria-valuenow="{e / sim.cfg.t_max * 100:.0f}">
      <span style="width:{min(e / sim.cfg.t_max, 1) * 100:.1f}%"></span></div>""")


def headline(sim, view="priority"):
    """The one sentence a coordinator needs: where the person most likely is, and how sure we are."""
    km = sim.cfg.cell_m / 1000
    lkp_ref = ref(*segment_of(sim.scenario.terrain.lkp))
    if sim.outcome == "FOUND":
        f = (sim.trace[-1]["r"], sim.trace[-1]["c"])
        return _md(f'<div class="lt-headline">The person was found in square <span class="lt-ref">{ref(*segment_of(f))}'
                   f'</span> after <b>{fmt_minutes(sim.found_time)}</b>.</div>')
    s = priority_summary(sim.agent.belief.p, km)
    pos = sim.agent.belief.pos_cum
    sub = ("Teams have not started searching yet." if len(sim.trace) <= 1 else
           f"Searching so far would have found the person with a <b>{pos * 100:.0f} %</b> chance. Each empty search "
           f"moves the estimate towards ground that has not been searched.")
    if view == "3d":
        area = containment_area_km2(sim.agent.belief.p, 0.5, km)
        return _md(f"""<div class="lt-headline">Half of the probability lies inside the <b>red area</b>
          ({area:.1f} km²) around the last-seen point in <span class="lt-ref">{lkp_ref}</span>; the amber area holds
          the next 30 %.</div><div class="lt-sub">{sub}</div>""")
    return _md(f"""
    <div class="lt-headline">The person is most likely within the <b>{s['n_high']} red squares</b>
      ({s['area_high_km2']:.1f} km²) around <span class="lt-ref">{lkp_ref}</span> — together a
      <b>{s['mass_high'] * 100:.0f} %</b> chance.</div>
    <div class="lt-sub">{sub}</div>""")


def mission_line(profile, teams, lkp_ref, moved=False):
    return _md(f'<div class="lt-mission"><b>{str(profile).title()}</b> · {teams} team{"s" if teams != 1 else ""} · '
               f'last seen <span class="lt-ref">{lkp_ref}</span>{" (moved)" if moved else ""}</div>')


def recommendation(sim):
    """One sentence on what to do next, taken from the agent's current assignments (nothing is invented)."""
    if sim.outcome == "FOUND":
        return ""
    if sim.done:
        return '<div class="lt-rec">The search time is used up. Consider more time, more teams or a wider area.</div>'
    t, seg_p, best = sim.scenario.terrain, segment_probs(sim.agent.belief.p), None
    for i, pos in enumerate(sim.agent.pos):
        target, path = sim.agent.targets[i], sim.agent.paths[i]
        if not sim.active[i] or target is None or not path:
            continue
        eta, prev = 0.0, pos
        for cell in path:
            eta += step_cost(t, prev, cell)
            prev = cell
        if best is None or eta < best[1]:
            best = (i, eta, segment_of(target))
    if best is None:
        return ""
    i, eta, seg = best
    if sim.agent.name != "bayesian":
        return (f'<div class="lt-rec">Fixed pattern (comparison mode): Team {i + 1} continues to '
                f'<span class="lt-ref">{ref(*seg)}</span>.</div>')
    return _md(f"""<div class="lt-rec">Next, <b>Team {i + 1}</b> searches towards <span class="lt-ref">{ref(*seg)}</span>
        — {seg_p[seg] * 100:.1f} % chance, {eta:.0f} min walk. Teams go where they expect to find the person soonest:
        likely ground that is quick to reach.</div>""")


def assignments(sim, note=True):
    t = sim.scenario.terrain
    seg_p = segment_probs(sim.agent.belief.p)
    rows = []
    for i, pos in enumerate(sim.agent.pos):
        target, path = sim.agent.targets[i], sim.agent.paths[i]
        if sim.done or not sim.active[i] or target is None or not path:
            rows.append(f'<span class="k">Team {i + 1}</span><span class="m">'
                        f'{"standing down" if sim.done else "choosing next area"}</span><span class="v"></span>')
            continue
        eta, prev = 0.0, pos
        for cell in path:
            eta += step_cost(t, prev, cell)
            prev = cell
        seg = segment_of(target)
        rows.append(f'<span class="k">Team {i + 1}</span><span class="m">to <span class="lt-ref">{ref(*seg)}</span> · '
                    f'{seg_p[seg] * 100:.1f} % chance</span><span class="v">{eta:.0f} min walk</span>')
    note_text = ("Each team goes where it expects to find the person soonest: a likely square that is close by, "
            "not simply the most likely square." if sim.agent.name == "bayesian"
            else "Teams follow a fixed search pattern (comparison mode, set in Settings).")
    extra = f'<div class="lt-note" style="margin-top:6px">{note_text}</div>' if note else ""
    return _md(f'<div class="lt-list">{"".join(rows)}</div>{extra}')


def snapshot(sim):
    return {"t": elapsed(sim), "seg": segment_probs(sim.agent.belief.p).copy(),
            "cells": len({(s["r"], s["c"]) for s in sim.trace})}


def what_changed(before, sim):
    if before is None or sim.outcome == "FOUND":
        return ""
    after = snapshot(sim)
    dt = after["t"] - before["t"]
    if dt <= 0.5:
        return ""
    km2 = (after["cells"] - before["cells"]) * (sim.cfg.cell_m / 1000) ** 2
    d = after["seg"] - before["seg"]
    n = d.shape[1]
    lo, hi = divmod(int(np.argmin(d)), n), divmod(int(np.argmax(d)), n)
    return _md(f"""<div class="lt-sub">In the last <b>{fmt_minutes(dt)}</b> the teams searched another
        <b>{km2:.2f} km²</b> without finding the person. Square <span class="lt-ref">{ref(*lo)}</span> dropped by
        {abs(d[lo]) * 100:.1f} points to {after['seg'][lo] * 100:.1f} %; unsearched squares gained, for example
        <span class="lt-ref">{ref(*hi)}</span> (now {after['seg'][hi] * 100:.1f} %).</div>""")


def square_detail(row, is_lkp=False, spot_cum=None):
    cls = ["Low", "Medium", "High"][row["cls"]]
    change = row["p"] - row["p0"]
    trend = "unchanged" if abs(change) < 0.0005 else (f"up {change * 100:.1f} points" if change > 0
                                                       else f"down {abs(change) * 100:.1f} points")
    return _md(f"""<div class="lt-headline" style="font-size:1rem">Square <span class="lt-ref">{row['ref']}</span> —
        <b>{row['p'] * 100:.1f} %</b> chance · {cls} priority</div>
        <div class="lt-sub">{_where(row)} · {row['forest'] * 100:.0f} %
        woodland · {row['searched'] * 100:.0f} % already searched · {trend} since the search began
        (was {row['p0'] * 100:.1f} %).{_spot(spot_cum)}{LKP_NOTE if is_lkp else ""}</div>""")


def _where(row):
    if row["dir"] == "here" or row["dist_km"] < 0.05:
        return "Contains the last-seen point"
    return f"{row['dist_km']:.1f} km {row['dir']} of the last-seen point"


def _spot(cum):
    if cum is None:
        return ""
    area = "red (high-probability)" if cum <= 0.5 else "amber (medium-probability)" if cum <= 0.8 else "unshaded (lower-probability)"
    return f" The spot you clicked is in the {area} area."


LKP_NOTE = (" <br>This is the last-seen square. Its chance is modest because people rarely stay exactly where they "
            "were last seen; the model spreads the probability outwards.")


def legend(style):
    if style == "3d":
        return ('<div class="lt-note" style="margin-top:6px">The shading is computed from the model’s probability for '
                'every 100 m cell and animates as each search result arrives. Contour lines are 50 m apart; height is '
                'exaggerated for readability. Hover for a square’s exact chance, click to inspect it.</div>')
    if style == "priority":
        items = [("background:rgba(194,65,12,.42)", "High priority — together 50 % of the chance"),
                 ("background:rgba(232,162,58,.32)", "Medium — the next 30 %"),
                 ("background:transparent", "Low — the remaining 20 %")]
    else:
        items = [("background:linear-gradient(90deg,rgba(254,217,118,.6),rgba(227,26,28,.7),rgba(128,0,38,.8))",
                  "Chance per 100 m cell (darker = more likely)")]
    items += [(f"background:{C['ink']};transform:rotate(45deg);width:10px;height:10px", "Last seen"),
              (f"background:{C['navy']};border-radius:50%", "Search team"),
              ("background:rgba(31,58,95,.25)", "Searched ground")]
    spans = "".join(f'<span><i style="{s}"></i>{escape(t)}</span>' for s, t in items)
    return (f'<div class="lt-legend">{spans}</div><div class="lt-note" style="margin-top:4px">Squares are 500 m × 500 m. '
            f'Each percentage is the model\'s probability added up over the square, so all squares together make '
            f'100 %. Hover over or click a square for details.</div>')


def section(title, desc=""):
    d = f'<div class="d">{desc}</div>' if desc else ""
    return _md(f'<div class="lt-section"><div class="t">{title}</div>{d}</div>')


def figures_row(items):
    cells = "".join(f'<div><div class="n" style="color:{c}">{v}</div><div class="l">{l}</div></div>' for v, l, c in items)
    return f'<div class="lt-figure">{cells}</div>'


def verdict(sa, sb):
    na, nb = NAMES[sa.agent.name], NAMES[sb.agent.name]
    fa, fb = sa.outcome == "FOUND", sb.outcome == "FOUND"
    if fa and fb:
        fast, slow = (sa, sb) if sa.found_time <= sb.found_time else (sb, sa)
        return (f"Both found the person; {NAMES[fast.agent.name]} was {fmt_minutes(slow.found_time - fast.found_time)} "
                f"faster ({na}: {fmt_minutes(sa.found_time)}, {nb}: {fmt_minutes(sb.found_time)}).")
    if fa or fb:
        win, lose = (sa, sb) if fa else (sb, sa)
        return (f"{NAMES[win.agent.name]} found the person after {fmt_minutes(win.found_time)}; "
                f"{NAMES[lose.agent.name]} did not within {win.cfg.t_max / 60:.0f} hours.")
    return "Neither found the person within the search time in this scenario."


HIST_OPTIONS = {"off": "None — use the behaviour model only",
                "demo": "Synthetic demo records — invented, not real incidents",
                "upload": "My own records — upload a CSV file"}
FINDING = ("In our tests, records like these made the starting map better calibrated but did not help teams "
           "find people sooner.")


def history_note(summary, label, mode, waiting_for_file=False):
    """Side-panel note whenever historical records are switched on. The record type is always named first."""
    if mode == "off":
        return ""
    if waiting_for_file:
        return ('<div class="lt-callout"><span class="lt-badge">Your records</span> No file uploaded yet — open '
                'Settings to upload a CSV. Until then the map uses the behaviour model only.</div>')
    if summary is None or summary.n_used == 0:
        return ('<div class="lt-callout warn">Historical records: none usable — the map uses the behaviour model '
                'only.</div>')
    used = (f"All {summary.n_used} records used (too few matched this profile)" if summary.pooled else
            f"{summary.n_used} of {summary.n_records} records used (those matching this profile)")
    if mode == "demo":
        head = '<span class="lt-badge warn">Synthetic demo data</span> These records were invented to demonstrate ' \
               'the feature. <b>They are not real incidents.</b>'
    else:
        head = (f'<span class="lt-badge">Your uploaded records</span> {escape(label)}: {summary.n_verified} of '
                f'{summary.n_used} marked verified by you — LostTrail cannot check them.')
    return _md(f"""<div class="lt-callout{' warn' if mode == 'demo' else ''}">{head}<br>{used};
        median distance travelled {summary.median_km:.1f} km. They shape <b>{summary.weight * 100:.0f} %</b> of the
        starting map; the rest comes from the behaviour model. {FINDING}</div>""")


def record_kinds():
    cards = [
        ("Real public records", "Not used on this map",
         'The international lost-person database (ISRID, <a href="https://dbs-sar.com/SAR_Research/ISRID.htm">dbS '
         'Productions</a>) is not public. New York State publishes <a href="https://data.ny.gov/d/u6hu-h7p5">Forest '
         'Ranger search-and-rescue missions</a> (6,779 cases, 2012–2025) with found locations, but the last-seen point '
         'only as a place name, so distance travelled cannot be worked out. In that data 28 % of people were found '
         'outside the planned search area. LostTrail\'s terrain is synthetic, so no real records apply to it.'),
        ("Synthetic demo records", "Invented for demonstration",
         "42 made-up cases that show how the feature works. They are labelled as not real wherever they appear "
         "and are never presented as evidence."),
        ("Your own records", "Uploaded CSV",
         "A team can upload its own past cases (last-seen and found coordinates, or distance travelled). LostTrail "
         "uses only the distance travelled, cannot verify the records, and limits how much they can change the map."),
    ]
    out = "".join(f'<div class="lt-kind"><div class="t">{t}</div><div class="s">{s_}</div><div class="d">{d}</div></div>'
                  for t, s_, d in cards)
    return f'<div class="lt-kinds">{out}</div>'


def history_findings(calib, hist, n_teams):
    tests = {t["b"]: t for t in hist["tests"]}
    worst = tests["history_200"]
    changes = [-t["success_diff"] * 100 for t in hist["tests"]]
    return _md(f"""<div class="lt-sub"><b>What our tests showed</b></div>
        <div class="lt-sub" style="margin-top:6px"><b>✓ The starting map became more accurate.</b> With 200 simulated
        records reflecting how people really behaved, the person was inside the red squares
        {calib['history_200']['person_in_high_priority'] * 100:.0f} % of the time, against
        {calib['model_only']['person_in_high_priority'] * 100:.0f} % without them (a perfectly calibrated map would
        give 50 %).</div>
        <div class="lt-sub" style="margin-top:6px"><b>✗ Teams did not find people sooner.</b> Every variant found
        the same number of people or fewer ({min(changes):+.1f} to {max(changes):+.1f} per 100 searches); with 200
        records the drop was clear ({-worst['success_diff'] * 100:.1f}, 95 % CI {-worst['success_diff_ci'][1] * 100:.1f}
        to {-worst['success_diff_ci'][0] * 100:.1f}). The likely area spread further than {n_teams} teams can cover
        in the time available.</div>
        <div class="lt-note" style="margin-top:8px">That is why historical records are optional, capped and off by
        default.</div>""")


def technical_details(sim):
    b, cfg = sim.agent.belief, sim.cfg
    km = cfg.cell_m / 1000
    rows = [("Cumulative probability of success (POS)", f"{b.pos_cum * 100:.2f} %"),
            ("Belief entropy", f"{b.entropy:.2f} bits (max 11.29)"),
            ("50 % / 90 % containment area", f"{containment_area_km2(b.p, 0.5, km):.1f} / "
                                              f"{containment_area_km2(b.p, 0.9, km):.1f} km²"),
            ("Largest cell probability", fmt_prob(b.max_p)),
            ("Searches incl. revisits / distinct cells",
             f"{len(sim.trace)} / {len({(s['r'], s['c']) for s in sim.trace})}")]
    out = "".join(f'<span class="m">{k}</span><span></span><span class="v">{v}</span>' for k, v in rows)
    dec = sim.agent.last_decision
    table = ""
    if dec and "U" in dec[0]:
        trs = "".join(f"<tr><td>{i + 1}</td><td>{d['cell'][0]},{d['cell'][1]}</td><td>{fmt_prob(d['P'])}</td>"
                      f"<td>{d['pd']:.2f}</td><td>{d['T']:.1f}</td><td>{fmt_rate(d['U'])}</td></tr>"
                      for i, d in enumerate(dec[:6]))
        table = (f'<div class="lt-note" style="margin:10px 0 4px">Latest decision (team {dec[0]["team"] + 1}): candidate '
                 f'cells ranked by utility U = Σ P·pd along the A* path ÷ walking time.</div>'
                 f'<table style="width:100%;font-size:.8rem;font-family:IBM Plex Mono,monospace"><tr><th>#</th>'
                 f'<th>cell</th><th>P</th><th>pd</th><th>min</th><th>U</th></tr>{trs}</table>')
    return f'<div class="lt-list">{out}</div>{table}'


def situation(sim):
    """Three plain figures under the headline: likely area, ground covered, chance found so far."""
    km = sim.cfg.cell_m / 1000
    p = sim.agent.belief.p
    reach = sim.scenario.terrain.reachable.sum() * km ** 2
    searched = len({(s["r"], s["c"]) for s in sim.trace}) * km ** 2
    items = [(f"{containment_area_km2(p, 0.5, km):.1f} km²", "holds half the probability"),
             (f"{searched:.1f} km²", f"searched of {reach:.0f} km²"),
             (f"{sim.agent.belief.pos_cum * 100:.0f} %", "chance found by now")]
    cells = "".join(f'<div><div class="n">{v}</div><div class="l">{l}</div></div>' for v, l in items)
    return f'<div class="lt-mini">{cells}</div>'
