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


def headline(sim):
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
    return _md(f"""
    <div class="lt-headline">The person is most likely within the <b>{s['n_high']} red squares</b>
      ({s['area_high_km2']:.1f} km²) around <span class="lt-ref">{lkp_ref}</span> — together a
      <b>{s['mass_high'] * 100:.0f} %</b> chance.</div>
    <div class="lt-sub">{sub}</div>""")


def assignments(sim):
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
    note = ("Each team goes where it expects to find the person soonest: a likely square that is close by, "
            "not simply the most likely square." if sim.agent.name == "bayesian"
            else "Teams follow a fixed search pattern (comparison mode, set in Settings).")
    return _md(f'<div class="lt-list">{"".join(rows)}</div><div class="lt-note" style="margin-top:6px">{note}</div>')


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


def square_detail(row):
    cls = ["Low", "Medium", "High"][row["cls"]]
    change = row["p"] - row["p0"]
    trend = "unchanged" if abs(change) < 0.0005 else (f"up {change * 100:.1f} points" if change > 0
                                                       else f"down {abs(change) * 100:.1f} points")
    return _md(f"""<div class="lt-headline" style="font-size:1rem">Square <span class="lt-ref">{row['ref']}</span> —
        <b>{row['p'] * 100:.1f} %</b> chance · {cls} priority</div>
        <div class="lt-sub">{row['dist_km']:.1f} km {row['dir']} of the last-seen point · {row['forest'] * 100:.0f} %
        woodland · {row['searched'] * 100:.0f} % already searched · {trend} since the search began
        (was {row['p0'] * 100:.1f} %).</div>""")


def legend(style):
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


def history_note(summary, dataset_label, synthetic):
    if summary is None:
        return ""
    if summary.n_used == 0:
        return '<div class="lt-callout warn">Historical records: none usable — the map uses the behaviour model only.</div>'
    kind = ("<b>synthetic demonstration records, not real incidents</b>" if synthetic
            else f"{summary.n_verified} of {summary.n_used} marked verified")
    pooled = " (all profiles pooled)" if summary.pooled else ""
    return _md(f"""<div class="lt-callout{' warn' if synthetic else ''}">Historical records: {summary.n_used}
        incidents{pooled} from {escape(dataset_label)} — {kind}. Median distance travelled {summary.median_km:.1f} km.
        They shape <b>{summary.weight * 100:.0f} %</b> of the starting map; the rest comes from the behaviour model.</div>""")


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
