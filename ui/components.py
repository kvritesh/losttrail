"""Small HTML components and number formatting (pure functions; render with st.markdown(..., unsafe_allow_html=True))."""
from html import escape

from losttrail.belief import containment_area_km2
from losttrail.pathfinding import step_cost

from .theme import C, NAMES, STATUS, TEAM_COLORS

COMPASS_SVG = f"""<svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true">
<circle cx="17" cy="17" r="15.5" fill="none" stroke="{C['border_hi']}" stroke-width="1.5"/>
<circle cx="17" cy="17" r="10" fill="none" stroke="{C['border']}" stroke-width="1" stroke-dasharray="2 3"/>
<path d="M17 4 L20.5 17 L17 30 L13.5 17 Z" fill="{C['accent']}" opacity=".95"/>
<path d="M17 17 L20.5 17 L17 30 L13.5 17 Z" fill="{C['text']}" opacity=".35"/>
<circle cx="17" cy="17" r="2.2" fill="{C['bg']}"/></svg>"""


# ---------- formatting ----------

def fmt_prob(p):
    """Probability as a readable percentage (0.00126 -> '0.13 %')."""
    pct = p * 100
    if pct >= 10:
        return f"{pct:.0f} %"
    if pct >= 0.01:
        return f"{pct:.2f} %"
    return f"{pct:.1e} %"


def fmt_rate(u_per_min):
    """Utility (detection probability per minute) as percent per hour."""
    return f"{u_per_min * 6000:.2f} %/h"


def fmt_minutes(m):
    m = float(m)
    if m < 60:
        return f"{m:.0f} min"
    return f"{int(m // 60)} h {int(round(m % 60)):02d} min"


def _md(html):
    """Collapse indentation so Markdown never treats component HTML as a code block."""
    return " ".join(line.strip() for line in html.strip().splitlines())


# ---------- components ----------

def status_pill(outcome):
    label, color = STATUS[outcome]
    return (f'<span class="lt-pill" style="color:{color};background:{color}1F;border:1px solid {color}55">'
            f'<span class="dot" style="background:{color}"></span>{label}</span>')


def header(seed, profile, n_teams, t_max, mismatch):
    chips = [f"Scenario <b>#{seed}</b>", f"Profile <b>{profile}</b>", f"Teams <b>{n_teams}</b>",
             f"Budget <b>{t_max / 60:.0f} h</b>", "Model <b>" + ("mismatch +30 %" if mismatch else "nominal") + "</b>"]
    return _md(f"""
    <div class="lt-header">
      <div class="lt-brand">{COMPASS_SVG}
        <div><div class="name">LostTrail</div>
        <div class="tag">Bayesian search &amp; rescue planning console</div></div>
      </div>
      <div class="lt-chips">{''.join(f'<span class="lt-chip">{c}</span>' for c in chips)}</div>
    </div>""")


def mission_card(sim):
    b, cfg = sim.agent.belief, sim.cfg
    elapsed = sim.found_time if sim.outcome == "FOUND" else min(sim.t, cfg.t_max)
    frac_t = min(elapsed / cfg.t_max, 1.0)
    found_line = ""
    if sim.outcome == "FOUND":
        found_line = f'<div class="lt-label" style="color:{C["green"]}">Found at {fmt_minutes(sim.found_time)} into the mission</div>'
    return _md(f"""
    <div class="lt-card">
      <div class="lt-row"><h4 style="margin:0">Mission status</h4>{status_pill(sim.outcome)}</div>
      <div style="height:10px"></div>
      <div class="lt-row"><span class="lt-label">Mission clock</span>
        <span class="lt-big">{fmt_minutes(elapsed)} <small>/ {cfg.t_max / 60:.0f} h</small></span></div>
      <div class="lt-bar" role="progressbar" aria-label="mission time" aria-valuenow="{frac_t * 100:.0f}">
        <span style="width:{frac_t * 100:.1f}%;background:{C['blue']}"></span></div>
      <div class="lt-row"><span class="lt-label" title="Probability that the person would have been found by now,
        according to the agent's own model: 1 − Π(1 − P·pd)">Probability of success so far ⓘ</span>
        <span class="lt-big">{b.pos_cum * 100:.1f}<small> %</small></span></div>
      <div class="lt-bar"><span style="width:{min(b.pos_cum, 1) * 100:.1f}%;background:{C['accent']}"></span></div>
      {found_line}
    </div>""")


def kpi_grid(sim):
    b, cfg = sim.agent.belief, sim.cfg
    cell_km = cfg.cell_m / 1000
    total = sim.scenario.terrain.reachable.sum() * cell_km ** 2
    a50 = containment_area_km2(b.p, 0.5, cell_km)
    a90 = containment_area_km2(b.p, 0.9, cell_km)
    searched = len({(s["r"], s["c"]) for s in sim.trace})
    items = [
        ("50 % area", f"{a50:.1f} km²", "holds half the probability",
         "Smallest set of cells that together contain 50 % of the belief. Shrinks as evidence accumulates."),
        ("90 % area", f"{a90:.1f} km²", f"of {total:.0f} km² reachable",
         "Smallest set of cells that together contain 90 % of the belief."),
        ("Belief entropy", f"{b.entropy:.2f} bits", "max 11.3 bits (uniform)",
         "Shannon entropy H = −Σ P log₂ P of the belief map: overall uncertainty."),
        ("Cells searched", f"{searched}", f"{searched * cell_km ** 2:.1f} km² · {len(sim.trace)} searches",
         "Distinct cells searched so far (and total searches, including revisits)."),
    ]
    cards = "".join(f'<div class="lt-kpi" title="{escape(tip)}"><div class="k">{k}</div><div class="v">{v}</div>'
                    f'<div class="s">{s}</div></div>' for k, v, s, tip in items)
    return f'<div class="lt-kpis">{cards}</div>'


def inspector(sim, max_rows=5):
    dec = sim.agent.last_decision
    if not dec:
        body = '<div class="lt-label">Advance the mission to see the agent\'s first decision.</div>'
    elif "U" not in dec[0]:
        d = dec[0]
        body = (f'<div class="lt-label">Fixed pattern — {escape(d["rule"])} → cell '
                f'<b style="font-family:monospace;color:{C["text"]}">{d["cell"]}</b>.<br>'
                f'The belief map is tracked for comparison but ignored when choosing.</div>')
    else:
        team = dec[0]["team"]
        umax = max(d["U"] for d in dec) or 1.0
        rows = []
        for i, d in enumerate(dec[:max_rows]):
            col = TEAM_COLORS[team] if i == 0 else C["slate"]
            rows.append(
                f'<div class="rank {"on" if i == 0 else ""}">{i + 1}</div>'
                f'<div><div class="cell">cell {d["cell"][0]},{d["cell"][1]}</div>'
                f'<div class="meta">P {fmt_prob(d["P"])} · pd {d["pd"]:.2f} · {d["T"]:.1f} min</div></div>'
                f'<div class="u" title="expected detection probability per hour along the A* path">{fmt_rate(d["U"])}</div>'
                f'<div class="ubar"><span style="width:{d["U"] / umax * 100:.1f}%;background:{col}"></span></div>')
        body = (f'<div class="lt-label" style="margin-bottom:8px">Latest decision for '
                f'<b style="color:{TEAM_COLORS[team]}">Team {team + 1}</b>. Each row: probability · detection '
                f'probability · walking time → utility (expected detection per hour).</div><div class="lt-insp">{"".join(rows)}</div>'
                f'<div class="lt-note">U = Σ P·pd along the A* path ÷ travel time. The most probable cell is '
                f'not always chosen — distance matters.</div>')
    return _md(f'<div class="lt-card"><h4>Why this decision?</h4>{body}</div>')


def compact_stats(sim):
    b, cfg = sim.agent.belief, sim.cfg
    elapsed = sim.found_time if sim.outcome == "FOUND" else min(sim.t, cfg.t_max)
    a90 = containment_area_km2(b.p, 0.9, cfg.cell_m / 1000)
    items = [("Clock", fmt_minutes(elapsed)), ("POS", f"{b.pos_cum * 100:.1f} %"), ("90 % area", f"{a90:.1f} km²"),
             ("Searched", f"{len({(s['r'], s['c']) for s in sim.trace})} cells")]
    cards = "".join(f'<div class="lt-kpi" style="cursor:default"><div class="k">{k}</div><div class="v" '
                    f'style="font-size:1.05rem">{v}</div></div>' for k, v in items)
    return f'<div class="lt-kpis" style="grid-template-columns:repeat(4,minmax(0,1fr))">{cards}</div>'


def team_roster(sim):
    t = sim.scenario.terrain
    rows = []
    for i, pos in enumerate(sim.agent.pos):
        path = sim.agent.paths[i]
        eta, prev = 0.0, pos
        for cell in path:
            eta += step_cost(t, prev, cell)
            prev = cell
        target = sim.agent.targets[i]
        state = "mission ended" if sim.done else "standing by" if not sim.active[i] else (
            f"→ <b>{target[0]},{target[1]}</b> · {eta:.0f} min" if target and path else "deciding")
        rows.append(f'<div class="lt-team"><span class="badge" style="background:{TEAM_COLORS[i]}">{i + 1}</span>'
                    f'<span>at <b>{pos[0]},{pos[1]}</b></span><span>{state}</span></div>')
    return _md(f'<div class="lt-card"><h4>Teams</h4>{"".join(rows)}</div>')


def legend(items):
    """items: list of (label, css_color, shape) with shape in {'sq','dot','line','star'}."""
    out = []
    for label, color, shape in items:
        style = {"sq": "", "dot": "border-radius:50%;", "line": "height:3px;border-radius:2px;",
                 "ring": f"background:transparent;border:2px solid {color};border-radius:50%;"}.get(shape, "")
        bg = "" if shape == "ring" else f"background:{color};"
        out.append(f'<span><i style="{bg}{style}"></i>{escape(label)}</span>')
    return f'<div class="lt-legend">{"".join(out)}</div>'


def section(eyebrow, title, desc=""):
    d = f'<div class="desc">{desc}</div>' if desc else ""
    return _md(f'<div class="lt-section"><div class="eyebrow">{eyebrow}</div><div class="title">{title}</div>{d}</div>')


def stat_card(label, value, sub, color):
    return _md(f'<div class="lt-stat"><div class="k">{label}</div><div class="v" style="color:{color}">{value}</div>'
               f'<div class="s">{sub}</div></div>')


def verdict(sa, sb):
    """Factual one-line comparison of two simulations of the same scenario."""
    na, nb = NAMES[sa.agent.name], NAMES[sb.agent.name]
    if not (sa.done and sb.done):
        t = min(sa.t, sb.t)
        lead = sa.agent.belief.pos_cum - sb.agent.belief.pos_cum
        who = na if lead >= 0 else nb
        return (f"Mission in progress ({fmt_minutes(t)}).",
                f"{who} has covered {abs(lead) * 100:.1f} percentage points more probability so far.")
    fa, fb = sa.outcome == "FOUND", sb.outcome == "FOUND"
    if fa and fb:
        faster, slower = (sa, sb) if sa.found_time <= sb.found_time else (sb, sa)
        gap = slower.found_time - faster.found_time
        return (f"Both found the person; {NAMES[faster.agent.name]} was {fmt_minutes(gap)} faster.",
                f"{na}: {fmt_minutes(sa.found_time)} · {nb}: {fmt_minutes(sb.found_time)}")
    if fa or fb:
        win, lose = (sa, sb) if fa else (sb, sa)
        return (f"{NAMES[win.agent.name]} found the person at {fmt_minutes(win.found_time)}; "
                f"{NAMES[lose.agent.name]} did not within {win.cfg.t_max / 60:.0f} h.",
                "Same terrain, same hidden person, same detection luck — only the decision policy differs.")
    return ("Neither strategy found the person within the time budget.",
            f"Probability covered: {na} {sa.agent.belief.pos_cum * 100:.1f} % · {nb} {sb.agent.belief.pos_cum * 100:.1f} %")
