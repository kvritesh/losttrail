"""Design tokens, global CSS and the shared Plotly layout."""

C = {
    "bg": "#0A0E13", "surface": "#10161D", "surface2": "#161E28", "border": "#243142", "border_hi": "#33455B",
    "text": "#E6EDF3", "muted": "#93A1B3", "faint": "#5F6D7E",
    "accent": "#F5A524", "teal": "#3DD6D0", "violet": "#A78BFA", "pink": "#F472B6",
    "blue": "#60A5FA", "slate": "#94A3B8", "green": "#34D399", "red": "#F87171", "yellow": "#FBBF24",
    "water": "#4C8DF6", "trail": "#D9B26F",
}
TEAM_COLORS = [C["accent"], C["teal"], C["violet"], C["pink"]]
STRATEGY_COLORS = {"bayesian": C["accent"], "expanding_square": C["blue"], "lawnmower": C["slate"]}
NAMES = {"bayesian": "Bayesian agent", "expanding_square": "Expanding square", "lawnmower": "Lawnmower sweep"}
STATUS = {None: ("Searching", C["blue"]), "FOUND": ("Person found", C["green"]),
          "TIME_EXHAUSTED": ("Time budget used", C["red"]), "AREA_CLEARED": ("Area cleared", C["yellow"]),
          "NO_USEFUL_ACTION": ("Stopped", C["slate"])}
FONT = "Inter, 'Segoe UI', system-ui, sans-serif"
MONO = "'JetBrains Mono', Consolas, 'Courier New', monospace"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, select, textarea {{ font-family: {FONT}; }}
[data-testid="stAppViewContainer"], .stApp {{ background: {C['bg']}; }}
[data-testid="stHeader"] {{ background: transparent; height: 0; }}
[data-testid="stToolbar"], .stAppDeployButton, #MainMenu, footer {{ display: none !important; }}
.block-container {{ padding: 1.1rem 2rem 2.5rem; max-width: 1720px; }}
[data-testid="stSidebar"] {{ background: {C['surface']}; border-right: 1px solid {C['border']}; }}
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarContent"] {{ padding-top: .4rem; }}
h1, h2, h3, h4, h5 {{ letter-spacing: -0.01em; color: {C['text']}; }}
p, li {{ color: {C['text']}; }}

/* tabs as a quiet top navigation */
[data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {C['border']}; }}
[data-baseweb="tab"] {{ height: 42px; padding: 0 16px; color: {C['muted']}; font-weight: 600; font-size: .92rem;
    border-radius: 8px 8px 0 0; }}
[data-baseweb="tab"]:hover {{ color: {C['text']}; background: {C['surface']}; }}
[data-baseweb="tab"][aria-selected="true"] {{ color: {C['text']}; }}
[data-baseweb="tab-highlight"] {{ background: {C['accent']}; height: 2px; }}
[data-baseweb="tab-border"] {{ display: none; }}

/* buttons */
.stButton > button, .stDownloadButton > button {{ border-radius: 8px; border: 1px solid {C['border']};
    background: {C['surface2']}; color: {C['text']}; font-weight: 600; font-size: .86rem; min-height: 38px;
    transition: border-color .12s, background .12s; }}
.stButton > button:hover {{ border-color: {C['border_hi']}; background: #1B2532; color: {C['text']}; }}
.stButton > button:focus-visible {{ outline: 2px solid {C['accent']}; outline-offset: 2px; }}
[data-testid="stBaseButton-primary"] {{ background: {C['accent']} !important; color: #1A1204 !important;
    border-color: {C['accent']} !important; }}
[data-testid="stBaseButton-primary"]:hover {{ background: #FFB840 !important; }}

/* inputs */
[data-testid="stWidgetLabel"] p {{ color: {C['muted']}; font-size: .8rem; font-weight: 600; letter-spacing: .02em; }}
div[data-baseweb="select"] > div, [data-testid="stNumberInputContainer"] {{ background: {C['surface2']};
    border-color: {C['border']}; }}
[data-testid="stExpander"] {{ border: 1px solid {C['border']}; border-radius: 10px; background: {C['surface']}; }}
[data-testid="stDataFrame"] {{ border: 1px solid {C['border']}; border-radius: 10px; }}
.katex {{ font-size: 1.08em; }}

/* ---------- LostTrail components ---------- */
.lt-header {{ display: flex; align-items: center; justify-content: space-between; gap: 16px; margin: 0 0 6px; }}
.lt-brand {{ display: flex; align-items: center; gap: 12px; }}
.lt-brand .name {{ font-size: 1.32rem; font-weight: 700; color: {C['text']}; line-height: 1.1; }}
.lt-brand .tag {{ font-size: .78rem; color: {C['muted']}; letter-spacing: .02em; }}
.lt-chips {{ display: flex; flex-wrap: wrap; gap: 8px; justify-content: flex-end; }}
.lt-chip {{ font: 500 .78rem {MONO}; color: {C['muted']}; background: {C['surface']}; border: 1px solid {C['border']};
    padding: 5px 10px; border-radius: 999px; white-space: nowrap; }}
.lt-chip b {{ color: {C['text']}; font-weight: 600; }}
.lt-pill {{ display: inline-flex; align-items: center; gap: 8px; font-weight: 700; font-size: .8rem;
    letter-spacing: .04em; text-transform: uppercase; padding: 5px 11px; border-radius: 999px; }}
.lt-pill .dot {{ width: 8px; height: 8px; border-radius: 50%; }}
.lt-card {{ background: {C['surface']}; border: 1px solid {C['border']}; border-radius: 12px; padding: 14px 16px;
    margin-bottom: 12px; }}
.lt-card h4 {{ font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; color: {C['muted']};
    margin: 0 0 10px; font-weight: 700; }}
.lt-row {{ display: flex; justify-content: space-between; align-items: baseline; gap: 10px; }}
.lt-big {{ font: 600 1.7rem {MONO}; color: {C['text']}; letter-spacing: -0.02em; }}
.lt-big small {{ font-size: .9rem; color: {C['muted']}; font-weight: 500; }}
.lt-label {{ font-size: .78rem; color: {C['muted']}; }}
.lt-bar {{ height: 6px; background: {C['surface2']}; border-radius: 4px; overflow: hidden; margin: 6px 0 12px; }}
.lt-bar > span {{ display: block; height: 100%; border-radius: 4px; }}
.lt-kpis {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin-bottom: 12px; }}
.lt-kpi {{ background: {C['surface']}; border: 1px solid {C['border']}; border-radius: 12px; padding: 11px 14px;
    cursor: help; }}
.lt-kpi .k {{ font-size: .72rem; color: {C['muted']}; text-transform: uppercase; letter-spacing: .07em; font-weight: 700; }}
.lt-kpi .v {{ font: 600 1.25rem {MONO}; color: {C['text']}; margin-top: 3px; }}
.lt-kpi .s {{ font-size: .74rem; color: {C['faint']}; margin-top: 1px; }}
.lt-insp {{ display: grid; grid-template-columns: 22px 1fr auto; gap: 4px 10px; align-items: center; }}
.lt-insp .rank {{ font: 600 .75rem {MONO}; color: {C['faint']}; text-align: center; }}
.lt-insp .rank.on {{ color: #1A1204; background: {C['accent']}; border-radius: 5px; }}
.lt-insp .cell {{ font: 500 .8rem {MONO}; color: {C['text']}; }}
.lt-insp .meta {{ font: 400 .72rem {MONO}; color: {C['muted']}; }}
.lt-insp .u {{ font: 600 .8rem {MONO}; color: {C['text']}; text-align: right; }}
.lt-insp .ubar {{ grid-column: 2 / 4; height: 4px; background: {C['surface2']}; border-radius: 3px; margin-bottom: 7px; }}
.lt-insp .ubar span {{ display: block; height: 100%; border-radius: 3px; }}
.lt-team {{ display: grid; grid-template-columns: 24px 1fr auto; gap: 8px; align-items: center; padding: 5px 0;
    border-top: 1px solid {C['border']}; font: 400 .78rem {MONO}; color: {C['muted']}; }}
.lt-team:first-of-type {{ border-top: none; }}
.lt-team .badge {{ width: 22px; height: 22px; border-radius: 50%; display: grid; place-items: center;
    font: 700 .72rem {FONT}; color: #0A0E13; }}
.lt-team b {{ color: {C['text']}; font-weight: 500; }}
.lt-legend {{ display: flex; flex-wrap: wrap; gap: 6px 16px; padding: 6px 2px 0; font-size: .76rem; color: {C['muted']}; }}
.lt-legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
.lt-legend i {{ display: inline-block; width: 12px; height: 12px; border-radius: 3px; }}
.lt-section {{ margin: 18px 0 6px; }}
.lt-section .eyebrow {{ font-size: .72rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase;
    color: {C['accent']}; }}
.lt-section .title {{ font-size: 1.22rem; font-weight: 700; color: {C['text']}; margin-top: 2px; }}
.lt-section .desc {{ font-size: .9rem; color: {C['muted']}; margin-top: 4px; max-width: 980px; line-height: 1.5; }}
.lt-verdict {{ border: 1px solid {C['border']}; border-left: 3px solid {C['accent']}; background: {C['surface']};
    border-radius: 10px; padding: 12px 16px; color: {C['text']}; font-size: .95rem; margin: 6px 0 12px; }}
.lt-verdict .sub {{ color: {C['muted']}; font-size: .82rem; margin-top: 3px; }}
.lt-stat {{ background: {C['surface']}; border: 1px solid {C['border']}; border-radius: 12px; padding: 14px 16px; height: 100%; }}
.lt-stat .k {{ font-size: .78rem; color: {C['muted']}; font-weight: 600; }}
.lt-stat .v {{ font: 600 1.9rem {MONO}; margin-top: 4px; }}
.lt-stat .s {{ font-size: .78rem; color: {C['muted']}; margin-top: 2px; }}
.lt-note {{ font-size: .78rem; color: {C['faint']}; margin-top: 4px; }}
.lt-eq {{ background: {C['surface']}; border: 1px solid {C['border']}; border-radius: 12px; padding: 4px 14px 10px; }}
.lt-calc {{ font: 500 .9rem {MONO}; color: {C['text']}; background: {C['surface2']}; border-radius: 8px; padding: 10px 12px; }}
.lt-calc .hl {{ color: {C['accent']}; font-weight: 600; }}
@media (max-width: 1100px) {{ .lt-header {{ flex-direction: column; align-items: flex-start; }} .lt-chips {{ justify-content: flex-start; }} }}
</style>
"""


def base_layout(fig, height, title=None, legend=True, margin=None):
    """Shared Plotly styling: transparent background, quiet grid, readable fonts."""
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=C["muted"]),
        title=dict(text=title, x=0, xanchor="left", font=dict(size=14, color=C["text"])) if title else None,
        margin=margin or dict(l=8, r=8, t=40 if title else 10, b=8),
        hoverlabel=dict(bgcolor=C["surface2"], bordercolor=C["border_hi"], font=dict(family=MONO, size=12, color=C["text"])),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=11, color=C["muted"]),
                    bgcolor="rgba(0,0,0,0)") if legend else None,
        showlegend=legend,
    )
    axis = dict(gridcolor="#1A2330", zerolinecolor="#2A3748", linecolor=C["border"], tickfont=dict(color=C["muted"]),
                title_font=dict(size=12, color=C["muted"]))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False, "responsive": True}
