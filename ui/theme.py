"""Design tokens and global CSS — a light 'field map' identity: paper, ink, and warm colours reserved for probability."""

C = {
    "paper": "#F4F1EA", "surface": "#FFFFFF", "line": "#E2DDD2", "line_hi": "#CFC8BA",
    "ink": "#1D232B", "muted": "#5B636D", "faint": "#8A9099",
    "navy": "#1F3A5F", "navy_soft": "#E6ECF3",
    "high": "#C2410C", "medium": "#E8A23A", "low": "#F3E3C3",
    "water": "#5B93C7", "trail": "#8A5A2B", "forest": "#7FA36B", "cliff": "#57524A",
    "green": "#2F7D4F", "red": "#B42318", "blue": "#2B6CB0", "grey": "#8A9099",
}
STRATEGY_COLORS = {"bayesian": C["high"], "expanding_square": C["blue"], "lawnmower": C["grey"]}
NAMES = {"bayesian": "LostTrail (Bayesian)", "expanding_square": "Expanding square", "lawnmower": "Lawnmower sweep"}
FONT = "'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif"
MONO = "'IBM Plex Mono', Consolas, monospace"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&family=Source+Serif+4:opsz,wght@8..60,600;8..60,700&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, select, textarea, label {{ font-family: {FONT}; }}
.stApp, [data-testid="stAppViewContainer"] {{ background: {C['paper']}; color: {C['ink']}; }}
[data-testid="stHeader"] {{ display: none !important; }}
[data-testid="stToolbar"], .stAppDeployButton, #MainMenu, footer, [data-testid="stSidebarCollapsedControl"] {{ display: none !important; }}
.block-container {{ padding: 0 20px 14px; max-width: 100%; }}
[data-testid="stVerticalBlock"] {{ gap: .75rem; }}
/* 48 px application bar: wordmark, navigation, settings */
[data-testid="stLayoutWrapper"]:has(> .st-key-topbar), .stLayoutWrapper:has(> .st-key-topbar) {{ margin-top: -.75rem; }}
.st-key-topbar {{ margin: 0 -20px; padding: 0 20px; width: calc(100% + 40px) !important; max-width: none !important;
    background: #FBFAF6; border-bottom: 1px solid #DDD6C8; min-height: 48px; }}
.st-key-topbar [data-testid="stHorizontalBlock"] {{ align-items: center; min-height: 48px; gap: 8px; }}
.st-key-topbar .lt-word {{ font-size: 1.32rem; line-height: 1.2; margin: 0; }}
.st-key-topbar [data-testid="stMarkdownContainer"] p {{ margin: 0; }}
.st-key-topbar [data-testid="stMarkdownContainer"] {{ margin-bottom: 0 !important; }}
.st-key-topbar [role="radiogroup"] {{ gap: 2px; flex-wrap: nowrap; }}
/* navigation radio rendered as tabs-style links (supports both Streamlit radio markups) */
.st-key-topbar [role="radiogroup"] label {{ display: flex; height: 48px; margin: 0; padding: 0 12px; align-items: center; cursor: pointer;
    border-bottom: 2px solid transparent; border-top: 2px solid transparent; }}
.st-key-topbar [role="radiogroup"] label[data-baseweb="radio"] > div:first-child,
.st-key-topbar [role="radiogroup"] label > div > div:not([data-testid="stMarkdownContainer"]) {{ display: none; }}
.st-key-topbar [role="radiogroup"] label p {{ font-size: .9rem; font-weight: 600; color: {C['muted']}; }}
.st-key-topbar [role="radiogroup"] label:hover p {{ color: {C['ink']}; }}
.st-key-topbar [role="radiogroup"] label:has(input:checked),
.st-key-topbar [role="radiogroup"] label[data-selected="true"] {{ border-bottom-color: {C['ink']}; }}
.st-key-topbar [role="radiogroup"] label:has(input:checked) p,
.st-key-topbar [role="radiogroup"] label[data-selected="true"] p {{ color: {C['ink']}; }}
.st-key-topbar [role="radiogroup"] label[data-baseweb="radio"]:has(input:focus-visible),
.st-key-topbar [role="radiogroup"] label[data-focus-visible="true"] {{ outline: 2px solid {C['navy']}; outline-offset: -2px; }}
.st-key-topbar [data-testid="stPopover"] button {{ min-height: 32px; height: 32px; }}
.st-key-topbar [data-testid="stElementContainer"] {{ margin: 0; }}
iframe[title*="losttrail_terrain3d"] {{ display: block; }}
/* one slim header bar: wordmark inside the top navigation, Settings pinned to its right end */
[data-baseweb="tab-list"]::before {{ content: none; font-family: 'Source Serif 4', Georgia, serif;
    font-weight: 700; font-size: 1.42rem; letter-spacing: -0.01em; color: {C['ink']}; margin-right: 30px; align-self: center; }}
[data-baseweb="tab-list"] {{ padding-right: 0; }}
[data-testid="stExpander"] [data-baseweb="tab-list"]::before {{ content: none; }}
[data-testid="stExpander"] [data-baseweb="tab-list"] {{ padding-right: 0; }}
.st-key-settingsbox {{ position: absolute; top: .75rem; right: 2rem; width: auto !important; z-index: 30; }}
.st-key-settingsbox button {{ min-height: 34px; padding: 2px 12px; }}
p, li, label, .stMarkdown {{ color: {C['ink']}; }}
h1, h2, h3, h4 {{ color: {C['ink']}; letter-spacing: -0.01em; }}
[data-testid="stWidgetLabel"] p {{ color: {C['muted']}; font-size: .8rem; font-weight: 600; }}

[data-baseweb="tab-list"] {{ gap: 2px; border-bottom: 1px solid {C['line']}; }}
[data-baseweb="tab"] {{ height: 40px; padding: 0 14px; color: {C['muted']}; font-weight: 600; font-size: .95rem; }}
[data-baseweb="tab"]:hover {{ color: {C['ink']}; }}
[data-baseweb="tab"][aria-selected="true"] {{ color: {C['ink']}; }}
[data-baseweb="tab-highlight"] {{ background: {C['ink']}; height: 2px; }}
[data-baseweb="tab-border"] {{ display: none; }}

.stButton > button, [data-testid="stPopover"] button {{ border-radius: 6px; border: 1px solid {C['line_hi']};
    background: {C['surface']}; color: {C['ink']}; font-weight: 600; font-size: .88rem; min-height: 38px; box-shadow: none; }}
.stButton > button:hover, [data-testid="stPopover"] button:hover {{ border-color: {C['ink']}; color: {C['ink']}; background: {C['surface']}; }}
.stButton > button:focus-visible {{ outline: 2px solid {C['navy']}; outline-offset: 2px; }}
[data-testid="stBaseButton-primary"] {{ background: {C['navy']} !important; border-color: {C['navy']} !important;
    color: #fff !important; }}
[data-testid="stBaseButton-primary"]:hover {{ background: #15304F !important; }}
[data-testid="stBaseButton-primary"] p {{ color: #fff !important; }}
div[data-baseweb="select"] > div, [data-testid="stNumberInputContainer"] {{ background: {C['surface']}; border-color: {C['line_hi']}; }}
[data-testid="stExpander"] {{ border: 1px solid {C['line']}; border-radius: 8px; background: {C['surface']}; }}
[data-testid="stExpander"] summary p {{ font-weight: 600; color: {C['muted']}; }}
[data-testid="stAlert"] {{ border-radius: 8px; }}

/* ---- LostTrail ---- */
.lt-top {{ display: flex; align-items: baseline; gap: 14px; }}
.lt-word {{ font-family: 'Source Serif 4', Georgia, serif; font-size: 1.5rem; font-weight: 700; color: {C['ink']};
    letter-spacing: -0.01em; }}
.lt-word span {{ color: {C['high']}; }}
.lt-desc {{ font-size: .86rem; color: {C['muted']}; }}
.lt-h {{ font-size: .7rem; letter-spacing: .1em; text-transform: uppercase; color: {C['faint']};
    font-weight: 700; margin: 14px 0 5px; padding-top: 10px; border-top: 1px solid {C['line']}; }}
.lt-panel hr, .lt-rule {{ border: none; border-top: 1px solid {C['line']}; margin: 14px 0; }}
.lt-headline {{ font-size: 1.02rem; line-height: 1.45; color: {C['ink']}; margin-top: 8px; }}
.lt-headline b {{ font-weight: 700; }}
.lt-sub {{ font-size: .88rem; color: {C['muted']}; line-height: 1.5; margin-top: 4px; }}
.lt-clock {{ display: flex; justify-content: space-between; font-size: .86rem; color: {C['muted']}; }}
.lt-clock b {{ color: {C['ink']}; font-variant-numeric: tabular-nums; }}
.lt-track {{ height: 4px; background: {C['line']}; border-radius: 2px; margin: 6px 0 12px; overflow: hidden; }}
.lt-track span {{ display: block; height: 100%; background: {C['navy']}; }}
.lt-status {{ display: inline-flex; align-items: center; gap: 7px; font-size: .82rem; font-weight: 600; }}
.lt-status i {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
.lt-list {{ display: grid; grid-template-columns: auto 1fr auto; gap: 6px 12px; font-size: .9rem; align-items: baseline; }}
.lt-list .k {{ font-weight: 600; color: {C['ink']}; }}
.lt-list .m {{ color: {C['muted']}; }}
.lt-list .v {{ font-variant-numeric: tabular-nums; color: {C['ink']}; text-align: right; }}
.lt-ref {{ font-family: {MONO}; font-weight: 500; background: {C['navy_soft']}; color: {C['navy']}; padding: 1px 6px;
    border-radius: 4px; font-size: .84rem; }}
.lt-legend {{ display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: .8rem; color: {C['muted']}; margin-top: 2px; }}
.lt-legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
.lt-legend i {{ display: inline-block; width: 14px; height: 14px; border-radius: 2px; border: 1px solid rgba(0,0,0,.12); }}
.lt-note {{ font-size: .78rem; color: {C['faint']}; line-height: 1.5; }}
.lt-callout {{ border-left: 3px solid {C['medium']}; background: #FBF6EC; padding: 9px 12px; font-size: .84rem;
    color: {C['ink']}; border-radius: 0 6px 6px 0; margin: 8px 0; }}
.lt-callout.warn {{ border-color: {C['red']}; background: #FBEFEC; }}
.lt-badge {{ display: inline-block; font-size: .68rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
    background: {C['navy']}; color: #fff; padding: 2px 7px; border-radius: 4px; margin-right: 6px; }}
.lt-badge.warn {{ background: {C['red']}; }}
.lt-kinds {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 18px; margin: 8px 0 14px; }}
.lt-kind {{ border-top: 3px solid {C['line_hi']}; padding-top: 10px; }}
.lt-kind:nth-child(2) {{ border-color: {C['red']}; }}
.lt-kind:nth-child(3) {{ border-color: {C['navy']}; }}
.lt-kind .t {{ font-weight: 700; color: {C['ink']}; }}
.lt-kind .s {{ font-size: .76rem; text-transform: uppercase; letter-spacing: .07em; color: {C['faint']}; font-weight: 700;
    margin: 2px 0 6px; }}
.lt-kind .d {{ font-size: .86rem; color: {C['muted']}; line-height: 1.5; }}
@media (max-width: 1100px) {{ .lt-kinds {{ grid-template-columns: 1fr; }} }}
.lt-mini {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin: 12px 0 14px;
    border-top: 1px solid {C['line']}; border-bottom: 1px solid {C['line']}; padding: 10px 0; }}
.lt-mini .n {{ font-size: 1.15rem; font-weight: 600; font-variant-numeric: tabular-nums; color: {C['ink']}; }}
.lt-mini .l {{ font-size: .76rem; color: {C['muted']}; line-height: 1.35; }}
.lt-mission {{ font-size: .98rem; color: {C['ink']}; }}
.lt-rec {{ font-size: .92rem; line-height: 1.5; color: {C['ink']}; border-left: 3px solid {C['navy']};
    padding: 2px 0 2px 11px; margin: 2px 0 12px; }}
.lt-section {{ margin: 22px 0 8px; }}
.lt-section .t {{ font-family: 'Source Serif 4', Georgia, serif; font-size: 1.5rem; font-weight: 700;
    color: {C['ink']}; letter-spacing: -0.01em; }}
.lt-section .d {{ font-size: .92rem; color: {C['muted']}; margin-top: 4px; max-width: 960px; line-height: 1.55; }}
.lt-figure {{ display: flex; gap: 28px; flex-wrap: wrap; margin: 6px 0 4px; }}
.lt-figure div {{ min-width: 150px; }}
.lt-figure .n {{ font-size: 1.6rem; font-weight: 600; font-variant-numeric: tabular-nums; }}
.lt-figure .l {{ font-size: .82rem; color: {C['muted']}; }}
.lt-calc {{ font-family: {MONO}; font-size: .88rem; background: {C['surface']}; border: 1px solid {C['line']};
    border-radius: 6px; padding: 10px 12px; color: {C['ink']}; }}
.lt-calc .hl {{ color: {C['high']}; font-weight: 600; }}
</style>
"""


def base_layout(fig, height, title=None, legend=True, margin=None):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=C["muted"]),
        title=dict(text=title, x=0, xanchor="left", font=dict(size=14, color=C["ink"])) if title else None,
        margin=margin or dict(l=8, r=8, t=40 if title else 10, b=8),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=C["line_hi"], font=dict(family=FONT, size=12, color=C["ink"])),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=11, color=C["muted"]),
                    bgcolor="rgba(0,0,0,0)") if legend else None,
        showlegend=legend)
    axis = dict(gridcolor="#E9E4DA", zerolinecolor=C["line_hi"], linecolor=C["line_hi"],
                tickfont=dict(color=C["muted"]), title_font=dict(size=12, color=C["muted"]))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False, "responsive": True}
