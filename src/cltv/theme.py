"""Visual theme matched to KK's analytics portfolio (analytics-cody).

Professional but cool, premium dashboard feel: dark editorial hero
sections, warm off-white background, muted teal/emerald primary accent,
muted gold and violet secondary accents, soft premium equal-height
cards, top horizontal navigation, readable not-oversaturated charts.

Tokens mirror the portfolio's utils/theme.py and component CSS mirrors
its utils/ui.py (hero, kpi-card, section-band, insight-card, chips).
All colours live here so a rebrand is a one-file change.
"""

from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st

THEME = {
    "ink": "#141a16",
    "deep": "#101611",
    "muted": "#60695f",
    "line": "#d8cfbb",
    "soft": "#f4efe3",
    "soft_mid": "#eee6d6",
    "soft_light": "#fffaf0",
    "sidebar": "#eee6d6",
    "panel": "rgba(255, 250, 240, 0.91)",
    "accent": "#14b8a6",
    "accent_2": "#7c3aed",
    "gold": "#d08a1d",
    "rose": "#be185d",
    "hero_text": "#fffaf0",
    "hero_eyebrow": "#5eead4",
    "note_text": "#334155",
    "chip_text": "#17453d",
    "bar_text": "#4f5b53",
    "status_text": "#0f766e",
    "placeholder_line": "#b7ad97",
    "plot_bg": "rgba(255,250,240,0.82)",
    "paper_bg": "rgba(255,253,247,0)",
    "grid": "rgba(102,113,102,0.14)",
    "axis": "rgba(102,113,102,0.20)",
    "zero": "rgba(102,113,102,0.18)",
    "shadow": "0 18px 48px rgba(20, 26, 22, 0.13)",
    "shadow_strong": "0 28px 80px rgba(20, 26, 22, 0.20)",
}

INK = THEME["ink"]
DEEP = THEME["deep"]
MUTED = THEME["muted"]
LINE = THEME["line"]
ACCENT = THEME["accent"]          # muted teal, primary accent
TEAL_DARK = THEME["status_text"]  # #0f766e, readable teal for lines/text
ACCENT_2 = THEME["accent_2"]      # violet
GOLD = THEME["gold"]
ROSE = THEME["rose"]
BLUE = "#2563eb"
SLATE = "#475569"
GREY = "#94a3b8"                  # reference / random-ranking lines

# Portfolio Plotly colorway (utils/theme.py PLOTLY_COLORWAY).
SERIES = [ACCENT, ACCENT_2, GOLD, BLUE, ROSE, SLATE]

# Muted pastel categorical palette (portfolio CHANNEL/SEGMENT/SALES).
PASTELS = ["#8ecac0", "#d8a9be", "#e7bd82", "#a9cfa9", "#b7add7"]

# Five CLV segments mapped to the five pastel tones (fills/bubbles/bars).
SEGMENT_COLORS = {
    "Crown Jewels": "#8ecac0",
    "Protect & Recover": "#d8a9be",
    "Expand": "#e7bd82",
    "Margin Watch": "#a9cfa9",
    "Nurture": "#b7add7",
}

# Saturated counterparts for segment lines, where pastel is unreadable
# on the warm ivory plot background.
SEGMENT_LINE_COLORS = {
    "Crown Jewels": TEAL_DARK,
    "Protect & Recover": ROSE,
    "Expand": GOLD,
    "Margin Watch": ACCENT_2,
    "Nurture": BLUE,
}


def inject_css() -> None:
    css = """
        <style>
        :root {
            --ink: __INK__; --deep: __DEEP__; --muted: __MUTED__;
            --line: __LINE__; --soft: __SOFT__; --soft-mid: __SOFT_MID__;
            --soft-light: __SOFT_LIGHT__; --sidebar: __SIDEBAR__;
            --panel: __PANEL__; --accent: __ACCENT__;
            --accent-2: __ACCENT_2__; --gold: __GOLD__; --rose: __ROSE__;
            --status-text: __STATUS_TEXT__;
            --placeholder-line: __PLACEHOLDER_LINE__;
            --shadow: __SHADOW__; --shadow-strong: __SHADOW_STRONG__;
        }
        .stApp {
            background:
                linear-gradient(rgba(20, 26, 22, 0.025) 1px, transparent 1px),
                linear-gradient(90deg, rgba(20, 26, 22, 0.025) 1px, transparent 1px),
                linear-gradient(180deg, var(--soft) 0%, var(--soft-mid) 45%, var(--soft-light) 100%);
            background-size: 34px 34px, 34px 34px, auto;
            color: var(--ink);
        }
        .block-container {
            padding-top: 1.05rem; padding-bottom: 3.5rem; max-width: 1260px;
        }
        h1, h2, h3 { letter-spacing: 0; color: var(--ink); }
        h2, div[data-testid="stMarkdownContainer"] h2 {
            margin-top: 2rem; padding-top: 0.45rem;
            border-top: 1px solid rgba(20, 26, 22, 0.10);
        }
        div[data-testid="stHeader"] {
            background: rgba(244, 239, 227, 0.72);
            backdrop-filter: blur(18px);
            border-bottom: 1px solid rgba(216, 207, 187, 0.62);
        }
        /* Top horizontal navigation (portfolio stTopNav) */
        div[data-testid="stTopNav"] {
            width: 100%; max-width: 1180px;
            margin: 0.55rem auto 0.4rem auto; padding: 0.35rem;
            border: 1px solid rgba(216, 207, 187, 0.88);
            border-radius: 12px;
            background: rgba(255, 250, 240, 0.78);
            box-shadow: 0 16px 44px rgba(20, 26, 22, 0.12);
            backdrop-filter: blur(18px);
            overflow-x: auto; scrollbar-width: thin;
        }
        div[data-testid="stTopNav"] a {
            border-radius: 8px; font-weight: 760; font-size: 0.86rem;
            line-height: 1.1; color: var(--muted);
            padding: 0.55rem 0.72rem; white-space: nowrap;
            min-height: 2.35rem; display: inline-flex; align-items: center;
        }
        div[data-testid="stTopNav"] a:hover {
            color: var(--ink); background: rgba(20, 184, 166, 0.10);
        }
        /* Sidebar: warm soft-mid, filters only (nav lives on top) */
        div[data-testid="stSidebar"] {
            background: var(--sidebar); border-right: 1px solid var(--line);
        }
        .sidebar-brand {
            font-size: 1.35rem; font-weight: 780; line-height: 1.15;
            color: var(--ink);
        }
        .sidebar-eyebrow {
            color: var(--status-text); letter-spacing: 0.12em;
            font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
            margin: 0.45rem 0 1rem 0;
        }
        div[data-testid="stMetric"] {
            background: rgba(255, 250, 240, 0.94);
            border: 1px solid rgba(222, 216, 199, 0.94);
            border-radius: 8px; padding: 1rem 1.1rem; margin-top: 0.65rem;
            min-height: 136px; height: 100%;
            box-shadow: 0 14px 40px rgba(20, 26, 22, 0.10);
        }
        /* Dark editorial hero (portfolio .hero) */
        .hero {
            position: relative; overflow: hidden;
            border: 1px solid rgba(222, 216, 199, 0.95);
            border-radius: 8px; padding: 3.2rem;
            background:
                linear-gradient(135deg, rgba(16, 22, 17, 0.98),
                    rgba(21, 38, 31, 0.97) 54%, rgba(48, 38, 23, 0.94)),
                var(--deep);
            box-shadow: var(--shadow-strong);
            margin-bottom: 1.55rem;
        }
        .hero::before {
            content: ""; position: absolute; inset: 0;
            background:
                repeating-linear-gradient(90deg, rgba(255, 250, 240, 0.055) 0 1px, transparent 1px 42px),
                repeating-linear-gradient(0deg, rgba(255, 250, 240, 0.040) 0 1px, transparent 1px 42px);
            pointer-events: none;
        }
        .hero::after {
            content: ""; position: absolute; right: -4rem; top: 0;
            width: 28rem; height: 100%;
            background:
                linear-gradient(135deg, rgba(20, 184, 166, 0.25), rgba(208, 138, 29, 0.16)),
                repeating-linear-gradient(135deg, rgba(255, 250, 240, 0.20) 0 1px, transparent 1px 13px);
            transform: skewX(-12deg); border-radius: 8px;
        }
        .hero h1 {
            position: relative; z-index: 1; max-width: 860px;
            font-size: 3.35rem; line-height: 1.02;
            margin: 0.25rem 0 1rem 0; color: __HERO_TEXT__;
        }
        .hero-copy {
            position: relative; z-index: 1; max-width: 760px;
            color: rgba(255, 250, 240, 0.76);
            font-size: 1.08rem; line-height: 1.7; margin: 0;
        }
        .eyebrow {
            position: relative; z-index: 1; color: __HERO_EYEBROW__;
            font-size: 0.78rem; font-weight: 700; letter-spacing: 0.12em;
            margin: 0; text-transform: uppercase;
        }
        .lede { font-size: 1.05rem; line-height: 1.65; color: var(--muted); max-width: 860px; }
        .notice {
            border: 1px solid rgba(15, 118, 110, 0.22);
            border-left: 4px solid var(--accent);
            background: rgba(236, 253, 245, 0.62);
            color: __NOTE_TEXT__; padding: 0.9rem 1rem;
            margin: 0.75rem 0 1.25rem 0; border-radius: 4px;
        }
        /* KPI cards (portfolio render_kpi_card), equal height in a row */
        .kpi-row {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 14px; margin: 0.2rem 0 1.4rem 0; align-items: stretch;
        }
        .kpi-card {
            border: 1px solid rgba(222, 216, 199, 0.94);
            border-radius: 8px;
            background:
                linear-gradient(180deg, rgba(255, 250, 240, 0.96), rgba(245, 238, 222, 0.92));
            box-shadow: var(--shadow); box-sizing: border-box;
            min-height: 158px; height: 100%;
            padding: 1rem 1.05rem;
            display: flex; flex-direction: column;
            justify-content: space-between; overflow: hidden;
        }
        .kpi-label {
            color: var(--muted); font-size: 0.78rem; font-weight: 760;
            letter-spacing: 0.04em; line-height: 1.25;
            min-height: 2rem; text-transform: uppercase;
        }
        .kpi-value {
            color: var(--ink); font-size: 1.75rem; font-weight: 780;
            line-height: 1.12; margin: 0.2rem 0 0.35rem 0;
            overflow-wrap: anywhere;
        }
        .kpi-detail {
            color: var(--muted); font-size: 0.84rem;
            line-height: 1.35; min-height: 2.25rem;
        }
        /* Panels: portfolio section-band / insight-card */
        .panel, .section-band {
            border: 1px solid var(--line); border-radius: 8px;
            background:
                linear-gradient(180deg, rgba(255, 250, 240, 0.94), rgba(246, 238, 222, 0.88));
            padding: 1.2rem; min-height: 100%;
            box-shadow: 0 14px 34px rgba(34, 45, 38, 0.06);
            margin-bottom: 1rem;
        }
        .panel .panel-title {
            font-size: 1.12rem; font-weight: 760; color: var(--ink);
            margin-bottom: 0.5rem;
        }
        .panel p, .panel li, .section-band p, .section-band li {
            color: __NOTE_TEXT__; line-height: 1.6; font-size: 0.95rem;
        }
        .insight-card {
            border: 1px solid rgba(216, 207, 187, 0.90);
            border-left: 4px solid var(--accent); border-radius: 8px;
            background:
                linear-gradient(180deg, rgba(255, 250, 240, 0.96), rgba(248, 241, 226, 0.92));
            box-shadow: var(--shadow); padding: 1rem; margin-top: 0.5rem;
        }
        .insight-card p { color: var(--muted); line-height: 1.55; margin-bottom: 0; }
        /* Chips / badges (portfolio market-chip + status-pill) */
        .badge {
            display: inline-block;
            border: 1px solid rgba(15, 118, 110, 0.22);
            border-radius: 999px; background: rgba(236, 253, 245, 0.64);
            color: __CHIP_TEXT__; font-size: 0.84rem; font-weight: 650;
            padding: 0.32rem 0.62rem; margin-right: 0.45rem;
            margin-bottom: 0.6rem;
        }
        .badge.gold {
            border-color: rgba(208, 138, 29, 0.35);
            background: rgba(231, 189, 130, 0.28); color: var(--ink);
            font-weight: 760; letter-spacing: 0.04em; text-transform: uppercase;
            font-size: 0.72rem; padding: 0.4rem 0.62rem;
        }
        .badge.soft {
            border-color: rgba(20, 26, 22, 0.10);
            background: var(--soft-light); color: var(--muted);
        }
        .status-pill {
            display: inline-block;
            border: 1px solid rgba(20, 26, 22, 0.10);
            border-radius: 999px; color: var(--ink);
            background: var(--soft-light); font-size: 0.72rem;
            font-weight: 760; letter-spacing: 0.04em;
            padding: 0.24rem 0.58rem; text-transform: uppercase;
        }
        /* Charts, tables, expanders, widgets */
        div[data-testid="stPlotlyChart"] {
            border: 1px solid rgba(222, 216, 199, 0.72);
            border-radius: 8px; background: rgba(255, 250, 240, 0.86);
            padding: 0.35rem;
            box-shadow: 0 16px 42px rgba(20, 26, 22, 0.10);
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid rgba(222, 216, 199, 0.94);
            border-radius: 8px; overflow: hidden;
            background: rgba(255, 250, 240, 0.94);
            box-shadow: 0 14px 34px rgba(34, 45, 38, 0.06);
        }
        div[data-testid="stExpander"] {
            border-color: var(--line);
            background: rgba(255, 253, 247, 0.76);
            box-shadow: 0 12px 30px rgba(34, 45, 38, 0.05);
        }
        div[data-baseweb="select"] > div {
            border-radius: 8px; border-color: var(--line);
            background: var(--soft-light);
        }
        div[data-baseweb="tag"] {
            background: rgba(236, 253, 245, 0.9); color: __CHIP_TEXT__;
            border-radius: 999px;
        }
        .stSlider [data-baseweb="slider"] div[role="slider"] {
            background: var(--accent);
        }
        .stButton > button, .stDownloadButton > button {
            background: var(--ink); color: var(--soft-light);
            border: 1px solid var(--ink); border-radius: 8px;
            padding: 0.5rem 1.2rem; font-weight: 700;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            background: var(--status-text); color: var(--soft-light);
            border-color: var(--status-text);
        }
        div[data-testid="stTabs"] button[aria-selected="true"] {
            color: var(--status-text);
        }
        .footnote {
            font-size: 0.82rem; color: var(--muted);
            line-height: 1.6; margin-top: 1.2rem;
        }
        @media (max-width: 760px) {
            .hero { padding: 1.4rem; }
            .hero h1 { font-size: 2.1rem; }
        }
        </style>
        """
    for token, key in [
        ("__INK__", "ink"), ("__DEEP__", "deep"), ("__MUTED__", "muted"),
        ("__LINE__", "line"), ("__SOFT_MID__", "soft_mid"),
        ("__SOFT_LIGHT__", "soft_light"), ("__SOFT__", "soft"),
        ("__SIDEBAR__", "sidebar"), ("__PANEL__", "panel"),
        ("__ACCENT_2__", "accent_2"), ("__ACCENT__", "accent"),
        ("__GOLD__", "gold"), ("__ROSE__", "rose"),
        ("__STATUS_TEXT__", "status_text"),
        ("__PLACEHOLDER_LINE__", "placeholder_line"),
        ("__SHADOW_STRONG__", "shadow_strong"), ("__SHADOW__", "shadow"),
        ("__HERO_TEXT__", "hero_text"), ("__HERO_EYEBROW__", "hero_eyebrow"),
        ("__NOTE_TEXT__", "note_text"), ("__CHIP_TEXT__", "chip_text"),
    ]:
        css = css.replace(token, THEME[key])
    st.markdown(css, unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, lede: str) -> None:
    """Dark editorial hero, matching the portfolio page headers."""
    title_html = html.escape(title).replace("\n", "<br>")
    st.markdown(
        f'<section class="hero"><p class="eyebrow">{html.escape(eyebrow)}</p>'
        f"<h1>{title_html}</h1>"
        f'<p class="hero-copy">{html.escape(lede)}</p></section>',
        unsafe_allow_html=True,
    )


def kpi_row(cards: list[tuple[str, str, str]]) -> None:
    """cards: (label, value, note) — portfolio render_kpi_card style."""
    html_cards = '<div class="kpi-row">' + "".join(
        f'<div class="kpi-card"><div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'<div class="kpi-detail">{html.escape(note)}</div></div>'
        for label, value, note in cards
    ) + "</div>"
    st.markdown(html_cards, unsafe_allow_html=True)


def panel(title: str, body_html: str) -> None:
    st.markdown(
        f'<div class="panel"><div class="panel-title">{html.escape(title)}</div>'
        f"{body_html}</div>",
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    """Portfolio Plotly template: Arial, ivory plot bg, muted grid."""
    fig.update_layout(
        height=height,
        margin=dict(l=32, r=24, t=72, b=48),
        paper_bgcolor=THEME["paper_bg"],
        plot_bgcolor=THEME["plot_bg"],
        font=dict(family="Arial, sans-serif", color=INK),
        title=dict(font=dict(size=18, color=INK), x=0.01, xanchor="left"),
        legend=dict(orientation="h", y=1.08, x=0) if legend else dict(),
        showlegend=legend,
        hoverlabel=dict(bgcolor=THEME["soft_light"],
                        font=dict(color=INK, family="Arial, sans-serif"),
                        bordercolor=LINE),
        colorway=SERIES,
    )
    fig.update_xaxes(gridcolor=THEME["grid"], zerolinecolor=THEME["zero"],
                     linecolor=THEME["axis"])
    fig.update_yaxes(gridcolor=THEME["grid"], zerolinecolor=THEME["zero"],
                     linecolor=THEME["axis"])
    return fig


def money(value: float, decimals: int = 0) -> str:
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:,.2f}M"
    return f"${value:,.{decimals}f}"


def pct(value: float, decimals: int = 1) -> str:
    return f"{value * 100:.{decimals}f}%"
