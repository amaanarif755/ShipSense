"""ShipSense — Freight Benchmarking, Lane Cost Prediction & AI Procurement Copilot."""

from __future__ import annotations

import io
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from src.copilot import (
    SAMPLE_MULTI_BID_CSV,
    SAMPLE_RFQS,
    QuoteDecision,
    analyze_multi_bid_csv,
    analyze_rfq_quote,
)
from src.model import (
    DEFAULT_MODEL_PATH,
    FEATURE_COLUMNS,
    FORBIDDEN_LEAKAGE_COLUMNS,
    load_model_artifact,
    predict_single_quote,
)
from src.sql_engine import (
    DEFAULT_DB_PATH,
    get_overview_kpis,
    list_lanes,
    parse_named_queries,
    run_named_query,
    run_readonly_sql,
)

load_dotenv()

st.set_page_config(
    page_title="ShipSense | Freight Intelligence & Procurement Copilot",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Google Gemini-Inspired Midnight Aurora + Ice-Blue Typography & Layout CSS
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');

    :root {
        --bg-canvas: #070B14;
        --surface-1: rgba(15, 23, 42, 0.68);
        --surface-2: rgba(20, 31, 56, 0.78);
        --border-subtle: rgba(148, 163, 184, 0.14);
        --border-glow: rgba(56, 189, 248, 0.34);
        --gemini-blue: #60A5FA;
        --gemini-cyan: #38BDF8;
        --gemini-indigo: #A5B4FC;
        --emerald: #34D399;
        --coral: #FB7185;
        --text-primary: #F1F5F9;
        --text-secondary: #94A3B8;
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    code, pre, .mono {
        font-family: 'JetBrains Mono', monospace !important;
    }

    .stApp {
        background:
            radial-gradient(ellipse 65% 45% at 15% 0%, rgba(56, 189, 248, 0.13), transparent 60%),
            radial-gradient(ellipse 55% 40% at 85% 5%, rgba(129, 140, 248, 0.12), transparent 60%),
            linear-gradient(180deg, #070B14 0%, #0A1120 100%);
        color: var(--text-primary);
    }

    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 3rem !important;
        max-width: 1320px !important;
    }

    section[data-testid="stSidebar"] {
        background: rgba(8, 13, 25, 0.96) !important;
        border-right: 1px solid var(--border-subtle) !important;
    }

    /* Hero Banner */
    .gemini-hero {
        position: relative;
        background: linear-gradient(135deg, rgba(16, 26, 48, 0.84) 0%, rgba(12, 19, 36, 0.92) 100%);
        border: 1px solid rgba(96, 165, 250, 0.24);
        border-radius: 20px;
        padding: 1.55rem 1.85rem;
        margin-bottom: 1rem;
        backdrop-filter: blur(18px);
        box-shadow: 0 20px 50px rgba(2, 6, 23, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.05);
    }

    .hero-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.26rem 0.78rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #BAE6FD;
        background: linear-gradient(90deg, rgba(56, 189, 248, 0.16), rgba(129, 140, 248, 0.16));
        border: 1px solid rgba(125, 211, 252, 0.28);
        margin-bottom: 0.75rem;
    }

    .hero-title {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-size: 2.25rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        margin: 0;
        line-height: 1.12;
        background: linear-gradient(95deg, #F8FAFC 0%, #93C5FD 48%, #C4B5FD 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-subtitle {
        font-size: 0.96rem;
        line-height: 1.55;
        color: #94A3B8;
        margin-top: 0.5rem;
        margin-bottom: 0;
        max-width: 860px;
    }

    .transparency-bar {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        background: rgba(15, 23, 42, 0.62);
        border: 1px solid var(--border-subtle);
        border-left: 3px solid var(--gemini-cyan);
        border-radius: 12px;
        padding: 0.7rem 1rem;
        font-size: 0.83rem;
        color: #CBD5E1;
        margin-bottom: 1.15rem;
    }

    /* Equal-Height CSS Grid KPI Cards */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.95rem;
        margin-bottom: 1.25rem;
    }

    @media (max-width: 980px) {
        .kpi-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }

    .kpi-card {
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        min-height: 114px;
        background: var(--surface-1);
        border: 1px solid var(--border-subtle);
        border-radius: 16px;
        padding: 1.05rem 1.2rem;
        backdrop-filter: blur(14px);
        transition: border-color 0.22s ease, transform 0.22s ease, box-shadow 0.22s ease;
    }

    .kpi-card:hover {
        border-color: var(--border-glow);
        transform: translateY(-2px);
        box-shadow: 0 10px 28px rgba(14, 165, 233, 0.10);
    }

    .kpi-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: var(--text-secondary);
        margin-bottom: 0.35rem;
    }

    .kpi-value {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 1.58rem;
        font-weight: 600;
        color: #F8FAFC;
        letter-spacing: -0.02em;
        line-height: 1.2;
    }

    .kpi-sub {
        font-size: 0.78rem;
        color: #7DD3FC;
        margin-top: 0.45rem;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    .kpi-sub-emerald { color: #34D399; }
    .kpi-sub-coral { color: #FB7185; }
    .kpi-sub-muted { color: #94A3B8; }

    /* ROI Decision Card */
    .roi-header-card {
        background: linear-gradient(135deg, rgba(18, 30, 56, 0.88), rgba(13, 21, 40, 0.94));
        border: 1px solid rgba(96, 165, 250, 0.28);
        border-radius: 18px;
        padding: 1.25rem 1.45rem;
        margin: 0.9rem 0 0.95rem 0;
        box-shadow: 0 14px 36px rgba(2, 6, 23, 0.45);
    }

    .verdict-pill {
        display: inline-flex;
        align-items: center;
        padding: 0.34rem 0.95rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }

    .verdict-favorable {
        background: rgba(52, 211, 153, 0.14);
        color: #34D399;
        border: 1px solid rgba(52, 211, 153, 0.42);
    }

    .verdict-caution {
        background: rgba(56, 189, 248, 0.14);
        color: #7DD3FC;
        border: 1px solid rgba(56, 189, 248, 0.42);
    }

    .verdict-high_risk {
        background: rgba(251, 113, 133, 0.15);
        color: #FB7185;
        border: 1px solid rgba(251, 113, 133, 0.45);
    }

    .insight-panel {
        background: var(--surface-1);
        border: 1px solid var(--border-subtle);
        border-radius: 16px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 1rem;
    }

    .copilot-callout {
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.11), rgba(129, 140, 248, 0.09));
        border: 1px solid rgba(125, 211, 252, 0.26);
        border-radius: 14px;
        padding: 1rem 1.15rem;
        font-size: 0.92rem;
        line-height: 1.58;
        color: #E2E8F0;
        margin-bottom: 0.95rem;
    }

    .risk-list {
        margin: 0;
        padding-left: 1.1rem;
        color: #CBD5E1;
        font-size: 0.88rem;
        line-height: 1.6;
    }

    .risk-list li {
        margin-bottom: 0.45rem;
    }

    /* Tabs */
    div[data-baseweb="tab-list"] {
        gap: 0.45rem;
        background: rgba(15, 23, 42, 0.70);
        padding: 0.38rem;
        border-radius: 14px;
        border: 1px solid var(--border-subtle);
        margin-bottom: 0.75rem;
    }

    button[data-baseweb="tab"] {
        border-radius: 10px !important;
        color: #94A3B8 !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        padding: 0.5rem 1rem !important;
        transition: all 0.18s ease !important;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.20), rgba(129, 140, 248, 0.18)) !important;
        color: #F8FAFC !important;
        border: 1px solid rgba(125, 211, 252, 0.36) !important;
    }

    /* Buttons & Inputs */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #38BDF8 0%, #6366F1 100%) !important;
        color: #070B14 !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.55rem 1.2rem !important;
        box-shadow: 0 6px 20px rgba(56, 189, 248, 0.25) !important;
    }

    .stButton > button[kind="primary"]:hover {
        filter: brightness(1.08);
        transform: translateY(-1px);
    }

    .stTextArea textarea, .stTextInput input {
        background: rgba(12, 19, 36, 0.85) !important;
        border: 1px solid rgba(148, 163, 184, 0.20) !important;
        border-radius: 12px !important;
        color: #F1F5F9 !important;
    }

    .section-heading {
        font-size: 1.18rem;
        font-weight: 700;
        color: #F8FAFC;
        letter-spacing: -0.01em;
        margin: 0.25rem 0 0.2rem 0;
    }

    .section-caption {
        font-size: 0.86rem;
        color: #94A3B8;
        margin-bottom: 1rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Overlap-Free Plotly Styling & Chart Builders
# ---------------------------------------------------------------------------
def base_plotly_layout(
    title: str,
    height: int = 360,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
    margin: dict[str, int] | None = None,
    show_top_legend: bool = True,
) -> dict[str, Any]:
    """Return a clean, consistent, non-overlapping Plotly layout."""
    layout: dict[str, Any] = {
        "paper_bgcolor": "rgba(15, 23, 42, 0.45)",
        "plot_bgcolor": "rgba(10, 17, 32, 0.55)",
        "font": {"color": "#E2E8F0", "family": "Plus Jakarta Sans, Inter, sans-serif", "size": 12},
        "title": {
            "text": title,
            "x": 0.02,
            "xanchor": "left",
            "y": 0.96,
            "font": {"size": 14, "color": "#F8FAFC"},
        },
        "height": height,
        "margin": margin or {"l": 24, "r": 28, "t": 68, "b": 42},
        "xaxis": {
            "title": xaxis_title,
            "gridcolor": "rgba(148, 163, 184, 0.10)",
            "zerolinecolor": "rgba(148, 163, 184, 0.25)",
            "automargin": True,
            "tickfont": {"size": 11, "color": "#94A3B8"},
        },
        "yaxis": {
            "title": yaxis_title,
            "gridcolor": "rgba(148, 163, 184, 0.08)",
            "zerolinecolor": "rgba(148, 163, 184, 0.18)",
            "automargin": True,
            "tickfont": {"size": 11, "color": "#CBD5E1"},
        },
    }
    if show_top_legend:
        layout["legend"] = {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 11, "color": "#CBD5E1"},
            "bgcolor": "rgba(0,0,0,0)",
            "title": {"text": ""},
        }
    return layout


def build_benchmark_band_figure(decision: QuoteDecision) -> go.Figure:
    """Render a 4-track comparison chart (zero overlapping text) with shaded P25-P75 band."""
    p = decision.parsed
    rows = [
        ("SQL Lane Median", decision.sql_median_revenue, "#7DD3FC"),
        ("LightGBM Fair", decision.ml_predicted_revenue, "#34D399"),
        ("Blended Target", decision.blended_fair_rate, "#A5B4FC"),
        ("Carrier Quote", p.quoted_rate, "#FB7185" if decision.variance_pct > 5 else "#38BDF8"),
    ]
    labels = [r[0] for r in rows]
    vals = [float(r[1]) for r in rows]
    colors = [r[2] for r in rows]

    all_x = vals + [decision.sql_p25_revenue, decision.sql_p75_revenue]
    min_x = min(all_x)
    max_x = max(all_x)
    span = max(max_x - min_x, 300.0)
    x_low = max(0.0, min_x - 0.18 * span)
    x_high = max_x + 0.28 * span

    fig = go.Figure()
    fig.add_vrect(
        x0=decision.sql_p25_revenue,
        x1=decision.sql_p75_revenue,
        fillcolor="rgba(56, 189, 248, 0.12)",
        line=dict(color="rgba(56, 189, 248, 0.30)", width=1, dash="dot"),
        annotation_text=f"P25–P75 Band (${decision.sql_p25_revenue:,.0f}–${decision.sql_p75_revenue:,.0f})",
        annotation_position="top left",
        annotation_font=dict(size=10, color="#7DD3FC"),
    )

    for lbl, val, col in rows:
        fig.add_trace(
            go.Scatter(
                x=[x_low, val],
                y=[lbl, lbl],
                mode="lines",
                line=dict(color="rgba(148, 163, 184, 0.22)", width=2),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=vals,
            y=labels,
            mode="markers+text",
            marker=dict(size=13, color=colors, line=dict(color="#070B14", width=1.5)),
            text=[f"  ${v:,.0f}" for v in vals],
            textposition="middle right",
            textfont=dict(size=11, color="#F1F5F9", family="JetBrains Mono, monospace"),
            showlegend=False,
            hovertemplate="%{y}: <b>$%{x:,.0f}</b><extra></extra>",
        )
    )

    layout = base_plotly_layout(
        title="Quote vs. Historical P25–P75 Band & Fair Targets",
        height=290,
        xaxis_title="Linehaul Rate ($ USD)",
        margin={"l": 120, "r": 32, "t": 62, "b": 42},
        show_top_legend=False,
    )
    layout["xaxis"]["range"] = [x_low, x_high]
    layout["xaxis"]["tickprefix"] = "$"
    layout["yaxis"]["categoryorder"] = "array"
    layout["yaxis"]["categoryarray"] = labels
    fig.update_layout(**layout)
    return fig


def build_shap_bar_figure(
    shap_rows: list[dict[str, Any]],
    title: str,
    y_col: str = "label",
    height: int = 360,
) -> go.Figure:
    """Render horizontal SHAP bars with symmetric text padding so labels never collide."""
    df = pd.DataFrame(shap_rows).sort_values("abs_shap", ascending=True).copy()
    vals = df["shap_usd"].astype(float).tolist()
    min_v = min(vals) if vals else 0.0
    max_v = max(vals) if vals else 0.0
    span = max(max_v - min_v, 150.0)
    left_pad = (min(0.0, min_v) - 0.36 * span) if min_v < 0 else -0.05 * span
    right_pad = max(0.0, max_v) + 0.32 * span

    df["direction"] = df["shap_usd"].apply(lambda x: "Increases Cost" if x >= 0 else "Lowers Cost")
    df["fmt"] = df["shap_usd"].apply(lambda v: f"+${v:,.0f}" if v >= 0 else f"-${abs(v):,.0f}")

    fig = px.bar(
        df,
        x="shap_usd",
        y=y_col,
        color="direction",
        orientation="h",
        color_discrete_map={"Increases Cost": "#38BDF8", "Lowers Cost": "#818CF8"},
        text="fmt",
    )
    fig.update_traces(
        textposition="outside",
        cliponaxis=True,
        textfont=dict(size=11, color="#E2E8F0", family="JetBrains Mono, monospace"),
    )
    layout = base_plotly_layout(
        title=title,
        height=height,
        xaxis_title="Cost Impact ($ USD)",
        yaxis_title=None,
        margin={"l": 145, "r": 28, "t": 72, "b": 42},
        show_top_legend=True,
    )
    layout["xaxis"]["range"] = [left_pad, right_pad]
    layout["xaxis"]["tickprefix"] = "$"
    fig.update_layout(**layout)
    return fig


# ---------------------------------------------------------------------------
# Cached Loaders (@st.cache_resource / @st.cache_data)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading LightGBM cost model & SHAP explainer...")
def get_cached_model() -> dict[str, Any]:
    return load_model_artifact(DEFAULT_MODEL_PATH)


@st.cache_data(show_spinner=False)
def get_cached_kpis() -> dict[str, Any]:
    return get_overview_kpis(DEFAULT_DB_PATH)


@st.cache_data(show_spinner=False)
def get_cached_lanes() -> pd.DataFrame:
    return list_lanes(DEFAULT_DB_PATH)


@st.cache_data(show_spinner=False)
def get_cached_named_query(name: str) -> pd.DataFrame:
    return run_named_query(name, db_path=DEFAULT_DB_PATH)


def resolve_gemini_key(sidebar_key: str) -> str:
    """Resolve Gemini key from sidebar BYOK, st.secrets, or .env."""
    if sidebar_key.strip():
        return sidebar_key.strip()
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if str(secret_key).strip():
            return str(secret_key).strip()
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "").strip()


def kpi_tile_html(label: str, value: str, subtext: str, sub_class: str = "") -> str:
    cls = f"kpi-sub {sub_class}".strip()
    return (
        f'<div class="kpi-card">'
        f'  <div>'
        f'    <div class="kpi-label">{label}</div>'
        f'    <div class="kpi-value">{value}</div>'
        f'  </div>'
        f'  <div class="{cls}">{subtext}</div>'
        f"</div>"
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
model_artifact = get_cached_model()
kpis = get_cached_kpis()
lanes_df = get_cached_lanes()
named_queries = parse_named_queries()

with st.sidebar:
    st.markdown("### ShipSense Controls")
    st.caption("Freight Benchmarking, ML Cost Prediction & AI Procurement Copilot")

    byok_input = st.text_input(
        "Gemini API Key (Optional BYOK)",
        type="password",
        placeholder="Leave blank for free Demo Mode",
        help="Runs 100% free without an API key using deterministic regex + DuckDB + LightGBM.",
    )
    active_gemini_key = resolve_gemini_key(byok_input)
    if active_gemini_key:
        st.success("AI Mode: Gemini 2.5 Flash Tool-Calling")
    else:
        st.info("AI Mode: Free Demo Mode (Zero Key)")

    st.divider()
    st.markdown("#### Model & Data Footprint")
    db_size_mb = Path(DEFAULT_DB_PATH).stat().st_size / (1024 * 1024)
    lgb_metrics = model_artifact["metrics"]["lightgbm"]
    base_metrics = model_artifact["metrics"]["baseline"]
    st.markdown(
        f"""
        - **DuckDB Artifact:** `{db_size_mb:.2f} MB` (`85,410` loads)
        - **LightGBM Artifact:** `{model_artifact.get('artifact_size_mb', 0.24):.2f} MB`
        - **2024 Holdout R²:** `{lgb_metrics['r2']:.4f}` vs `{base_metrics['r2']:.4f}`
        - **2024 Holdout MAE:** `${lgb_metrics['mae']:,.2f}` vs `${base_metrics['mae']:,.2f}`
        """
    )
    st.divider()
    st.caption(
        "Applied prototype built on the open **Kaggle Logistics Operations Database** "
        "(2022–2024) paired with simulated RFQ test quotes."
    )


# ---------------------------------------------------------------------------
# Hero Banner & Equal-Height KPI Grid
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="gemini-hero">
        <div class="hero-eyebrow">✦ Freight Intelligence &amp; Procurement Copilot</div>
        <h1 class="hero-title">ShipSense</h1>
        <p class="hero-subtitle">
            DuckDB lane benchmarking, leak-free LightGBM + SHAP cost modeling, and an AI RFQ analyzer
            for instant rate auditing, leakage detection, and carrier negotiation decisions.
        </p>
    </div>
    <div class="transparency-bar">
        <span><strong>Transparency Notice:</strong> Built on the public <strong>Kaggle Logistics Operations Database</strong>
        (85,410 loads across 58 US lanes, 2022–2024) + simulated WhatsApp/email RFQ test quotes.</span>
    </div>
    """,
    unsafe_allow_html=True,
)

top_grid_html = (
    '<div class="kpi-grid">'
    + kpi_tile_html(
        "Network Freight Spend",
        f"${kpis['total_freight_spend'] / 1e6:,.1f}M",
        f"{int(kpis['total_loads']):,} loads • {int(kpis['total_lanes'])} lanes",
    )
    + kpi_tile_html(
        "Median Linehaul Rate",
        f"${kpis['median_rate_per_mile']:.2f}/mi",
        f"Network mean ${kpis['avg_rate_per_mile']:.2f}/mi",
    )
    + kpi_tile_html(
        "On-Time Delivery SLA",
        f"{kpis['on_time_delivery_pct']:.1f}%",
        f"{kpis['avg_delivery_detention_min']:.0f} min avg detention",
    )
    + kpi_tile_html(
        "Fleet Fuel & ML Accuracy",
        f"{kpis['avg_fleet_mpg']:.2f} MPG",
        f"2024 Holdout R²: {lgb_metrics['r2']:.3f}",
        "kpi-sub-emerald",
    )
    + "</div>"
)
st.markdown(top_grid_html, unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(
    [
        "1. Quote & Procurement Copilot",
        "2. Lane Benchmarks & SQL Explorer",
        "3. ML Cost Predictor & SHAP",
    ]
)


# ===========================================================================
# TAB 1: Quote & Procurement Copilot
# ===========================================================================
def _render_decision_card(decision: QuoteDecision) -> None:
    if not decision.lane_found:
        st.warning(decision.copilot_summary)
        return

    tone = decision.verdict_tone
    p = decision.parsed
    st.markdown(
        f"""
        <div class="roi-header-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.75rem;">
                <div>
                    <div style="font-size:0.73rem; color:#94A3B8; text-transform:uppercase; letter-spacing:0.06em; font-weight:600;">
                        ROI Procurement Decision Card • {p.parser_mode}
                    </div>
                    <h3 style="margin:0.2rem 0 0 0; color:#F8FAFC; font-size:1.3rem; font-weight:700;">
                        {decision.lane_name} ({int(decision.distance_miles):,} mi) &nbsp;·&nbsp; {p.load_type} · {p.booking_type}
                    </h3>
                </div>
                <span class="verdict-pill verdict-{tone}">{decision.verdict}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    var_class = (
        "kpi-sub-coral"
        if decision.variance_pct > 5
        else ("kpi-sub-emerald" if decision.variance_pct <= 0 else "")
    )
    decision_grid_html = (
        '<div class="kpi-grid">'
        + kpi_tile_html(
            "Carrier Quoted Rate",
            f"${p.quoted_rate:,.0f}",
            f"${decision.quoted_rpm:.2f}/mi • {int(p.weight_lbs):,} lbs",
        )
        + kpi_tile_html(
            "Blended Fair Target",
            f"${decision.blended_fair_rate:,.0f}",
            f"SQL ${decision.sql_median_revenue:,.0f} • ML ${decision.ml_predicted_revenue:,.0f}",
            "kpi-sub-emerald",
        )
        + kpi_tile_html(
            "Variance vs. Market",
            f"{decision.variance_pct:+.1f}%",
            f"Est. savings: ${decision.estimated_savings_usd:,.0f}",
            var_class,
        )
        + kpi_tile_html(
            "Lane SLA & Fuel",
            f"{decision.on_time_delivery_pct:.1f}% OT",
            f"{decision.avg_detention_min:.0f}m detention • {decision.lane_avg_mpg:.2f} MPG",
            "kpi-sub-muted",
        )
        + "</div>"
    )
    st.markdown(decision_grid_html, unsafe_allow_html=True)

    c_left, c_right = st.columns([1.05, 1.0], gap="large")
    with c_left:
        st.markdown(
            f"""
            <div class="insight-panel">
                <div class="section-heading" style="margin-top:0; font-size:1.02rem;">Procurement Intelligence &amp; Risk Notes</div>
                <div class="copilot-callout">
                    <strong>Copilot Recommendation:</strong> {decision.copilot_summary}
                </div>
                <ul class="risk-list">
                    <li><strong>On-Time &amp; Detention Risk:</strong> {decision.on_time_risk_note}</li>
                    <li><strong>Fuel / MPG Efficiency:</strong> {decision.fuel_efficiency_note}</li>
                    <li><strong>Spot vs. Dedicated Spread:</strong> {decision.spot_vs_dedicated_note}</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.plotly_chart(build_benchmark_band_figure(decision), width="stretch")

    with c_right:
        if decision.shap_drivers:
            fig_shap = build_shap_bar_figure(
                decision.shap_drivers,
                title="Local SHAP Cost Drivers (Pre-Booking Features)",
                height=390,
            )
            st.plotly_chart(fig_shap, width="stretch")

        with st.expander("Inspect Parsed RFQ Fields & Tool Execution Trace"):
            st.json(
                {
                    "parsed_rfq": {
                        "origin_city": p.origin_city,
                        "destination_city": p.destination_city,
                        "load_type": p.load_type,
                        "booking_type": p.booking_type,
                        "weight_lbs": p.weight_lbs,
                        "quoted_rate_usd": p.quoted_rate,
                        "transit_days": p.transit_days,
                        "rate_basis": p.rate_basis,
                    },
                    "tool_trace": decision.tool_trace,
                }
            )


with tab1:
    st.markdown('<div class="section-heading">Messy RFQ Quote Analyzer &amp; Procurement Copilot</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Paste an unstructured WhatsApp/email quote or compare a multi-bid carrier CSV against DuckDB lane benchmarks and LightGBM fair-rate targets.</div>',
        unsafe_allow_html=True,
    )

    copilot_mode = st.radio(
        "Workflow Mode",
        ["Single WhatsApp / Email RFQ Quote", "Multi-Bid Carrier CSV Comparison"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if copilot_mode == "Single WhatsApp / Email RFQ Quote":
        preset_names = list(SAMPLE_RFQS.keys())
        col_preset, col_btn = st.columns([3.2, 1.0])
        with col_preset:
            selected_preset = st.selectbox("Sample Simulated RFQ Presets", preset_names)
        if "rfq_text_area" not in st.session_state:
            st.session_state["rfq_text_area"] = SAMPLE_RFQS[preset_names[0]]
        with col_btn:
            st.markdown("<div style='height: 1.72rem;'></div>", unsafe_allow_html=True)
            if st.button("Load Preset", width="stretch"):
                st.session_state["rfq_text_area"] = SAMPLE_RFQS[selected_preset]

        quote_text = st.text_area(
            "Unstructured Carrier Quote (WhatsApp / Email / SMS)",
            key="rfq_text_area",
            height=105,
        )

        if st.button("Analyze Quote & Generate ROI Decision Card", type="primary"):
            with st.spinner("Extracting RFQ terms, querying DuckDB benchmarks, and running LightGBM + SHAP..."):
                decision = analyze_rfq_quote(
                    quote_text=quote_text,
                    api_key=active_gemini_key,
                    artifact=model_artifact,
                    db_path=DEFAULT_DB_PATH,
                )
            _render_decision_card(decision)
        else:
            initial_decision = analyze_rfq_quote(
                quote_text=st.session_state["rfq_text_area"],
                api_key="",
                artifact=model_artifact,
                db_path=DEFAULT_DB_PATH,
            )
            _render_decision_card(initial_decision)

    else:
        st.caption(
            "Upload a carrier bid CSV (`carrier, origin, destination, load_type, booking_type, weight_lbs, quoted_rate, transit_days`) "
            "or inspect the built-in 5-bid tender sample."
        )
        uploaded_csv = st.file_uploader("Upload Multi-Bid CSV (Optional)", type=["csv"])
        bids_input = pd.read_csv(uploaded_csv) if uploaded_csv is not None else pd.read_csv(io.StringIO(SAMPLE_MULTI_BID_CSV))

        st.download_button(
            "Download Sample Multi-Bid CSV",
            data=SAMPLE_MULTI_BID_CSV,
            file_name="shipsense_sample_bids.csv",
            mime="text/csv",
        )
        ranked_bids = analyze_multi_bid_csv(bids_input, artifact=model_artifact, db_path=DEFAULT_DB_PATH)
        st.dataframe(ranked_bids, width="stretch", hide_index=True)

        if not ranked_bids.empty:
            fig_bids = px.bar(
                ranked_bids,
                x="Carrier",
                y=["Quoted ($)", "Fair Target ($)"],
                barmode="group",
                color_discrete_sequence=["#38BDF8", "#34D399"],
            )
            layout_bids = base_plotly_layout(
                title="Carrier Bid Comparison vs. ShipSense Fair Target",
                height=360,
                xaxis_title="Carrier",
                yaxis_title="Rate ($ USD)",
                margin={"l": 48, "r": 24, "t": 72, "b": 44},
            )
            layout_bids["yaxis"]["tickprefix"] = "$"
            fig_bids.update_layout(**layout_bids)
            st.plotly_chart(fig_bids, width="stretch")


# ===========================================================================
# TAB 2: Lane Benchmarks & SQL Explorer
# ===========================================================================
with tab2:
    st.markdown('<div class="section-heading">SQL Freight Intelligence Layer (DuckDB)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Live analytical queries powered by multi-table JOINs, CTEs, and window functions (<code>RANK</code>, <code>DENSE_RANK</code>, <code>PERCENTILE_CONT</code>, <code>LAG</code>) over 85,410 shipments.</div>',
        unsafe_allow_html=True,
    )

    spot_spread_df = get_cached_named_query("spot_vs_dedicated_spread")
    monthly_df = get_cached_named_query("monthly_rate_momentum")
    fleet_df = get_cached_named_query("fleet_ontime_fuel_scorecard")
    leakage_df = get_cached_named_query("cost_leakage_flags")

    v1, v2 = st.columns(2, gap="large")
    with v1:
        top_spread = spot_spread_df.sort_values("spot_vs_dedicated_pct", ascending=False).head(10)
        fig_spread = go.Figure()
        fig_spread.add_trace(
            go.Bar(
                y=top_spread["lane_name"],
                x=top_spread["spot_median_rpm"],
                name="Spot Median $/mi",
                orientation="h",
                marker_color="#38BDF8",
            )
        )
        fig_spread.add_trace(
            go.Bar(
                y=top_spread["lane_name"],
                x=top_spread["dedicated_median_rpm"],
                name="Dedicated Median $/mi",
                orientation="h",
                marker_color="#818CF8",
            )
        )
        layout_spread = base_plotly_layout(
            title="Top 10 Lanes: Spot vs. Dedicated Rate/Mile",
            height=380,
            xaxis_title="Median Rate per Mile ($)",
            margin={"l": 155, "r": 24, "t": 72, "b": 44},
        )
        layout_spread["barmode"] = "group"
        layout_spread["xaxis"]["tickprefix"] = "$"
        layout_spread["yaxis"]["autorange"] = "reversed"
        fig_spread.update_layout(**layout_spread)
        st.plotly_chart(fig_spread, width="stretch")

    with v2:
        fig_mom = go.Figure()
        fig_mom.add_trace(
            go.Bar(
                x=monthly_df["month_start"],
                y=monthly_df["load_volume"],
                name="Monthly Loads",
                yaxis="y2",
                marker_color="rgba(129, 140, 248, 0.25)",
            )
        )
        fig_mom.add_trace(
            go.Scatter(
                x=monthly_df["month_start"],
                y=monthly_df["avg_rate_per_mile"],
                mode="lines+markers",
                name="Avg Rate/Mile ($)",
                line=dict(color="#38BDF8", width=2.5),
                marker=dict(size=5),
            )
        )
        layout_mom = base_plotly_layout(
            title="Monthly Rate/Mile & Volume Momentum (LAG Window)",
            height=380,
            xaxis_title="Dispatch Month",
            yaxis_title="Avg Rate/Mile ($)",
            margin={"l": 56, "r": 56, "t": 72, "b": 44},
        )
        layout_mom["yaxis"]["tickprefix"] = "$"
        layout_mom["yaxis2"] = {
            "title": "Loads",
            "overlaying": "y",
            "side": "right",
            "showgrid": False,
            "tickfont": {"size": 11, "color": "#94A3B8"},
        }
        fig_mom.update_layout(**layout_mom)
        st.plotly_chart(fig_mom, width="stretch")

    v3, v4 = st.columns(2, gap="large")
    with v3:
        fig_fleet = px.scatter(
            fleet_df,
            x="avg_mpg",
            y="delivery_ontime_pct",
            size="completed_trips",
            color="make",
            hover_data=["unit_number", "avg_total_detention_min", "safety_incidents"],
        )
        layout_fleet = base_plotly_layout(
            title="Fleet Efficiency: Fuel MPG vs. On-Time Delivery %",
            height=370,
            xaxis_title="Average Fuel Efficiency (MPG)",
            yaxis_title="On-Time Delivery (%)",
            margin={"l": 56, "r": 24, "t": 76, "b": 44},
        )
        fig_fleet.update_layout(**layout_fleet)
        st.plotly_chart(fig_fleet, width="stretch")

    with v4:
        leak_by_reason = (
            leakage_df.groupby("leakage_reason", as_index=False)
            .agg(flagged_loads=("excess_cost_usd", "count"), recoverable_usd=("excess_cost_usd", "sum"))
            .sort_values("recoverable_usd", ascending=True)
        )
        max_rec = float(leak_by_reason["recoverable_usd"].max()) if not leak_by_reason.empty else 1000.0
        fig_leak = px.bar(
            leak_by_reason,
            x="recoverable_usd",
            y="leakage_reason",
            orientation="h",
            text=leak_by_reason["recoverable_usd"].apply(lambda x: f"${x:,.0f}"),
            color_discrete_sequence=["#FB7185"],
        )
        fig_leak.update_traces(
            textposition="outside",
            cliponaxis=True,
            textfont=dict(size=11, color="#F8FAFC", family="JetBrains Mono, monospace"),
        )
        layout_leak = base_plotly_layout(
            title="Top-500 Cost-Leakage Flags: Recoverable Spend",
            height=370,
            xaxis_title="Recoverable Excess Spend ($ USD)",
            yaxis_title=None,
            margin={"l": 165, "r": 32, "t": 68, "b": 44},
            show_top_legend=False,
        )
        layout_leak["xaxis"]["range"] = [0, max_rec * 1.28]
        layout_leak["xaxis"]["tickprefix"] = "$"
        fig_leak.update_layout(**layout_leak)
        st.plotly_chart(fig_leak, width="stretch")

    st.divider()
    st.markdown('<div class="section-heading">Interactive Read-Only SQL Explorer</div>', unsafe_allow_html=True)
    query_options = {q.title: q for q in named_queries.values()}
    selected_title = st.selectbox("Load Analytical SQL Template (`sql/freight_benchmarks.sql`)", list(query_options.keys()))
    selected_q = query_options[selected_title]
    st.caption(selected_q.description)

    sql_input = st.text_area(
        "DuckDB Read-Only Query Editor (`shipments_fact`, `routes`, `trucks`, `truck_maint_safety`, `driver_scorecard`)",
        value=selected_q.sql,
        height=210,
    )

    run_col, dl_col = st.columns([1.2, 3.0])
    with run_col:
        execute_clicked = st.button("Run SQL Query", type="primary", width="stretch")

    if execute_clicked or "last_sql_df" not in st.session_state:
        t0 = time.perf_counter()
        try:
            res_df = run_readonly_sql(sql_input, db_path=DEFAULT_DB_PATH, limit=1000)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            st.session_state["last_sql_df"] = res_df
            st.session_state["last_sql_ms"] = elapsed_ms
            st.session_state["last_sql_err"] = None
        except Exception as exc:
            st.session_state["last_sql_err"] = str(exc)

    if st.session_state.get("last_sql_err"):
        st.error(f"SQL Validation / Execution Error: {st.session_state['last_sql_err']}")
    elif "last_sql_df" in st.session_state:
        res_df = st.session_state["last_sql_df"]
        st.success(f"Returned {len(res_df):,} rows in {st.session_state['last_sql_ms']:.1f} ms")
        st.dataframe(res_df, width="stretch", hide_index=True)
        with dl_col:
            st.download_button(
                "Download Query Results (CSV)",
                data=res_df.to_csv(index=False),
                file_name="shipsense_sql_results.csv",
                mime="text/csv",
            )


# ===========================================================================
# TAB 3: ML Cost Predictor & SHAP
# ===========================================================================
with tab3:
    st.markdown('<div class="section-heading">Leak-Free LightGBM Cost Predictor &amp; SHAP Explainability</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Chronological split: trained on 2022–2023 bookings (56,754 loads) and evaluated out-of-time on 2024 bookings (28,656 loads) using strictly pre-booking RFQ features.</div>',
        unsafe_allow_html=True,
    )

    mae_imp = 100.0 * (base_metrics["mae"] - lgb_metrics["mae"]) / base_metrics["mae"]
    ml_grid_html = (
        '<div class="kpi-grid">'
        + kpi_tile_html("LightGBM 2024 MAE", f"${lgb_metrics['mae']:,.2f}", f"{mae_imp:.1f}% lower error vs. baseline", "kpi-sub-emerald")
        + kpi_tile_html("Baseline 2024 MAE", f"${base_metrics['mae']:,.2f}", f"Median ${model_artifact['train_median_rpm']:.2f}/mi × distance", "kpi-sub-muted")
        + kpi_tile_html("LightGBM 2024 RMSE", f"${lgb_metrics['rmse']:,.2f}", f"Baseline RMSE ${base_metrics['rmse']:,.2f}")
        + kpi_tile_html("LightGBM 2024 R²", f"{lgb_metrics['r2']:.4f}", f"Baseline R² {base_metrics['r2']:.4f} • MAPE {lgb_metrics['mape_pct']:.1f}%", "kpi-sub-emerald")
        + "</div>"
    )
    st.markdown(ml_grid_html, unsafe_allow_html=True)

    with st.expander("Anti-Leakage Feature Governance (Pre-Booking vs. Excluded Post-Dispatch Fields)"):
        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Allowed Pre-Booking Features (14)**")
            st.code(", ".join(FEATURE_COLUMNS), language="text")
        with g2:
            st.markdown("**Strictly Excluded Post-Dispatch / Leakage Columns**")
            st.code(", ".join(sorted(FORBIDDEN_LEAKAGE_COLUMNS)), language="text")

    c_global, c_scatter = st.columns(2, gap="large")
    with c_global:
        global_shap_df = pd.DataFrame(model_artifact["global_shap"]).sort_values("mean_abs_shap", ascending=True)
        max_gs = float(global_shap_df["mean_abs_shap"].max()) if not global_shap_df.empty else 100.0
        fig_global = px.bar(
            global_shap_df,
            x="mean_abs_shap",
            y="label",
            orientation="h",
            text=global_shap_df["mean_abs_shap"].apply(lambda v: f"${v:,.0f}"),
            color="mean_abs_shap",
            color_continuous_scale=["#1E3A8A", "#38BDF8", "#7DD3FC"],
        )
        fig_global.update_traces(
            textposition="outside",
            cliponaxis=True,
            textfont=dict(size=10, color="#CBD5E1", family="JetBrains Mono, monospace"),
        )
        layout_global = base_plotly_layout(
            title="Global SHAP Feature Importance (2024 Holdout Sample)",
            height=410,
            xaxis_title="Mean |SHAP| Impact ($ USD)",
            yaxis_title=None,
            margin={"l": 145, "r": 32, "t": 68, "b": 44},
            show_top_legend=False,
        )
        layout_global["coloraxis_showscale"] = False
        layout_global["xaxis"]["range"] = [0, max_gs * 1.24]
        layout_global["xaxis"]["tickprefix"] = "$"
        fig_global.update_layout(**layout_global)
        st.plotly_chart(fig_global, width="stretch")

    with c_scatter:
        eval_df = pd.DataFrame(model_artifact["eval_preview"])
        fig_act = go.Figure()
        fig_act.add_trace(
            go.Scattergl(
                x=eval_df["actual_revenue"],
                y=eval_df["baseline_revenue"],
                mode="markers",
                name="Distance Baseline",
                marker=dict(size=5, color="rgba(148, 163, 184, 0.32)"),
            )
        )
        fig_act.add_trace(
            go.Scattergl(
                x=eval_df["actual_revenue"],
                y=eval_df["predicted_revenue"],
                mode="markers",
                name="LightGBM (Leak-Free)",
                marker=dict(size=5, color="rgba(56, 189, 248, 0.72)"),
            )
        )
        max_val = float(max(eval_df["actual_revenue"].max(), eval_df["predicted_revenue"].max()))
        fig_act.add_trace(
            go.Scatter(
                x=[0, max_val],
                y=[0, max_val],
                mode="lines",
                name="Perfect Fit (y = x)",
                line=dict(color="#34D399", dash="dash", width=1.6),
            )
        )
        layout_act = base_plotly_layout(
            title="2024 Holdout: Actual vs. Predicted Revenue",
            height=410,
            xaxis_title="Actual Linehaul Revenue ($)",
            yaxis_title="Predicted Revenue ($)",
            margin={"l": 58, "r": 24, "t": 76, "b": 44},
            show_top_legend=True,
        )
        layout_act["xaxis"]["tickprefix"] = "$"
        layout_act["yaxis"]["tickprefix"] = "$"
        fig_act.update_layout(**layout_act)
        st.plotly_chart(fig_act, width="stretch")

    st.divider()
    st.markdown('<div class="section-heading">Interactive Lane Rate Simulator &amp; Local SHAP</div>', unsafe_allow_html=True)

    sim_c1, sim_c2, sim_c3, sim_c4 = st.columns(4)
    with sim_c1:
        lane_choice = st.selectbox("Select OD Lane", lanes_df["lane_name"].tolist())
    lane_row = lanes_df.loc[lanes_df["lane_name"] == lane_choice].iloc[0]

    with sim_c2:
        sim_load_type = st.selectbox("Equipment Type", ["Dry Van", "Refrigerated"])
        sim_booking = st.selectbox("Booking Type", ["Spot", "Dedicated", "Contract"])
    with sim_c3:
        sim_weight = st.slider("Cargo Weight (lbs)", min_value=5000, max_value=45000, value=28000, step=500)
        sim_pieces = st.slider("Pallet / Piece Count", min_value=1, max_value=30, value=16)
    with sim_c4:
        sim_month = st.slider("Dispatch Month", min_value=1, max_value=12, value=6)
        sim_cust = st.selectbox("Customer Tier", ["Spot", "Dedicated", "Contract"])

    sim_pred = predict_single_quote(
        model_artifact,
        origin_city=str(lane_row["origin_city"]),
        origin_state=str(lane_row["origin_state"]),
        destination_city=str(lane_row["destination_city"]),
        destination_state=str(lane_row["destination_state"]),
        typical_distance_miles=float(lane_row["typical_distance_miles"]),
        typical_transit_days=int(lane_row["typical_transit_days"]),
        load_type=sim_load_type,
        booking_type=sim_booking,
        customer_type=sim_cust,
        weight_lbs=float(sim_weight),
        pieces=int(sim_pieces),
        load_month=int(sim_month),
    )

    sim_grid_html = (
        '<div class="kpi-grid" style="grid-template-columns: repeat(3, minmax(0, 1fr)); margin-top: 0.75rem;">'
        + kpi_tile_html(
            "Predicted Fair Revenue",
            f"${sim_pred.predicted_revenue:,.2f}",
            f"Model base expectation ${sim_pred.base_value:,.0f}",
            "kpi-sub-emerald",
        )
        + kpi_tile_html(
            "Predicted Fair Rate/Mile",
            f"${sim_pred.predicted_rate_per_mile:.3f}/mi",
            f"{int(lane_row['typical_distance_miles']):,} mi • {int(lane_row['typical_transit_days'])}d typical transit",
        )
        + kpi_tile_html(
            "Expected +/-12% Market Band",
            f"${sim_pred.p15_band_low:,.0f} – ${sim_pred.p85_band_high:,.0f}",
            "Pre-accessorial fair linehaul range",
            "kpi-sub-muted",
        )
        + "</div>"
    )
    st.markdown(sim_grid_html, unsafe_allow_html=True)

    local_rows = sim_pred.shap_contributions[:10]
    for r in local_rows:
        r["display"] = f"{r['label']}: {r['value']}"
    fig_local = build_shap_bar_figure(
        local_rows,
        title=f"Local SHAP Attribution — {lane_choice} (Base ${sim_pred.base_value:,.0f} → ${sim_pred.predicted_revenue:,.0f})",
        y_col="display",
        height=390,
    )
    st.plotly_chart(fig_local, width="stretch")
