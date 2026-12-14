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
# Deep-Slate + Ice-Blue Dark Glassmorphic Styling (No Yellow)
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
    :root {
        --bg-main: #0B1220;
        --bg-card: rgba(17, 28, 48, 0.72);
        --border-ice: rgba(56, 189, 248, 0.22);
        --ice-primary: #38BDF8;
        --ice-soft: #7DD3FC;
        --text-main: #E2E8F0;
        --text-muted: #94A3B8;
        --emerald: #34D399;
        --coral: #FB7185;
        --indigo: #818CF8;
    }

    .stApp {
        background: radial-gradient(circle at 12% 8%, rgba(56, 189, 248, 0.09), transparent 38%),
                    radial-gradient(circle at 88% 12%, rgba(129, 140, 248, 0.08), transparent 36%),
                    linear-gradient(180deg, #09101D 0%, #0D1628 100%);
        color: var(--text-main);
    }

    section[data-testid="stSidebar"] {
        background: rgba(10, 17, 31, 0.94);
        border-right: 1px solid rgba(56, 189, 248, 0.16);
    }

    .glass-hero {
        background: linear-gradient(135deg, rgba(17, 28, 48, 0.85), rgba(13, 24, 42, 0.9));
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 16px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1rem;
        backdrop-filter: blur(12px);
        box-shadow: 0 12px 32px rgba(2, 8, 23, 0.45);
    }

    .hero-badge {
        display: inline-block;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: #7DD3FC;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.32);
        margin-bottom: 0.55rem;
    }

    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0;
        color: #F8FAFC;
        letter-spacing: -0.02em;
    }

    .hero-subtitle {
        font-size: 0.94rem;
        color: #94A3B8;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }

    .kpi-card {
        background: rgba(17, 28, 48, 0.74);
        border: 1px solid rgba(56, 189, 248, 0.20);
        border-radius: 14px;
        padding: 0.95rem 1.15rem;
        backdrop-filter: blur(10px);
        transition: border-color 0.2s ease, transform 0.2s ease;
    }

    .kpi-card:hover {
        border-color: rgba(56, 189, 248, 0.45);
        transform: translateY(-1px);
    }

    .kpi-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8;
        margin-bottom: 0.28rem;
    }

    .kpi-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #F1F5F9;
        line-height: 1.2;
    }

    .kpi-delta {
        font-size: 0.78rem;
        color: #7DD3FC;
        margin-top: 0.25rem;
    }

    .roi-card {
        background: linear-gradient(145deg, rgba(17, 29, 50, 0.88), rgba(12, 21, 38, 0.92));
        border: 1px solid rgba(56, 189, 248, 0.30);
        border-radius: 16px;
        padding: 1.25rem 1.4rem;
        margin-top: 0.5rem;
        box-shadow: 0 10px 28px rgba(2, 6, 23, 0.45);
    }

    .verdict-pill {
        display: inline-block;
        padding: 0.28rem 0.85rem;
        border-radius: 999px;
        font-size: 0.80rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }

    .verdict-favorable {
        background: rgba(52, 211, 153, 0.14);
        color: #34D399;
        border: 1px solid rgba(52, 211, 153, 0.4);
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

    .transparency-note {
        background: rgba(15, 23, 42, 0.72);
        border-left: 3px solid #38BDF8;
        border-radius: 0 10px 10px 0;
        padding: 0.65rem 0.95rem;
        font-size: 0.83rem;
        color: #CBD5E1;
        margin-bottom: 1rem;
    }

    div[data-baseweb="tab-list"] {
        gap: 0.5rem;
        background: rgba(15, 23, 42, 0.65);
        padding: 0.35rem;
        border-radius: 12px;
        border: 1px solid rgba(56, 189, 248, 0.16);
    }

    button[data-baseweb="tab"] {
        border-radius: 9px !important;
        color: #94A3B8 !important;
        font-weight: 600 !important;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        background: rgba(56, 189, 248, 0.16) !important;
        color: #7DD3FC !important;
        border: 1px solid rgba(56, 189, 248, 0.35) !important;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15, 23, 42, 0.55)",
    font=dict(color="#E2E8F0", family="sans-serif"),
    margin=dict(l=16, r=16, t=42, b=16),
    xaxis=dict(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.16)"),
    yaxis=dict(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.16)"),
)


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
    """Resolve Gemini key from sidebar BYOK, st.secrets, or .env without failing if secrets.toml is absent."""
    if sidebar_key.strip():
        return sidebar_key.strip()
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if str(secret_key).strip():
            return str(secret_key).strip()
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "").strip()


def render_kpi_card(label: str, value: str, delta: str) -> str:
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-delta">{delta}</div>'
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
        placeholder="Paste key or leave blank for free Demo Mode",
        help="Runs 100% free without a key using deterministic regex + DuckDB + LightGBM.",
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
        - **DuckDB Artifact:** `{db_size_mb:.2f} MB` (`85,410` shipments)
        - **LightGBM Artifact:** `{model_artifact.get('artifact_size_mb', 0.24):.2f} MB`
        - **2024 Holdout R²:** `{lgb_metrics['r2']:.4f}` vs Baseline `{base_metrics['r2']:.4f}`
        - **2024 Holdout MAE:** `${lgb_metrics['mae']:,.2f}` vs `${base_metrics['mae']:,.2f}`
        """
    )
    st.divider()
    st.caption(
        "Data Transparency: Independent applied prototype built on the open **Kaggle Logistics Operations Database** "
        "(2022–2024) + simulated RFQ test quotes."
    )


# ---------------------------------------------------------------------------
# Hero Banner & Top Network KPIs
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="glass-hero">
        <div class="hero-badge">Freight Intelligence &amp; Procurement Copilot</div>
        <h1 class="hero-title">ShipSense</h1>
        <p class="hero-subtitle">
            DuckDB lane benchmarking, leak-free LightGBM + SHAP cost modeling, and an AI RFQ analyzer
            for instant rate benchmarking, leakage detection, and carrier negotiation decisions.
        </p>
    </div>
    <div class="transparency-note">
        <strong>Dataset &amp; Simulation Notice:</strong> Built on the open <strong>Kaggle Logistics Operations Database</strong>
        (85,410 loads &amp; trips across 58 US lanes, 2022–2024) paired with simulated WhatsApp/email RFQ test quotes.
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
k1.markdown(
    render_kpi_card(
        "Network Freight Spend",
        f"${kpis['total_freight_spend'] / 1e6:,.1f}M",
        f"{int(kpis['total_loads']):,} loads across {int(kpis['total_lanes'])} lanes",
    ),
    unsafe_allow_html=True,
)
k2.markdown(
    render_kpi_card(
        "Median Linehaul Rate",
        f"${kpis['median_rate_per_mile']:.2f}/mi",
        f"Network avg ${kpis['avg_rate_per_mile']:.2f}/mi",
    ),
    unsafe_allow_html=True,
)
k3.markdown(
    render_kpi_card(
        "On-Time Delivery SLA",
        f"{kpis['on_time_delivery_pct']:.1f}%",
        f"Avg delivery detention {kpis['avg_delivery_detention_min']:.0f} min",
    ),
    unsafe_allow_html=True,
)
k4.markdown(
    render_kpi_card(
        "Fleet Fuel Efficiency",
        f"{kpis['avg_fleet_mpg']:.2f} MPG",
        "LightGBM 2024 R²: " + f"{lgb_metrics['r2']:.3f}",
    ),
    unsafe_allow_html=True,
)

st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)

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
        <div class="roi-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div>
                    <span style="font-size:0.78rem; color:#94A3B8; text-transform:uppercase; letter-spacing:0.05em;">
                        ROI Procurement Decision Card • {p.parser_mode}
                    </span>
                    <h3 style="margin:0.15rem 0 0 0; color:#F8FAFC;">
                        {decision.lane_name} ({int(decision.distance_miles):,} mi) &nbsp;|&nbsp; {p.load_type} • {p.booking_type}
                    </h3>
                </div>
                <span class="verdict-pill verdict-{tone}">{decision.verdict}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Carrier Quoted Rate",
        f"${p.quoted_rate:,.0f}",
        f"${decision.quoted_rpm:.2f}/mi • {int(p.weight_lbs):,} lbs",
    )
    m2.metric(
        "Blended Fair Target",
        f"${decision.blended_fair_rate:,.0f}",
        f"SQL ${decision.sql_median_revenue:,.0f} | ML ${decision.ml_predicted_revenue:,.0f}",
    )
    m3.metric(
        "Variance vs Market",
        f"{decision.variance_pct:+.1f}%",
        f"Est. Savings: ${decision.estimated_savings_usd:,.0f}",
    )
    m4.metric(
        "Lane SLA & Fuel",
        f"{decision.on_time_delivery_pct:.1f}% OT",
        f"{decision.avg_detention_min:.0f}m detention • {decision.lane_avg_mpg:.2f} MPG",
    )

    c_left, c_right = st.columns([1.15, 1.0])
    with c_left:
        st.markdown("##### Procurement Intelligence & Risk Notes")
        st.info(f"**Copilot Summary:** {decision.copilot_summary}")
        st.markdown(
            f"""
            - **On-Time & Detention Risk:** {decision.on_time_risk_note}
            - **Fuel / MPG Efficiency Note:** {decision.fuel_efficiency_note}
            - **Spot vs. Dedicated Context:** {decision.spot_vs_dedicated_note}
            """
        )

        # Bullet / benchmark bar chart
        fig_band = go.Figure()
        fig_band.add_trace(
            go.Bar(
                x=[decision.sql_p75_revenue - decision.sql_p25_revenue],
                y=["Market Band"],
                base=[decision.sql_p25_revenue],
                orientation="h",
                name="Historical P25–P75",
                marker_color="rgba(56, 189, 248, 0.28)",
                hovertemplate="P25: $%{base:,.0f}<br>P75: $%{x:,.0f}<extra></extra>",
            )
        )
        for label, val, color, symbol in [
            ("SQL Median", decision.sql_median_revenue, "#7DD3FC", "diamond"),
            ("LightGBM Fair", decision.ml_predicted_revenue, "#34D399", "circle"),
            ("Quoted Rate", p.quoted_rate, "#FB7185" if decision.variance_pct > 5 else "#38BDF8", "star"),
        ]:
            fig_band.add_trace(
                go.Scatter(
                    x=[val],
                    y=["Market Band"],
                    mode="markers+text",
                    name=label,
                    text=[f"{label}: ${val:,.0f}"],
                    textposition="top center",
                    marker=dict(size=14, color=color, symbol=symbol),
                )
            )
        fig_band.update_layout(
            **PLOTLY_LAYOUT,
            title="Quoted Rate vs. Historical P25–P75 & LightGBM Target",
            height=240,
            showlegend=True,
            legend=dict(orientation="h", y=-0.25),
        )
        fig_band.update_yaxes(showticklabels=False)
        st.plotly_chart(fig_band, width="stretch")

    with c_right:
        st.markdown("##### Local SHAP Cost Drivers (Pre-Booking)")
        shap_df = pd.DataFrame(decision.shap_drivers)
        if not shap_df.empty:
            shap_df["direction"] = shap_df["shap_usd"].apply(
                lambda x: "Increases Cost" if x >= 0 else "Lowers Cost"
            )
            shap_df = shap_df.sort_values("abs_shap", ascending=True)
            fig_shap = px.bar(
                shap_df,
                x="shap_usd",
                y="label",
                color="direction",
                orientation="h",
                color_discrete_map={"Increases Cost": "#38BDF8", "Lowers Cost": "#818CF8"},
                text=shap_df["shap_usd"].apply(lambda v: f"{v:+,.0f}$"),
                title="Top Feature Contributions to Fair Cost ($)",
            )
            fig_shap.update_layout(**PLOTLY_LAYOUT, height=340, showlegend=True)
            fig_shap.update_traces(textposition="outside", cliponaxis=False)
            st.plotly_chart(fig_shap, width="stretch")

    with st.expander("Parsed Quote Fields & Tool Execution Trace"):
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
    st.markdown("### Messy RFQ Quote Analyzer & Procurement Copilot")
    copilot_mode = st.radio(
        "Workflow",
        ["Single WhatsApp / Email RFQ Quote", "Multi-Bid Carrier CSV Comparison"],
        horizontal=True,
    )

    if copilot_mode == "Single WhatsApp / Email RFQ Quote":
        preset_names = list(SAMPLE_RFQS.keys())
        col_preset, col_btn = st.columns([3, 1])
        with col_preset:
            selected_preset = st.selectbox("Load Sample Simulated RFQ Quote", preset_names)
        if "rfq_text_area" not in st.session_state:
            st.session_state["rfq_text_area"] = SAMPLE_RFQS[preset_names[0]]
        with col_btn:
            st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
            if st.button("Load Preset into Editor", width="stretch"):
                st.session_state["rfq_text_area"] = SAMPLE_RFQS[selected_preset]

        quote_text = st.text_area(
            "Paste Unstructured Carrier Quote (WhatsApp / Email / SMS)",
            key="rfq_text_area",
            height=120,
        )

        if st.button("Analyze Quote & Generate ROI Decision Card", type="primary"):
            with st.spinner("Running RFQ extraction, DuckDB benchmark, and LightGBM + SHAP..."):
                decision = analyze_rfq_quote(
                    quote_text=quote_text,
                    api_key=active_gemini_key,
                    artifact=model_artifact,
                    db_path=DEFAULT_DB_PATH,
                )
            _render_decision_card(decision)
        else:
            # Auto-render initial sample so recruiters immediately see the full ROI Decision Card on first load
            initial_decision = analyze_rfq_quote(
                quote_text=st.session_state["rfq_text_area"],
                api_key="",
                artifact=model_artifact,
                db_path=DEFAULT_DB_PATH,
            )
            _render_decision_card(initial_decision)

    else:
        st.caption(
            "Upload a multi-bid carrier CSV (`carrier, origin, destination, load_type, booking_type, weight_lbs, quoted_rate, transit_days`) "
            "or evaluate the built-in 5-bid tender sample."
        )
        uploaded_csv = st.file_uploader("Upload Multi-Bid CSV (Optional)", type=["csv"])
        if uploaded_csv is not None:
            bids_input = pd.read_csv(uploaded_csv)
        else:
            bids_input = pd.read_csv(io.StringIO(SAMPLE_MULTI_BID_CSV))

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
                title="Carrier Bid Comparison vs. ShipSense Fair Target ($)",
            )
            fig_bids.update_layout(**PLOTLY_LAYOUT, height=340)
            st.plotly_chart(fig_bids, width="stretch")


# ===========================================================================
# TAB 2: Lane Benchmarks & SQL Explorer
# ===========================================================================
with tab2:
    st.markdown("### SQL Freight Intelligence Layer (DuckDB)")
    st.caption(
        "All tables and charts below execute directly against the compact `shipsense.duckdb` database "
        "using the multi-table JOINs, CTEs, and window functions in `sql/freight_benchmarks.sql`."
    )

    # Analytical Visuals backed by named SQL queries
    spot_spread_df = get_cached_named_query("spot_vs_dedicated_spread")
    monthly_df = get_cached_named_query("monthly_rate_momentum")
    fleet_df = get_cached_named_query("fleet_ontime_fuel_scorecard")
    leakage_df = get_cached_named_query("cost_leakage_flags")

    v1, v2 = st.columns(2)
    with v1:
        top_spread = spot_spread_df.sort_values("spot_vs_dedicated_pct", ascending=False).head(12)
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
        fig_spread.update_layout(
            **PLOTLY_LAYOUT,
            barmode="group",
            height=380,
            title="Top Lanes by Spot vs. Dedicated Rate/Mile Spread",
        )
        fig_spread.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_spread, width="stretch")

    with v2:
        fig_mom = go.Figure()
        fig_mom.add_trace(
            go.Scatter(
                x=monthly_df["month_start"],
                y=monthly_df["avg_rate_per_mile"],
                mode="lines+markers",
                name="Avg $/mi",
                line=dict(color="#38BDF8", width=2.5),
            )
        )
        fig_mom.add_trace(
            go.Bar(
                x=monthly_df["month_start"],
                y=monthly_df["load_volume"],
                name="Monthly Volume",
                yaxis="y2",
                marker_color="rgba(125, 211, 252, 0.22)",
            )
        )
        fig_mom.update_layout(
            **PLOTLY_LAYOUT,
            height=380,
            title="Monthly Network Rate/Mile & Volume Momentum (LAG Window)",
            yaxis2=dict(overlaying="y", side="right", showgrid=False, title="Loads"),
            legend=dict(orientation="h", y=-0.2),
        )
        st.plotly_chart(fig_mom, width="stretch")

    v3, v4 = st.columns(2)
    with v3:
        fig_fleet = px.scatter(
            fleet_df,
            x="avg_mpg",
            y="delivery_ontime_pct",
            size="completed_trips",
            color="make",
            hover_data=["unit_number", "avg_total_detention_min", "safety_incidents"],
            title="Fleet Asset Efficiency: Fuel MPG vs. On-Time Delivery %",
        )
        fig_fleet.update_layout(**PLOTLY_LAYOUT, height=350)
        st.plotly_chart(fig_fleet, width="stretch")

    with v4:
        leak_by_reason = (
            leakage_df.groupby("leakage_reason", as_index=False)
            .agg(flagged_loads=("excess_cost_usd", "count"), recoverable_usd=("excess_cost_usd", "sum"))
        )
        fig_leak = px.bar(
            leak_by_reason.sort_values("recoverable_usd", ascending=True),
            x="recoverable_usd",
            y="leakage_reason",
            orientation="h",
            text=leak_by_reason.sort_values("recoverable_usd", ascending=True)["recoverable_usd"].apply(
                lambda x: f"${x:,.0f}"
            ),
            color_discrete_sequence=["#FB7185"],
            title="Top-500 Cost-Leakage Flags: Recoverable Spend ($)",
        )
        fig_leak.update_layout(**PLOTLY_LAYOUT, height=350)
        fig_leak.update_traces(textposition="outside", cliponaxis=False)
        st.plotly_chart(fig_leak, width="stretch")

    st.divider()
    st.markdown("#### Interactive SQL Explorer (`sql/freight_benchmarks.sql`)")
    query_options = {q.title: q for q in named_queries.values()}
    selected_title = st.selectbox("Load Analytical Query Template", list(query_options.keys()))
    selected_q = query_options[selected_title]
    st.caption(selected_q.description)

    sql_input = st.text_area(
        "Read-Only DuckDB SQL Editor (`shipments_fact`, `routes`, `trucks`, `truck_maint_safety`, `driver_scorecard`)",
        value=selected_q.sql,
        height=230,
    )

    run_col, dl_col = st.columns([1, 3])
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
    st.markdown("### Leak-Free LightGBM Cost Predictor & SHAP Explainability")
    st.caption(
        "Trained chronologically on 2022–2023 bookings (56,754 loads) and evaluated on 2024 holdout bookings "
        "(28,656 loads) using strictly pre-booking RFQ features."
    )

    mae_imp = 100.0 * (base_metrics["mae"] - lgb_metrics["mae"]) / base_metrics["mae"]
    b1, b2, b3, b4 = st.columns(4)
    b1.markdown(
        render_kpi_card("LightGBM 2024 MAE", f"${lgb_metrics['mae']:,.2f}", f"{mae_imp:.1f}% lower error vs Baseline"),
        unsafe_allow_html=True,
    )
    b2.markdown(
        render_kpi_card("Baseline 2024 MAE", f"${base_metrics['mae']:,.2f}", f"Global median ${model_artifact['train_median_rpm']:.2f}/mi × dist"),
        unsafe_allow_html=True,
    )
    b3.markdown(
        render_kpi_card("LightGBM 2024 RMSE", f"${lgb_metrics['rmse']:,.2f}", f"Baseline RMSE ${base_metrics['rmse']:,.2f}"),
        unsafe_allow_html=True,
    )
    b4.markdown(
        render_kpi_card("LightGBM 2024 R²", f"{lgb_metrics['r2']:.4f}", f"Baseline R² {base_metrics['r2']:.4f} | MAPE {lgb_metrics['mape_pct']:.1f}%"),
        unsafe_allow_html=True,
    )

    with st.expander("Anti-Leakage Feature Governance (Interview-Ready Audit)"):
        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Allowed Pre-Booking Features (14)**")
            st.code(", ".join(FEATURE_COLUMNS), language="text")
        with g2:
            st.markdown("**Strictly Excluded Post-Dispatch / Leakage Columns**")
            st.code(", ".join(sorted(FORBIDDEN_LEAKAGE_COLUMNS)), language="text")

    c_global, c_scatter = st.columns(2)
    with c_global:
        global_shap_df = pd.DataFrame(model_artifact["global_shap"]).sort_values("mean_abs_shap", ascending=True)
        fig_global = px.bar(
            global_shap_df,
            x="mean_abs_shap",
            y="label",
            orientation="h",
            color="mean_abs_shap",
            color_continuous_scale=["#1E3A8A", "#38BDF8", "#7DD3FC"],
            title="Global SHAP Feature Importance (Mean |SHAP| USD, 2024 Sample)",
        )
        fig_global.update_layout(**PLOTLY_LAYOUT, height=400, coloraxis_showscale=False)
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
                marker=dict(size=5, color="rgba(148, 163, 184, 0.35)"),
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
                name="Perfect Prediction (y=x)",
                line=dict(color="#34D399", dash="dash", width=1.5),
            )
        )
        fig_act.update_layout(
            **PLOTLY_LAYOUT,
            height=400,
            title="2024 Holdout: Actual vs. Predicted Linehaul Revenue ($)",
            xaxis_title="Actual Revenue ($)",
            yaxis_title="Predicted Revenue ($)",
            legend=dict(orientation="h", y=-0.2),
        )
        st.plotly_chart(fig_act, width="stretch")

    st.divider()
    st.markdown("#### Interactive Lane Rate Simulator & Local SHAP Waterfall")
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

    s1, s2, s3 = st.columns(3)
    s1.metric(
        "Predicted Fair Revenue",
        f"${sim_pred.predicted_revenue:,.2f}",
        f"Base expectation ${sim_pred.base_value:,.0f}",
    )
    s2.metric(
        "Predicted Fair Rate/Mile",
        f"${sim_pred.predicted_rate_per_mile:.3f}/mi",
        f"{int(lane_row['typical_distance_miles']):,} mi • {int(lane_row['typical_transit_days'])}d typical",
    )
    s3.metric(
        "Expected +/-12% Market Band",
        f"${sim_pred.p15_band_low:,.0f} – ${sim_pred.p85_band_high:,.0f}",
        "Pre-accessorial linehaul band",
    )

    local_df = pd.DataFrame(sim_pred.shap_contributions[:10]).sort_values("abs_shap", ascending=True)
    local_df["impact"] = local_df["shap_usd"].apply(lambda v: "Positive (+$)" if v >= 0 else "Negative (-$)")
    local_df["display"] = local_df.apply(lambda r: f"{r['label']} = {r['value']}", axis=1)
    fig_local = px.bar(
        local_df,
        x="shap_usd",
        y="display",
        color="impact",
        orientation="h",
        color_discrete_map={"Positive (+$)": "#38BDF8", "Negative (-$)": "#818CF8"},
        text=local_df["shap_usd"].apply(lambda v: f"{v:+,.0f}$"),
        title=f"Local SHAP Attribution for {lane_choice} (Base ${sim_pred.base_value:,.0f} -> ${sim_pred.predicted_revenue:,.0f})",
    )
    fig_local.update_layout(**PLOTLY_LAYOUT, height=380)
    fig_local.update_traces(textposition="outside", cliponaxis=False)
    st.plotly_chart(fig_local, width="stretch")
