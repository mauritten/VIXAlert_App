from __future__ import annotations

import pandas as pd
import streamlit as st

import data_spx as dspx
import data_vix as dv
from charts import build_synchronized_figure
from metrics import compute_vix_metrics
from signals import build_aligned_signals

APP_VERSION = "V1.0 Hecho x Mauro C"

st.set_page_config(
    page_title="VIX Alert",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Bulletproof high-contrast dark mode CSS
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Root app, top header bar & sidebar */
    html, body, .stApp, [data-testid="stAppViewContainer"] {
        background-color: #0E1117 !important;
        color: #F3F6FA !important;
    }
    header[data-testid="stHeader"],
    div[data-testid="stToolbar"],
    div[data-testid="stDecoration"] {
        background-color: #0E1117 !important;
        color: #F3F6FA !important;
    }
    header[data-testid="stHeader"] svg,
    header[data-testid="stHeader"] button {
        color: #CBD5E1 !important;
        fill: #CBD5E1 !important;
    }
    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"] > div {
        background-color: #141923 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
        color: #F3F6FA !important;
    }
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #F3F6FA !important;
    }

    /* Main typography */
    .stMarkdown, .stText, p, label, h1, h2, h3, h4, li {
        color: #F3F6FA !important;
    }
    code {
        background-color: #1E293B !important;
        color: #38BDF8 !important;
        padding: 2px 6px !important;
        border-radius: 4px !important;
    }

    /* KPI metric cards & delta badges */
    div[data-testid="stMetric"] {
        background-color: #161C28 !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        border-radius: 10px !important;
        padding: 12px 14px !important;
    }
    div[data-testid="stMetricLabel"] p {
        color: #A8B3C5 !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetricValue"] {
        color: #FFFFFF !important;
        font-size: 1.45rem !important;
    }
    div[data-testid="stMetricDelta"] {
        background-color: #1E293B !important;
        border-radius: 999px !important;
        padding: 2px 10px !important;
        width: fit-content !important;
        margin-top: 4px !important;
    }
    div[data-testid="stMetricDelta"] > div,
    div[data-testid="stMetricDelta"] p,
    div[data-testid="stMetricDelta"] span {
        color: #E2E8F0 !important;
        font-weight: 600 !important;
        font-size: 0.80rem !important;
    }

    /* Buttons (including "?" help button) */
    .stButton > button,
    .stDownloadButton > button,
    button[kind="secondary"] {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        border: 1px solid #475569 !important;
        font-weight: 600 !important;
    }
    .stButton > button:hover,
    .stDownloadButton > button:hover,
    button[kind="secondary"]:hover {
        background-color: #293548 !important;
        border-color: #38BDF8 !important;
        color: #FFFFFF !important;
    }

    /* Selectbox & dropdown menu */
    div[data-baseweb="select"] > div {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        border: 1px solid #475569 !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] input,
    div[data-baseweb="select"] svg {
        color: #F8FAFC !important;
        fill: #F8FAFC !important;
    }
    div[data-baseweb="popover"],
    div[data-baseweb="popover"] > div,
    ul[role="listbox"] {
        background-color: #1E293B !important;
        border: 1px solid #475569 !important;
    }
    li[role="option"] {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
    }
    li[role="option"]:hover,
    li[role="option"][aria-selected="true"] {
        background-color: #334155 !important;
        color: #FFFFFF !important;
    }

    /* Expander (Advanced Parameters) */
    div[data-testid="stExpander"] {
        background-color: #161C28 !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        border-radius: 8px !important;
    }
    div[data-testid="stExpander"] summary,
    div[data-testid="stExpander"] summary span,
    div[data-testid="stExpander"] svg {
        color: #F3F6FA !important;
        fill: #F3F6FA !important;
    }

    /* Help Modal Dialog ("?" button) */
    div[role="dialog"],
    div[data-testid="stDialog"] > div,
    div[data-testid="stModal"] > div {
        background-color: #141923 !important;
        color: #F3F6FA !important;
        border: 1px solid #334155 !important;
    }
    div[role="dialog"] h1,
    div[role="dialog"] h2,
    div[role="dialog"] h3,
    div[role="dialog"] p,
    div[role="dialog"] li,
    div[role="dialog"] strong,
    div[role="dialog"] span {
        color: #F3F6FA !important;
    }
    div[role="dialog"] button[aria-label="Close"],
    div[role="dialog"] button[aria-label="Close"] svg {
        color: #F3F6FA !important;
        fill: #F3F6FA !important;
    }

    /* Radio labels */
    div[role="radiogroup"] label span {
        color: #F3F6FA !important;
    }

    /* Signal badges */
    .signal-badge {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.92rem;
        letter-spacing: 0.3px;
    }
    .badge-none {
        background-color: rgba(34, 197, 94, 0.16);
        color: #4ADE80 !important;
        border: 1px solid rgba(74, 222, 128, 0.45);
    }
    .badge-yellow {
        background-color: rgba(250, 204, 21, 0.18);
        color: #FACC15 !important;
        border: 1px solid rgba(250, 204, 21, 0.55);
    }
    .badge-red {
        background-color: rgba(239, 68, 68, 0.20);
        color: #F87171 !important;
        border: 1px solid rgba(248, 113, 113, 0.60);
    }
    .footer-note {
        margin-top: 28px;
        padding-top: 12px;
        border-top: 1px solid rgba(255, 255, 255, 0.08);
        color: #8B97AB !important;
        font-size: 0.82rem;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _render_help_content() -> None:
    st.markdown(
        """
        ### How to Read the VIX RTH Alert Monitor

        This tool tracks intraday **VIX** volatility stress during US **Regular Trading Hours
        (RTH: 09:00–16:59 ET)**—filtering out overnight/pre-market spikes—and plots alert signals
        directly onto the **S&P 500 (SPX / ^GSPC)**.

        ---

        **1. Intraday RTH Z-Score (`Z_RTH`)**
        * Formula: `(Today's RTH High - Mean(prior W Closes)) / StdDev(prior W Closes)`.
        * Measures how many standard deviations (`σ`) today's RTH high stands above the recent rolling mean.
        * **Condition 1 (red dashed line):** triggered when `Z_RTH >= +2.0σ` (equivalent to breaking the upper `W`-session Bollinger Band intraday).

        **2. Intraday RTH Percentile (`Pct_RTH`)**
        * Formula: percentage of the previous `W` daily RTH highs exceeded by today's `RTH High`.
        * **Orange dotted line (`80%`):** elevated stress / watchlist zone.
        * **Condition 2 (red dashed line `95%`):** triggered when `Pct_RTH >= 95%`.

        **3. Signals on the S&P 500 (SPX) Chart**
        * **Yellow Circle:** **exactly 1** condition is met (`Z_RTH only` or `Pct_RTH only`).
        * **Red Diamond:** **both** conditions are met simultaneously (`Z_RTH >= 2.0σ` **AND** `Pct_RTH >= 95%`).
        * **White-bordered dot:** highlights the latest trading session available.

        **4. Strict Causality & Navigation**
        * All rolling statistics use strictly prior closed sessions (`shift(1)`): **zero look-ahead bias**.
        * All valid historical sessions remain loaded in the chart: you can drag/pan left at any time to inspect earlier dates, and double-click or click Autoscale to refit the Y-axis.
        * The local SQLite cache refreshes automatically once per new US trading day (NY time), or on demand via **Refresh Data Now**.
        """
    )


if hasattr(st, "dialog"):
    @st.dialog("VIX RTH Alert Monitor — User Guide", width="large")
    def show_help_modal() -> None:
        _render_help_content()
else:
    def show_help_modal() -> None:
        st.session_state["show_help_inline"] = not st.session_state.get("show_help_inline", False)


@st.cache_data(show_spinner=False, ttl=3600)
def load_market_data(refresh_token: int, force_refresh: bool) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    """Loads VIX (1h RTH + 5y 1d) and SPX (5y 1d) using automatic daily SQLite caching."""
    _ = refresh_token
    df_vix, _, st_vix = dv.get_vix_data(force_refresh=force_refresh)
    df_spx, st_spx = dspx.get_spx_data(force_refresh=force_refresh)
    return df_vix, df_spx, st_vix, st_spx


if "refresh_token" not in st.session_state:
    st.session_state["refresh_token"] = 0
if "pending_force_refresh" not in st.session_state:
    st.session_state["pending_force_refresh"] = False

# ------------------------------------------------------------------
# Top header with "?" help button on the left
# ------------------------------------------------------------------
col_help, col_title = st.columns([0.055, 0.945], vertical_alignment="center")
with col_help:
    if st.button("?", help="How to read the charts and metric formulas"):
        show_help_modal()
with col_title:
    st.markdown(
        "<h2 style='margin:0; padding:0;'>VIX Alert</h2>"
        "<p style='margin:2px 0 0 0; color:#A8B3C5; font-size:0.93rem;'>"
        "Intraday RTH VIX Z-Score + Rolling Percentile with Synchronized Signals on SPX"
        "</p>",
        unsafe_allow_html=True,
    )

if st.session_state.get("show_help_inline", False) and not hasattr(st, "dialog"):
    with st.expander("VIX RTH Alert Monitor — User Guide", expanded=True):
        _render_help_content()

# ------------------------------------------------------------------
# Sidebar controls
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Indicator Controls")

    if st.button("Refresh Data Now", width="stretch"):
        st.session_state["refresh_token"] += 1
        st.session_state["pending_force_refresh"] = True
        load_market_data.clear()

    window = st.slider(
        "Rolling Window (sessions)",
        min_value=60,
        max_value=300,
        value=220,
        step=5,
        help="Number of prior closed sessions used to compute Z_RTH and RTH Percentile (default: 220).",
    )

    horizon_options = {
        "1 Month": 21,
        "3 Months": 63,
        "6 Months": 126,
        "1 Year": 252,
        "2 Years": 504,
        "3 Years": 756,
        "All": None,
    }
    horizon_label = st.selectbox(
        "Visible Chart Horizon",
        options=list(horizon_options.keys()),
        index=4,  # 2 Years default
    )
    horizon_bars = horizon_options[horizon_label]

    with st.expander("Advanced Parameters", expanded=False):
        z_threshold = st.slider(
            "Z_RTH Threshold (σ)",
            min_value=1.0,
            max_value=3.5,
            value=2.0,
            step=0.1,
        )
        pct_warn = st.slider(
            "Percentile Reference Line (%)",
            min_value=50,
            max_value=90,
            value=80,
            step=5,
        )
        pct_alert = st.slider(
            "Percentile Alert Threshold (%)",
            min_value=85,
            max_value=99,
            value=95,
            step=1,
        )
        show_vertical_bands = st.checkbox(
            "Shade Red Signal Sessions",
            value=False,
        )

# ------------------------------------------------------------------
# Data loading & quantitative pipeline (Phases 1 -> 2 -> 3)
# ------------------------------------------------------------------
force_flag = st.session_state.pop("pending_force_refresh", False)
with st.spinner("Loading VIX (1h RTH) and SPX (^GSPC) market data..."):
    try:
        df_vix, df_spx, st_vix, st_spx = load_market_data(
            refresh_token=st.session_state["refresh_token"],
            force_refresh=force_flag,
        )
    except Exception as exc:
        st.error(f"Failed to load or refresh market data: {exc}")
        st.stop()

df_metrics = compute_vix_metrics(
    df_vix,
    window=window,
    z_threshold=z_threshold,
    pct_warn=float(pct_warn),
    pct_alert=float(pct_alert),
)
df_sig, align_info = build_aligned_signals(df_metrics, df_spx, drop_warmup=True)

if df_sig.empty:
    st.warning("Not enough valid sessions for the selected rolling window.")
    st.stop()

# df_view drives KPI counts & table; full df_sig is passed to Plotly so panning left reveals all history
df_view = df_sig.tail(horizon_bars).copy() if horizon_bars is not None else df_sig.copy()

# Cache & refresh status in sidebar
with st.sidebar:
    st.markdown("---")
    st.markdown("### Data Status")
    mode_txt = "Fresh Download (Yahoo)" if (st_vix["refreshed"] or st_spx["refreshed"]) else "Daily SQLite Cache"
    st.caption(f"Source: {mode_txt}")
    st.caption(f"Last Updated (NY): {st_vix['last_updated_et']}")
    st.caption(f"Latest Aligned Date: {align_info['last_aligned_date']}")
    st.caption(f"Stored 1h RTH Bars: {st_vix['total_hourly_rth']:,}")
    st.caption(f"Valid Sessions (W={window}): {len(df_sig):,}")
    if align_info["date_mismatch"]:
        st.warning(
            f"Close date mismatch: VIX={align_info['last_vix_date']} vs SPX={align_info['last_spx_date']}."
        )

# ------------------------------------------------------------------
# Latest session KPI cards
# ------------------------------------------------------------------
last_date = df_sig.index[-1]
last = df_sig.iloc[-1]
prev = df_sig.iloc[-2] if len(df_sig) >= 2 else last

spx_chg_pct = ((last["SPX_Close"] / prev["SPX_Close"]) - 1.0) * 100.0 if prev["SPX_Close"] else 0.0
vix_chg = last["High"] - prev["High"]

sig_color = last["Signal_Color"]
if sig_color == "RED":
    badge_html = f"<span class='signal-badge badge-red'>RED — {last['Signal_Detail']}</span>"
elif sig_color == "YELLOW":
    badge_html = f"<span class='signal-badge badge-yellow'>YELLOW — {last['Signal_Detail']}</span>"
else:
    badge_html = "<span class='signal-badge badge-none'>NO SIGNAL — Normal Regime</span>"

st.markdown(
    f"<div style='margin: 10px 0 14px 0; display:flex; align-items:center; gap:14px; flex-wrap:wrap;'>"
    f"<span style='color:#A8B3C5; font-weight:600;'>Latest Session ({last_date}):</span>"
    f"{badge_html}"
    f"</div>",
    unsafe_allow_html=True,
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("SPX Close", f"{last['SPX_Close']:,.2f}", f"{spx_chg_pct:+.2f}%")
k2.metric("VIX RTH High", f"{last['High']:.2f}", f"{vix_chg:+.2f} pts")
k3.metric(f"Z_RTH ({window}d)", f"{last['Z_RTH']:.2f}σ", f"Threshold {z_threshold:.1f}σ")
k4.metric(f"RTH Percentile ({window}d)", f"{last['Pct_RTH']:.1f}%", f"Alert {pct_alert}%")
k5.metric(
    f"Signals ({horizon_label})",
    f"{int((df_view['Signal_Color'] == 'RED').sum())} R / {int((df_view['Signal_Color'] == 'YELLOW').sum())} Y",
    f"{len(df_view)} sessions",
)

# ------------------------------------------------------------------
# Synchronized 3-panel interactive chart (full history loaded)
# ------------------------------------------------------------------
fig = build_synchronized_figure(
    df_sig,
    window=window,
    z_threshold=z_threshold,
    pct_warn=float(pct_warn),
    pct_alert=float(pct_alert),
    visible_bars=horizon_bars,
    show_vertical_bands=show_vertical_bands,
)
st.plotly_chart(
    fig,
    width="stretch",
    key=f"main_chart_{horizon_label}_{window}_{z_threshold}_{pct_warn}_{pct_alert}_{show_vertical_bands}_{st.session_state['refresh_token']}",
    config={"scrollZoom": True, "displaylogo": False},
)

# ------------------------------------------------------------------
# Auditable session table + CSV / HTML exports
# ------------------------------------------------------------------
st.markdown("### Session Audit & Data Export")

tab_col1, tab_col2, tab_col3 = st.columns([0.52, 0.24, 0.24], vertical_alignment="bottom")
with tab_col1:
    table_mode = st.radio(
        "Table filter:",
        options=["Last 20 sessions", "Signal days only (Yellow / Red)", "Full visible range"],
        horizontal=True,
    )

cols_export = [
    "High", "Close", "BB_Upper_RTH", "Z_RTH", "Pct_RTH",
    "SPX_Close", "Signal_Color", "Signal_Detail", "Source",
]
df_table = df_view[cols_export].copy()
if table_mode == "Last 20 sessions":
    df_table = df_table.tail(20)
elif table_mode == "Signal days only (Yellow / Red)":
    df_table = df_table[df_table["Signal_Color"].isin(["YELLOW", "RED"])]

df_table_disp = df_table.sort_index(ascending=False).rename(
    columns={
        "High": "VIX_RTH_High",
        "Close": "VIX_RTH_Close",
        "BB_Upper_RTH": f"Upper_Band_+{z_threshold:.1f}σ",
        "Z_RTH": "Z_RTH (σ)",
        "Pct_RTH": "RTH_Percentile (%)",
        "SPX_Close": "SPX_Close",
        "Signal_Color": "Signal",
        "Signal_Detail": "Trigger_Detail",
        "Source": "VIX_Source",
    }
)

csv_bytes = df_view[cols_export].to_csv().encode("utf-8")
html_bytes = fig.to_html(include_plotlyjs="cdn").encode("utf-8")

with tab_col2:
    st.download_button(
        label="Download CSV",
        data=csv_bytes,
        file_name=f"vix_rth_spx_alerts_W{window}_{last_date}.csv",
        mime="text/csv",
        width="stretch",
    )
with tab_col3:
    st.download_button(
        label="Export Interactive HTML",
        data=html_bytes,
        file_name=f"vix_rth_spx_alerts_W{window}_{last_date}.html",
        mime="text/html",
        width="stretch",
    )

st.dataframe(
    df_table_disp.style.format(
        {
            "VIX_RTH_High": "{:.2f}",
            "VIX_RTH_Close": "{:.2f}",
            f"Upper_Band_+{z_threshold:.1f}σ": "{:.2f}",
            "Z_RTH (σ)": "{:.2f}",
            "RTH_Percentile (%)": "{:.1f}%",
            "SPX_Close": "{:,.2f}",
        }
    ),
    width="stretch",
    height=340,
)

st.markdown(
    f"<div class='footer-note'>VIX RTH Alert & SPX Monitor ({APP_VERSION}) | "
    f"Market Data: Yahoo Finance (^VIX 1h RTH + ^GSPC 1d) with daily SQLite cache</div>",
    unsafe_allow_html=True,
)