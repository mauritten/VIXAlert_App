from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


DARK_BG = "#0E1117"
PANEL_BG = "#141923"
GRID_COLOR = "rgba(255, 255, 255, 0.08)"
TEXT_COLOR = "#F3F6FA"
MUTED_TEXT = "#A8B3C5"

COLOR_SPX = "#E6EDF7"
COLOR_Z = "#38BDF8"
COLOR_PCT = "#A78BFA"
COLOR_YELLOW = "#FACC15"
COLOR_RED = "#EF4444"
COLOR_WARN80 = "#F59E0B"


def build_synchronized_figure(
    df_full: pd.DataFrame,
    window: int = 220,
    z_threshold: float = 2.0,
    pct_warn: float = 80.0,
    pct_alert: float = 95.0,
    visible_bars: int | None = None,
    show_vertical_bands: bool = False,
) -> go.Figure:
    """
    Builds a 3-panel Plotly figure sharing a single X-axis ("x3") so that:
      - One continuous vertical crosshair spans all 3 panels simultaneously.
      - One unified hover tooltip displays SPX, Z_RTH, and RTH Percentile together.
      - All valid historical rows stay loaded in the chart; `visible_bars` sets
        the initial zoom range so panning left seamlessly reveals earlier history.
    """
    if df_full.empty:
        fig = go.Figure()
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor=DARK_BG,
            plot_bgcolor=PANEL_BG,
            title="No data available for the selected range",
        )
        return fig

    df = df_full.sort_index().copy()
    dates = pd.to_datetime(df.index)

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.065,
        row_heights=[0.44, 0.28, 0.28],
        subplot_titles=(
            "S&P 500 (SPX / ^GSPC) — VIX Alert Signals (Yellow: 1 condition | Red: Both)",
            f"VIX Intraday RTH Z-Score (Rolling Window: {window} sessions) — Threshold +{z_threshold:.1f}σ",
            f"VIX Intraday RTH Percentile (Rolling Window: {window} sessions) — Lines {pct_warn:.0f}% & {pct_alert:.0f}%",
        ),
    )

    # ------------------------------------------------------------------
    # PANEL 1: SPX + Yellow and Red Signals
    # ------------------------------------------------------------------
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df["SPX_Close"],
            mode="lines",
            name="SPX Close",
            line=dict(color=COLOR_SPX, width=1.8),
            customdata=df[["Signal_Label", "Signal_Detail"]].to_numpy(),
            hovertemplate=(
                "<b>SPX Close:</b> %{y:,.2f}  |  <b>Signal:</b> %{customdata[0]} (%{customdata[1]})<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )

    yellow_df = df[df["Signal_Color"] == "YELLOW"]
    if not yellow_df.empty:
        fig.add_trace(
            go.Scatter(
                x=pd.to_datetime(yellow_df.index),
                y=yellow_df["SPX_Close"],
                mode="markers",
                name="Yellow Signal (1 condition)",
                marker=dict(
                    color=COLOR_YELLOW,
                    size=8,
                    symbol="circle",
                    line=dict(color="#111827", width=1.0),
                ),
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )

    red_df = df[df["Signal_Color"] == "RED"]
    if not red_df.empty:
        fig.add_trace(
            go.Scatter(
                x=pd.to_datetime(red_df.index),
                y=red_df["SPX_Close"],
                mode="markers",
                name="Red Signal (Z_RTH + Percentile)",
                marker=dict(
                    color=COLOR_RED,
                    size=9.5,
                    symbol="diamond",
                    line=dict(color="#FFFFFF", width=0.9),
                ),
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )

    last_dt = dates[-1]
    last_row = df.iloc[-1]
    last_sig_color = (
        COLOR_RED if last_row["Signal_Color"] == "RED"
        else (COLOR_YELLOW if last_row["Signal_Color"] == "YELLOW" else "#22C55E")
    )
    fig.add_trace(
        go.Scatter(
            x=[last_dt],
            y=[last_row["SPX_Close"]],
            mode="markers",
            name="Latest Session",
            showlegend=False,
            marker=dict(
                color=last_sig_color,
                size=12,
                symbol="circle",
                line=dict(color="#FFFFFF", width=2.0),
            ),
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )

    # ------------------------------------------------------------------
    # PANEL 2: Z_RTH + Threshold Line (+2.0σ)
    # ------------------------------------------------------------------
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df["Z_RTH"],
            mode="lines",
            name="Z_RTH (σ)",
            line=dict(color=COLOR_Z, width=1.6),
            customdata=df[["High", "BB_Upper_RTH"]].to_numpy(),
            hovertemplate=(
                "<b>Z_RTH:</b> %{y:.2f}σ  |  VIX RTH High: %{customdata[0]:.2f} (Band: %{customdata[1]:.2f})<extra></extra>"
            ),
        ),
        row=2,
        col=1,
    )

    z_hits = df[df["Alert_Z"]]
    if not z_hits.empty:
        fig.add_trace(
            go.Scatter(
                x=pd.to_datetime(z_hits.index),
                y=z_hits["Z_RTH"],
                mode="markers",
                showlegend=False,
                marker=dict(color=COLOR_RED, size=5.5, opacity=0.9),
                hoverinfo="skip",
            ),
            row=2,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=[last_dt],
            y=[last_row["Z_RTH"]],
            mode="markers",
            showlegend=False,
            marker=dict(
                color=COLOR_RED if bool(last_row["Alert_Z"]) else COLOR_Z,
                size=10,
                line=dict(color="#FFFFFF", width=1.8),
            ),
            hoverinfo="skip",
        ),
        row=2,
        col=1,
    )

    fig.add_hline(
        y=z_threshold,
        line_dash="dash",
        line_color=COLOR_RED,
        line_width=1.6,
        annotation_text=f"Threshold +{z_threshold:.1f}σ",
        annotation_position="top left",
        annotation_font=dict(color=COLOR_RED, size=11),
        row=2,
        col=1,
    )
    fig.add_hline(
        y=0.0,
        line_dash="dot",
        line_color="rgba(168, 179, 197, 0.35)",
        line_width=1.0,
        row=2,
        col=1,
    )

    # ------------------------------------------------------------------
    # PANEL 3: RTH Percentile + 80% & 95% Reference Lines
    # ------------------------------------------------------------------
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df["Pct_RTH"],
            mode="lines",
            name="RTH Percentile (%)",
            line=dict(color=COLOR_PCT, width=1.6),
            hovertemplate="<b>RTH Percentile:</b> %{y:.1f}%<extra></extra>",
        ),
        row=3,
        col=1,
    )

    p_hits = df[df["Alert_Pct"]]
    if not p_hits.empty:
        fig.add_trace(
            go.Scatter(
                x=pd.to_datetime(p_hits.index),
                y=p_hits["Pct_RTH"],
                mode="markers",
                showlegend=False,
                marker=dict(color=COLOR_RED, size=5.5, opacity=0.9),
                hoverinfo="skip",
            ),
            row=3,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=[last_dt],
            y=[last_row["Pct_RTH"]],
            mode="markers",
            showlegend=False,
            marker=dict(
                color=COLOR_RED if bool(last_row["Alert_Pct"]) else COLOR_PCT,
                size=10,
                line=dict(color="#FFFFFF", width=1.8),
            ),
            hoverinfo="skip",
        ),
        row=3,
        col=1,
    )

    fig.add_hline(
        y=pct_alert,
        line_dash="dash",
        line_color=COLOR_RED,
        line_width=1.6,
        annotation_text=f"{pct_alert:.0f}th Percentile",
        annotation_position="top left",
        annotation_font=dict(color=COLOR_RED, size=11),
        row=3,
        col=1,
    )
    fig.add_hline(
        y=pct_warn,
        line_dash="dot",
        line_color=COLOR_WARN80,
        line_width=1.4,
        annotation_text=f"{pct_warn:.0f}th Percentile",
        annotation_position="bottom left",
        annotation_font=dict(color=COLOR_WARN80, size=11),
        row=3,
        col=1,
    )

    # ------------------------------------------------------------------
    # Bind ALL 3 panels to a SINGLE X-axis ("x3") for full-height crosshair
    # and single unified hover showing SPX + Z_RTH + Percentile simultaneously
    # ------------------------------------------------------------------
    fig.update_traces(xaxis="x3")
    for sh in fig.layout.shapes:
        if sh.xref in ("x domain", "x2 domain", "x3 domain"):
            sh.xref = "x3 domain"
    for ann in fig.layout.annotations:
        if ann.xref in ("x domain", "x2 domain", "x3 domain"):
            ann.xref = "x3 domain"

    if show_vertical_bands and not red_df.empty:
        for dt_str in red_df.index:
            dt_ts = pd.Timestamp(dt_str)
            fig.add_shape(
                type="rect",
                xref="x3",
                yref="paper",
                x0=dt_ts - pd.Timedelta(hours=12),
                x1=dt_ts + pd.Timedelta(hours=12),
                y0=0.0,
                y1=1.0,
                fillcolor="rgba(239, 68, 68, 0.13)",
                line_width=0,
                layer="below",
            )

    # Initial X-axis zoom window (full history stays loaded for smooth left panning)
    if visible_bars is not None and len(df) > visible_bars:
        df_zoom = df.tail(visible_bars)
    else:
        df_zoom = df
    zoom_dates = pd.to_datetime(df_zoom.index)
    span_days = max((zoom_dates[-1] - zoom_dates[0]).days, 10)
    right_pad = pd.Timedelta(days=max(2, int(span_days * 0.025)))
    x_range = [zoom_dates[0], zoom_dates[-1] + right_pad]

    # Frame SPX Y-axis neatly for the selected horizon (unlocked for autoscale/drag)
    spx_min = float(df_zoom["SPX_Close"].min())
    spx_max = float(df_zoom["SPX_Close"].max())
    spx_pad = max((spx_max - spx_min) * 0.08, 25.0)
    y_spx_range = [spx_min - spx_pad, spx_max + spx_pad]

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=DARK_BG,
        plot_bgcolor=PANEL_BG,
        font=dict(color=TEXT_COLOR, family="Segoe UI, Roboto, Arial, sans-serif", size=12),
        height=880,
        margin=dict(l=64, r=28, t=72, b=46),
        dragmode="pan",
        hovermode="x unified",
        spikedistance=-1,
        hoverlabel=dict(
            bgcolor="#1E293B",
            bordercolor="#475569",
            font=dict(color="#F8FAFC", size=12),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(14, 17, 23, 0.7)",
            font=dict(color=TEXT_COLOR, size=12),
        ),
        xaxis=dict(visible=False),
        xaxis2=dict(visible=False),
        xaxis3=dict(
            title="Date (US Official Trading Sessions)",
            gridcolor=GRID_COLOR,
            showspikes=True,
            spikemode="across",
            spikesnap="cursor",
            spikecolor="#94A3B8",
            spikethickness=1.2,
            spikedash="dot",
            range=x_range,
        ),
    )

    for ann in fig.layout.annotations:
        if ann.font is None or ann.font.color is None:
            ann.font = dict(color=TEXT_COLOR, size=13)

    fig.update_yaxes(
        title_text="SPX (points)",
        gridcolor=GRID_COLOR,
        zeroline=False,
        tickformat=",.0f",
        range=y_spx_range if visible_bars is not None else None,
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="Z_RTH (std. dev. σ)",
        gridcolor=GRID_COLOR,
        zeroline=False,
        row=2,
        col=1,
    )
    fig.update_yaxes(
        title_text="RTH Percentile (%)",
        gridcolor=GRID_COLOR,
        zeroline=False,
        range=[-2, 106],
        row=3,
        col=1,
    )

    return fig