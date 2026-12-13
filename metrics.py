from __future__ import annotations

import numpy as np
import pandas as pd


def compute_vix_metrics(
    df_daily: pd.DataFrame,
    window: int = 220,
    z_threshold: float = 2.0,
    pct_warn: float = 80.0,
    pct_alert: float = 95.0,
) -> pd.DataFrame:
    """
    Calcula las metricas de la Arquitectura A de forma estrictamente causal
    (cero look-ahead bias):

    1) Z_RTH(t) = (High_RTH(t) - SMA_W(Close, t-1)) / STD_W(Close, t-1)
    2) Pct_RTH(t) = 100 * mean(High_RTH(t-W ... t-1) < High_RTH(t))

    Devuelve una copia del DataFrame con las columnas estadisticas y alertas.
    """
    if window < 5:
        raise ValueError(f"La ventana 'window' debe ser >= 5 sesiones (recibido: {window}).")
    if df_daily.empty:
        return df_daily.copy()

    required = {"Open", "High", "Low", "Close"}
    missing = required - set(df_daily.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas en df_daily: {sorted(missing)}")

    out = df_daily.sort_index().copy()
    close = out["Close"].astype(float)
    high = out["High"].astype(float)

    # Ventana estrictamente pasada (t-W .. t-1) mediante shift(1)
    sma_prev = close.rolling(window=window, min_periods=window).mean().shift(1)
    std_prev = close.rolling(window=window, min_periods=window).std(ddof=1).shift(1)

    z_rth = (high - sma_prev) / std_prev.replace(0.0, np.nan)
    bb_upper = sma_prev + z_threshold * std_prev

    # Percentil causal de High_RTH(t) frente a los W maximos previos (t-W .. t-1)
    h_vals = high.to_numpy(dtype=float)
    n = len(h_vals)
    pct_rth = np.full(n, np.nan, dtype=float)
    for i in range(window, n):
        past = h_vals[i - window : i]
        if np.isnan(h_vals[i]) or np.isnan(past).any():
            continue
        pct_rth[i] = float(np.mean(past < h_vals[i]) * 100.0)

    out["SMA_Close"] = sma_prev
    out["STD_Close"] = std_prev
    out["BB_Upper_RTH"] = bb_upper
    out["Z_RTH"] = z_rth
    out["Pct_RTH"] = pct_rth

    out["Alert_Z"] = (out["Z_RTH"] >= z_threshold).fillna(False)
    out["Warn_Pct80"] = (out["Pct_RTH"] >= pct_warn).fillna(False)
    out["Alert_Pct"] = (out["Pct_RTH"] >= pct_alert).fillna(False)

    return out