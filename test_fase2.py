from __future__ import annotations

import numpy as np
import pandas as pd

import data_vix as dv
from metrics import compute_vix_metrics


def run_synthetic_and_causal_tests() -> None:
    print("=== 1) AUTO-TEST MATEMATICO Y CAUSAL (CERO LOOK-AHEAD BIAS) ===")

    dates = pd.date_range("2025-01-01", periods=13, freq="B").strftime("%Y-%m-%d")
    closes = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 10, 15]
    highs  = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 25.0, 5.0, 16.5]
    df_syn = pd.DataFrame(
        {"Open": closes, "High": highs, "Low": closes, "Close": closes},
        index=dates,
    )

    res = compute_vix_metrics(df_syn, window=10, z_threshold=2.0, pct_warn=80.0, pct_alert=95.0)

    # 1. Primeras W filas deben ser NaN
    assert res["Z_RTH"].iloc[:10].isna().all(), "Primeras W filas de Z_RTH deben ser NaN"
    assert res["Pct_RTH"].iloc[:10].isna().all(), "Primeras W filas de Pct_RTH deben ser NaN"

    # 2. Fila 10: maximo estricto (25.0 > [11..20]) -> Pct=100%, Z exacto
    expected_mean = 14.5
    expected_std = float(np.std(np.arange(10, 20), ddof=1))
    expected_z10 = (25.0 - expected_mean) / expected_std
    assert np.isclose(res["Z_RTH"].iloc[10], expected_z10, atol=1e-12)
    assert np.isclose(res["Pct_RTH"].iloc[10], 100.0, atol=1e-12)
    assert bool(res["Alert_Z"].iloc[10]) is True
    assert bool(res["Alert_Pct"].iloc[10]) is True

    # 3. Fila 11: minimo estricto (5.0 < [12..20, 25]) -> Pct=0%
    assert np.isclose(res["Pct_RTH"].iloc[11], 0.0, atol=1e-12)
    assert bool(res["Alert_Z"].iloc[11]) is False
    assert bool(res["Alert_Pct"].iloc[11]) is False

    # 4. Fila 12: mediana exacta (16.5 supera exactamente 5 de 10 previos) -> Pct=50%
    assert np.isclose(res["Pct_RTH"].iloc[12], 50.0, atol=1e-12)

    # 5. Prueba estricta de causalidad: alterar datos futuros NO modifica el pasado
    df_shock = df_syn.copy()
    df_shock.iloc[11:, df_shock.columns.get_loc("High")] = 999.0
    df_shock.iloc[11:, df_shock.columns.get_loc("Close")] = 999.0
    res_shock = compute_vix_metrics(df_shock, window=10)
    assert np.isclose(res_shock["Z_RTH"].iloc[10], res["Z_RTH"].iloc[10], atol=1e-12)
    assert np.isclose(res_shock["Pct_RTH"].iloc[10], res["Pct_RTH"].iloc[10], atol=1e-12)

    print("  [OK] Extremos exactos (0%, 50%, 100%), Z_RTH analitico y cero look-ahead bias verificados.\n")


def run_live_audit(window: int = 220) -> None:
    print(f"=== 2) AUDITORIA REAL EN CACHE LOCAL (window={window} sesiones) ===")

    # Refrescamos 1 vez para aplicar la limpieza de festivos en vix_daily
    df_daily, _, status = dv.get_vix_data(force_refresh=True)
    m = compute_vix_metrics(df_daily, window=window, z_threshold=2.0, pct_warn=80.0, pct_alert=95.0)
    valid = m.dropna(subset=["Z_RTH", "Pct_RTH"])

    print(f"  Sesiones totales: {status['total_daily']} | Sesiones con metricas validas: {len(valid)}")
    print(f"  Rango valido: {valid.index.min()} --> {valid.index.max()}\n")

    # Auditar las 4 activaciones exactas + dias READY mas exigentes
    alarms_4 = ["2024-12-18", "2025-03-03", "2026-03-03", "2026-11-05"]
    key_dates = sorted(alarms_4 + [
        "2024-10-31", "2025-01-27", "2025-02-28",
        "2025-10-16", "2025-10-17", "2025-11-20",
        "2026-03-02", "2026-10-30",
    ])
    present = [d for d in key_dates if d in m.index]
    cols = ["High", "Close", "BB_Upper_RTH", "Z_RTH", "Pct_RTH", "Alert_Z", "Alert_Pct"]

    print("=== 3) FECHAS CLAVE (ACTIVACIONES vs DIAS READY CRITICOS) ===")
    tbl = m.loc[present, cols].copy()
    tbl.insert(0, "TAG", ["ALARMA" if d in alarms_4 else ("oct31" if d == "2024-10-31" else "READY") for d in tbl.index])
    print(tbl.round(2).to_string())

    # Conteo estricto de falsos positivos en las 4 ventanas READY (post 13-nov-24)
    ready_idx = (
        m.loc["2024-11-14":"2024-12-17"].index
        .union(m.loc["2024-12-27":"2025-02-28"].index)
        .union(m.loc["2025-05-14":"2026-03-02"].index)
        .union(m.loc["2026-04-16":"2026-11-04"].index)
    )
    ready_slice = m.loc[ready_idx]
    fp_z = int(ready_slice["Alert_Z"].sum())
    fp_p = int(ready_slice["Alert_Pct"].sum())
    hits_z = int(m.loc[[d for d in alarms_4 if d in m.index], "Alert_Z"].sum())
    hits_p = int(m.loc[[d for d in alarms_4 if d in m.index], "Alert_Pct"].sum())

    print("\n=== 4) RESUMEN DE PRECISION EN 408 DIAS READY ===")
    print(f"  Alert_Z   (>= 2.0σ): aciertos = {hits_z}/4 | falsos positivos READY = {fp_z} (max READY = {ready_slice['Z_RTH'].max():.2f}σ el {ready_slice['Z_RTH'].idxmax()})")
    print(f"  Alert_Pct (>= 95%):  aciertos = {hits_p}/4 | falsos positivos READY = {fp_p} (max READY = {ready_slice['Pct_RTH'].max():.2f}% el {ready_slice['Pct_RTH'].idxmax()})")

    print("\n=== 5) RESUMEN ACTUAL Y ULTIMAS 5 SESIONES ===")
    last = valid.iloc[-1]
    print(
        f"  Ultimo dato ({valid.index[-1]}): VIX High_RTH={last['High']:.2f} | "
        f"Z_RTH={last['Z_RTH']:.2f}σ (Alert_Z={bool(last['Alert_Z'])}) | "
        f"Pct_RTH={last['Pct_RTH']:.1f}% (Pct80={bool(last['Warn_Pct80'])}, Pct95={bool(last['Alert_Pct'])})"
    )
    print(valid[cols].tail(5).round(2).to_string())


if __name__ == "__main__":
    run_synthetic_and_causal_tests()
    run_live_audit(window=220)