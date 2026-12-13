from __future__ import annotations

import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

import data_vix as dv
import data_spx as dspx
from metrics import compute_vix_metrics
from signals import build_aligned_signals


def run_unit_tests() -> None:
    print("=== 1) AUTO-TEST DE ALINEACION ESTRICTA Y TABLA DE SENALES ===")

    # A) Persistencia idempotente de SPX en SQLite temporal
    with tempfile.TemporaryDirectory() as td:
        db_tmp = Path(td) / "test_spx.db"
        dspx.init_spx_tables(db_tmp)
        raw_spx = pd.DataFrame({
            "Open":  [5900.0, 5950.0, 5800.0, 5750.0, 5820.0],
            "High":  [5960.0, 5980.0, 5850.0, 5810.0, 5860.0],
            "Low":   [5880.0, 5910.0, 5740.0, 5700.0, 5790.0],
            "Close": [5940.0, 5920.0, 5760.0, 5720.0, 5840.0],
        }, index=pd.to_datetime(["2025-03-01", "2025-03-02", "2025-03-03", "2025-03-04", "2025-03-06"]))
        norm_spx = dspx.normalize_spx_daily(raw_spx)
        dspx.upsert_spx_daily(norm_spx, db_tmp)
        dspx.upsert_spx_daily(norm_spx, db_tmp)
        assert len(dspx.load_spx_daily_from_db(db_tmp)) == 5

        t1 = pd.Timestamp("2026-12-11 10:00:00", tz=dv.NY_TZ)
        t1_tarde = pd.Timestamp("2026-12-11 15:00:00", tz=dv.NY_TZ)
        t2 = pd.Timestamp("2026-12-12 09:30:00", tz=dv.NY_TZ)
        dspx.set_spx_last_updated(t1, db_tmp)
        assert dspx.needs_spx_refresh(db_tmp, now_et=t1_tarde) is False
        assert dspx.needs_spx_refresh(db_tmp, now_et=t2) is True

    # B) Inner join estricto (2025-03-05 solo existe en VIX -> debe excluirse sin forward-fill)
    #    y verificacion de los 4 casos posibles de senal + fila NaN de warmup
    df_vix_m = pd.DataFrame({
        "Open":      [15.0, 18.0, 20.0, 21.0, 24.0, 22.0],
        "High":      [16.0, 19.0, 22.0, 23.0, 28.0, 25.0],
        "Low":       [14.5, 17.5, 19.5, 20.5, 23.0, 21.0],
        "Close":     [15.5, 18.5, 21.0, 22.0, 27.0, 24.0],
        "Z_RTH":     [np.nan, 0.5, 2.3, 1.5, 3.1, 2.5],
        "Pct_RTH":   [np.nan, 60.0, 88.0, 96.0, 98.0, 97.0],
        "Alert_Z":   [False, False, True, False, True, True],
        "Alert_Pct": [False, False, False, True, True, True],
    }, index=["2025-03-01", "2025-03-02", "2025-03-03", "2025-03-04", "2025-03-05", "2025-03-06"])

    aligned, info = build_aligned_signals(df_vix_m, norm_spx, drop_warmup=True)
    assert "2025-03-05" not in aligned.index, "Fecha sin par en SPX debe excluirse (sin forward-fill)"
    assert "2025-03-01" not in aligned.index, "Fila warmup NaN debe excluirse"
    assert info["vix_only_count"] == 1 and info["vix_only_sample"] == ["2025-03-05"]
    assert aligned.loc["2025-03-02", "Signal_Color"] == "NONE"
    assert aligned.loc["2025-03-03", "Signal_Color"] == "YELLOW"
    assert aligned.loc["2025-03-03", "Signal_Detail"] == "Solo Z_RTH"
    assert aligned.loc["2025-03-04", "Signal_Color"] == "YELLOW"
    assert aligned.loc["2025-03-04", "Signal_Detail"] == "Solo Pct_RTH"
    assert aligned.loc["2025-03-06", "Signal_Color"] == "RED"
    assert int(aligned.loc["2025-03-06", "Signal_Level"]) == 2

    print("  [OK] SQLite SPX, inner join sin forward-fill y tabla de verdad (NONE/YELLOW/RED) verificados.\n")


def run_live_test(window: int = 220) -> None:
    print(f"=== 2) PRUEBA REAL VIX + SPX ALINEADOS (window={window} sesiones) ===")

    df_vix, _, st_vix = dv.get_vix_data(force_refresh=False)
    df_spx, st_spx1 = dspx.get_spx_data(force_refresh=True)
    _, st_spx2 = dspx.get_spx_data(force_refresh=False)
    assert st_spx2["refreshed"] is False, "Segunda lectura de SPX debio usar cache SQLite."

    print(f"  SPX descargado: {st_spx1['total_daily']} dias ({st_spx1['date_min']} --> {st_spx1['date_max']})")
    print(f"  Segunda lectura SPX (cache del dia) -> refreshed={st_spx2['refreshed']} [OK]")

    df_metrics = compute_vix_metrics(df_vix, window=window, z_threshold=2.0, pct_warn=80.0, pct_alert=95.0)
    df_sig, info = build_aligned_signals(df_metrics, df_spx, drop_warmup=True)

    print(
        f"  Alineacion estricta -> VIX={info['vix_rows']} | SPX={info['spx_rows']} | "
        f"Alineados={info['aligned_rows']} | Validos tras warmup={info['valid_signal_rows']}"
    )
    print(
        f"  Desfases -> solo VIX={info['vix_only_count']} {info['vix_only_sample']} | "
        f"solo SPX={info['spx_only_count']} {info['spx_only_sample']} | "
        f"date_mismatch={info['date_mismatch']}"
    )

    # Resumen de senales en toda la muestra valida
    counts = df_sig["Signal_Color"].value_counts()
    print(
        f"  Conteo historico de senales -> "
        f"RED={int(counts.get('RED', 0))} | "
        f"YELLOW={int(counts.get('YELLOW', 0))} | "
        f"NONE={int(counts.get('NONE', 0))}\n"
    )

    cols = ["High", "Z_RTH", "Pct_RTH", "SPX_Close", "Signal_Color", "Signal_Detail"]

    print("=== 3) AUDITORIA EN LAS 4 FECHAS DE ACTIVACION + 31-OCT-24 ===")
    fechas = ["2024-10-31", "2024-12-18", "2025-03-03", "2026-03-03", "2026-11-05"]
    present = [f for f in fechas if f in df_sig.index]
    print(df_sig.loc[present, cols].round(2).to_string())

    print("\n=== 4) ULTIMAS 10 SESIONES ALINEADAS (VIX + SPX + SENAL) ===")
    print(df_sig[cols].tail(10).round(2).to_string())


if __name__ == "__main__":
    run_unit_tests()
    run_live_test(window=220)