from __future__ import annotations

import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

import data_vix as dv


def run_unit_tests() -> None:
    print("=== 1) AUTO-TEST UNITARIO (DATOS SINTETICOS) ===")

    idx_syn = pd.to_datetime([
        "2025-10-17 03:00:00-04:00",  # pre-market -> debe descartarse
        "2025-10-17 08:00:00-04:00",  # pre-market -> debe descartarse
        "2025-10-17 09:00:00-04:00",  # RTH
        "2025-10-17 12:00:00-04:00",  # RTH (maximo valido = 25.5)
        "2025-10-17 16:00:00-04:00",  # RTH (cierre = 20.8)
        "2025-10-17 17:00:00-04:00",  # post-market -> debe descartarse
    ], utc=True)

    raw_1h = pd.DataFrame({
        "Open":  [28.0, 24.5, 23.0, 24.0, 21.0, 30.0],
        "High":  [29.5, 25.0, 24.0, 25.5, 21.5, 31.0],
        "Low":   [27.5, 23.5, 22.5, 23.8, 20.5, 29.0],
        "Close": [28.5, 24.0, 23.8, 24.2, 20.8, 30.5],
    }, index=idx_syn)

    rth = dv.filter_rth_hourly(raw_1h)
    assert len(rth) == 3, f"Esperadas 3 velas RTH, obtenidas {len(rth)}"

    daily_rth = dv.aggregate_rth_daily(rth)
    assert np.isclose(daily_rth.loc["2025-10-17", "Open"], 23.0)
    assert np.isclose(daily_rth.loc["2025-10-17", "High"], 25.5)
    assert np.isclose(daily_rth.loc["2025-10-17", "Low"], 20.5)
    assert np.isclose(daily_rth.loc["2025-10-17", "Close"], 20.8)
    assert int(daily_rth.loc["2025-10-17", "Bars_RTH"]) == 3

    raw_1d = pd.DataFrame({
        "Open":  [15.0, 28.0],
        "High":  [16.0, 29.5],
        "Low":   [14.5, 20.5],
        "Close": [15.5, 20.8],
    }, index=pd.to_datetime(["2025-10-16", "2025-10-17"]))
    base_1d = dv.normalize_daily_base(raw_1d)
    spliced = dv.splice_daily_with_rth(base_1d, daily_rth)
    assert spliced.loc["2025-10-16", "Source"] == "1d_hist"
    assert spliced.loc["2025-10-17", "Source"] == "1h_RTH"
    assert np.isclose(spliced.loc["2025-10-17", "High"], 25.5)

    with tempfile.TemporaryDirectory() as td:
        db_tmp = Path(td) / "test_vix.db"
        dv.init_db(db_tmp)
        dv.upsert_hourly_rth(rth, db_tmp)
        dv.upsert_hourly_rth(rth, db_tmp)
        assert len(dv.load_hourly_rth_from_db(db_tmp)) == 3

        dv.upsert_daily_vix(spliced, db_tmp)
        dv.upsert_daily_vix(spliced, db_tmp)
        assert len(dv.load_daily_from_db(db_tmp)) == 2

        t1 = pd.Timestamp("2026-12-11 10:00:00", tz=dv.NY_TZ)
        t1_tarde = pd.Timestamp("2026-12-11 15:30:00", tz=dv.NY_TZ)
        t2 = pd.Timestamp("2026-12-12 09:30:00", tz=dv.NY_TZ)
        dv.set_last_updated(t1, db_tmp)
        assert dv.needs_auto_refresh(db_tmp, now_et=t1_tarde) is False
        assert dv.needs_auto_refresh(db_tmp, now_et=t2) is True

    print("  [OK] Filtro RTH, agregacion OHLC, empalme, UPSERT SQLite y auto-refresh verificados.\n")


def run_live_test() -> None:
    print("=== 2) PRUEBA REAL CON YAHOO FINANCE Y CACHE LOCAL ===")

    df_daily, df_hourly, st1 = dv.get_vix_data(force_refresh=True)
    print(f"  Descarga inicial -> refreshed={st1['refreshed']} | ultima act: {st1['last_updated_et']}")
    print(f"  Velas horarias RTH en SQLite: {st1['total_hourly_rth']}")
    print(f"  Dias totales: {st1['total_daily']} (1h_RTH={st1['daily_from_1h_rth']}, 1d_hist={st1['daily_from_1d_hist']})")
    print(f"  Rango fechas: {st1['date_min']} --> {st1['date_max']}")
    print(f"  Horas ET unicas capturadas: {sorted(df_hourly.index.hour.unique().tolist())}")

    _, _, st2 = dv.get_vix_data(force_refresh=False)
    assert st2["refreshed"] is False, "La segunda lectura del mismo dia debio usar cache SQLite."
    print(f"  Segunda llamada (cache del dia) -> refreshed={st2['refreshed']} [OK]\n")

    print("=== 3) AUDITORIA DE FECHAS CLAVE (VERIFICAR QUE NO HAY PICOS PRE-MARKET) ===")
    fechas_clave = ["2025-01-27", "2025-10-17", "2025-11-20", "2026-03-02", "2026-03-03", "2026-11-05"]
    presentes = [f for f in fechas_clave if f in df_daily.index]
    print(df_daily.loc[presentes].round(2).to_string())

    print("\n=== 4) ULTIMOS 5 DIAS CONSOLIDADOS ===")
    print(df_daily.tail(5).round(2).to_string())


if __name__ == "__main__":
    run_unit_tests()
    run_live_test()