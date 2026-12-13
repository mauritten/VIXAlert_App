from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
import pandas as pd
import yfinance as yf

NY_TZ = "America/New_York"
RTH_START_HOUR = 9   # 09:00 ET (incluye apertura 09:30 ET)
RTH_END_HOUR = 16    # 16:00 ET (incluye cierre 16:00-16:15 ET)

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "vix_cache.db"


@contextmanager
def _connect(db_path: Path):
    """Abre SQLite, hace commit/rollback y cierra siempre el archivo (seguro en Windows)."""
    conn = sqlite3.connect(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _now_ny() -> pd.Timestamp:
    return pd.Timestamp.now(tz=NY_TZ)


def _flatten_yf_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Aplana columnas MultiIndex devueltas por versiones recientes de yfinance."""
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    return out


def filter_rth_hourly(df_1h: pd.DataFrame) -> pd.DataFrame:
    """
    Convierte el indice horario a hora de Nueva York (ET) y filtra estrictamente
    el horario regular (09:00-16:59 ET), descartando picos de madrugada/pre-market.
    """
    if df_1h.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close"])

    df = _flatten_yf_columns(df_1h)[["Open", "High", "Low", "Close"]].dropna().copy()
    idx = pd.to_datetime(df.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC").tz_convert(NY_TZ)
    else:
        idx = idx.tz_convert(NY_TZ)
    df.index = idx
    df.index.name = "Datetime_ET"

    mask = (df.index.hour >= RTH_START_HOUR) & (df.index.hour <= RTH_END_HOUR)
    return df.loc[mask].sort_index()


def aggregate_rth_daily(df_rth_1h: pd.DataFrame) -> pd.DataFrame:
    """Consolida velas horarias RTH en OHLC diario por fecha de Nueva York."""
    if df_rth_1h.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Bars_RTH", "Source"])

    tmp = df_rth_1h.copy()
    tmp["Date"] = tmp.index.strftime("%Y-%m-%d")
    daily = tmp.groupby("Date", sort=True).agg(
        Open=("Open", "first"),
        High=("High", "max"),
        Low=("Low", "min"),
        Close=("Close", "last"),
        Bars_RTH=("Close", "count"),
    )
    daily["Bars_RTH"] = daily["Bars_RTH"].astype(int)
    daily["Source"] = "1h_RTH"
    daily.index.name = "Date"
    return daily


def normalize_daily_base(df_1d: pd.DataFrame) -> pd.DataFrame:
    """Normaliza el historico diario base de Yahoo Finance a indice YYYY-MM-DD."""
    if df_1d.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Bars_RTH", "Source"])

    df = _flatten_yf_columns(df_1d)[["Open", "High", "Low", "Close"]].dropna().copy()
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC")
    df.index = idx.strftime("%Y-%m-%d")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df["Bars_RTH"] = 0
    df["Source"] = "1d_hist"
    df.index.name = "Date"
    return df


def splice_daily_with_rth(df_1d_base: pd.DataFrame, df_rth_daily: pd.DataFrame) -> pd.DataFrame:
    """
    Combina el historico diario base (>220 sesiones previas) con el diario RTH
    calculado desde velas horarias.
    Solo incluye fechas del calendario bursatil oficial (presentes en 1d_hist)
    o una sesion intradia en curso mas reciente que el ultimo cierre diario.
    """
    if df_1d_base.empty:
        return df_rth_daily.copy()
    if df_rth_daily.empty:
        return df_1d_base.copy()

    combined = df_1d_base.copy()
    last_base_date = combined.index.max()

    for dt, row in df_rth_daily.iterrows():
        if dt in combined.index or dt > last_base_date:
            combined.loc[dt, ["Open", "High", "Low", "Close", "Bars_RTH", "Source"]] = [
                float(row["Open"]),
                float(row["High"]),
                float(row["Low"]),
                float(row["Close"]),
                int(row["Bars_RTH"]),
                str(row["Source"]),
            ]
    combined = combined.sort_index()
    combined["Bars_RTH"] = combined["Bars_RTH"].astype(int)
    combined.index.name = "Date"
    return combined


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Inicializa tablas SQLite para cache persistente de velas horarias RTH y serie diaria."""
    with _connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS vix_hourly_rth (
                datetime_et TEXT PRIMARY KEY,
                date_et TEXT NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS vix_daily (
                date TEXT PRIMARY KEY,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                bars_rth INTEGER NOT NULL,
                source TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)


def upsert_hourly_rth(df_rth_1h: pd.DataFrame, db_path: Path = DEFAULT_DB_PATH) -> int:
    """Guarda velas horarias RTH de forma idempotente (acumula historico mas alla de 730d)."""
    if df_rth_1h.empty:
        return 0
    rows = [
        (
            ts.isoformat(),
            ts.strftime("%Y-%m-%d"),
            float(r["Open"]),
            float(r["High"]),
            float(r["Low"]),
            float(r["Close"]),
        )
        for ts, r in df_rth_1h.iterrows()
    ]
    with _connect(db_path) as conn:
        conn.executemany("""
            INSERT INTO vix_hourly_rth (datetime_et, date_et, open, high, low, close)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(datetime_et) DO UPDATE SET
                date_et=excluded.date_et,
                open=excluded.open,
                high=excluded.high,
                low=excluded.low,
                close=excluded.close
        """, rows)
    return len(rows)


def upsert_daily_vix(df_daily: pd.DataFrame, db_path: Path = DEFAULT_DB_PATH) -> int:
    """Reemplaza la serie diaria consolidada en SQLite (mantiene calendario limpio)."""
    if df_daily.empty:
        return 0
    rows = [
        (
            str(dt),
            float(r["Open"]),
            float(r["High"]),
            float(r["Low"]),
            float(r["Close"]),
            int(r["Bars_RTH"]),
            str(r["Source"]),
        )
        for dt, r in df_daily.iterrows()
    ]
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM vix_daily")
        conn.executemany("""
            INSERT INTO vix_daily (date, open, high, low, close, bars_rth, source)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, rows)
    return len(rows)


def set_last_updated(ts_et: pd.Timestamp, db_path: Path = DEFAULT_DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO metadata (key, value) VALUES ('vix_last_updated_et', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (ts_et.tz_convert(NY_TZ).isoformat(),),
        )


def get_last_updated(db_path: Path = DEFAULT_DB_PATH) -> pd.Timestamp | None:
    if not Path(db_path).exists():
        return None
    with _connect(db_path) as conn:
        cur = conn.execute("SELECT value FROM metadata WHERE key = 'vix_last_updated_et'")
        row = cur.fetchone()
    return pd.Timestamp(row[0]).tz_convert(NY_TZ) if row else None


def load_hourly_rth_from_db(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    with _connect(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT datetime_et, open AS Open, high AS High, low AS Low, close AS Close "
            "FROM vix_hourly_rth ORDER BY datetime_et",
            conn,
        )
    if df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close"])
    df.index = pd.to_datetime(df["datetime_et"], utc=True).dt.tz_convert(NY_TZ)
    df.index.name = "Datetime_ET"
    return df[["Open", "High", "Low", "Close"]]


def load_daily_from_db(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    with _connect(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT date AS Date, open AS Open, high AS High, low AS Low, "
            "close AS Close, bars_rth AS Bars_RTH, source AS Source "
            "FROM vix_daily ORDER BY date",
            conn,
        )
    if df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Bars_RTH", "Source"])
    df = df.set_index("Date")
    df["Bars_RTH"] = df["Bars_RTH"].astype(int)
    return df


def needs_auto_refresh(
    db_path: Path = DEFAULT_DB_PATH,
    now_et: pd.Timestamp | None = None,
) -> bool:
    """
    Devuelve True si la cache no existe o si su ultima actualizacion fue en un dia
    de Nueva York anterior al actual (auto-actualizacion diaria).
    """
    last_upd = get_last_updated(db_path)
    if last_upd is None:
        return True
    now_et = now_et or _now_ny()
    return last_upd.tz_convert(NY_TZ).date() < now_et.tz_convert(NY_TZ).date()


def download_vix_from_yahoo(
    hourly_period: str = "730d",
    daily_period: str = "5y",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Descarga ^VIX horario (1h) y diario base (1d) desde Yahoo Finance."""
    raw_1h = yf.download(
        "^VIX",
        period=hourly_period,
        interval="1h",
        prepost=True,
        auto_adjust=False,
        progress=False,
    )
    raw_1d = yf.download(
        "^VIX",
        period=daily_period,
        interval="1d",
        auto_adjust=False,
        progress=False,
    )
    if raw_1h.empty:
        raise RuntimeError("Yahoo Finance devolvio 0 velas horarias para ^VIX.")
    if raw_1d.empty:
        raise RuntimeError("Yahoo Finance devolvio 0 velas diarias para ^VIX.")
    return raw_1h, raw_1d


def get_vix_data(
    force_refresh: bool = False,
    db_path: Path = DEFAULT_DB_PATH,
    hourly_period: str = "730d",
    daily_period: str = "5y",
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Punto de entrada principal de la Fase 1.
    - Actualiza automaticamente si cambia el dia en NY o si force_refresh=True.
    - Acumula velas horarias RTH en SQLite para conservar historico a futuro.
    - Devuelve: (df_daily_rth, df_hourly_rth, status_info).
    """
    init_db(db_path)
    now_et = _now_ny()
    should_fetch = force_refresh or needs_auto_refresh(db_path, now_et=now_et)

    if should_fetch:
        raw_1h, raw_1d = download_vix_from_yahoo(
            hourly_period=hourly_period,
            daily_period=daily_period,
        )
        df_rth_new = filter_rth_hourly(raw_1h)
        upsert_hourly_rth(df_rth_new, db_path=db_path)

        df_hourly_all = load_hourly_rth_from_db(db_path)
        df_rth_daily = aggregate_rth_daily(df_hourly_all)
        df_1d_base = normalize_daily_base(raw_1d)
        df_daily_all = splice_daily_with_rth(df_1d_base, df_rth_daily)

        upsert_daily_vix(df_daily_all, db_path=db_path)
        set_last_updated(now_et, db_path=db_path)
        refreshed = True
    else:
        df_hourly_all = load_hourly_rth_from_db(db_path)
        df_daily_all = load_daily_from_db(db_path)
        refreshed = False

    last_upd = get_last_updated(db_path)
    status = {
        "refreshed": refreshed,
        "last_updated_et": last_upd.strftime("%Y-%m-%d %H:%M:%S %Z") if last_upd else "N/A",
        "total_hourly_rth": len(df_hourly_all),
        "total_daily": len(df_daily_all),
        "daily_from_1h_rth": int((df_daily_all["Source"] == "1h_RTH").sum()),
        "daily_from_1d_hist": int((df_daily_all["Source"] == "1d_hist").sum()),
        "date_min": df_daily_all.index.min() if not df_daily_all.empty else None,
        "date_max": df_daily_all.index.max() if not df_daily_all.empty else None,
        "db_path": str(db_path),
    }
    return df_daily_all, df_hourly_all, status