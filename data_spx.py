from __future__ import annotations

from pathlib import Path
import pandas as pd
import yfinance as yf

from data_vix import DEFAULT_DB_PATH, NY_TZ, _connect, _flatten_yf_columns, _now_ny


def normalize_spx_daily(df_1d: pd.DataFrame) -> pd.DataFrame:
    """Normaliza el historico diario de ^GSPC (SPX) a indice YYYY-MM-DD."""
    if df_1d.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close"])

    df = _flatten_yf_columns(df_1d)[["Open", "High", "Low", "Close"]].dropna().copy()
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC")
    df.index = idx.strftime("%Y-%m-%d")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.index.name = "Date"
    return df


def init_spx_tables(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Inicializa la tabla spx_daily y metadata en el SQLite compartido."""
    with _connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS spx_daily (
                date TEXT PRIMARY KEY,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)


def upsert_spx_daily(df_spx: pd.DataFrame, db_path: Path = DEFAULT_DB_PATH) -> int:
    """Guarda la serie diaria del SPX en SQLite con UPSERT idempotente."""
    if df_spx.empty:
        return 0
    rows = [
        (
            str(dt),
            float(r["Open"]),
            float(r["High"]),
            float(r["Low"]),
            float(r["Close"]),
        )
        for dt, r in df_spx.iterrows()
    ]
    with _connect(db_path) as conn:
        conn.executemany("""
            INSERT INTO spx_daily (date, open, high, low, close)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(date) DO UPDATE SET
                open=excluded.open,
                high=excluded.high,
                low=excluded.low,
                close=excluded.close
        """, rows)
    return len(rows)


def set_spx_last_updated(ts_et: pd.Timestamp, db_path: Path = DEFAULT_DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT INTO metadata (key, value) VALUES ('spx_last_updated_et', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (ts_et.tz_convert(NY_TZ).isoformat(),),
        )


def get_spx_last_updated(db_path: Path = DEFAULT_DB_PATH) -> pd.Timestamp | None:
    if not Path(db_path).exists():
        return None
    with _connect(db_path) as conn:
        cur = conn.execute("SELECT value FROM metadata WHERE key = 'spx_last_updated_et'")
        row = cur.fetchone()
    return pd.Timestamp(row[0]).tz_convert(NY_TZ) if row else None


def load_spx_daily_from_db(db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    with _connect(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT date AS Date, open AS Open, high AS High, low AS Low, close AS Close "
            "FROM spx_daily ORDER BY date",
            conn,
        )
    if df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close"])
    return df.set_index("Date")


def needs_spx_refresh(
    db_path: Path = DEFAULT_DB_PATH,
    now_et: pd.Timestamp | None = None,
) -> bool:
    """Devuelve True si no hay cache de SPX o si pertenece a un dia anterior en NY."""
    last_upd = get_spx_last_updated(db_path)
    if last_upd is None:
        return True
    now_et = now_et or _now_ny()
    return last_upd.tz_convert(NY_TZ).date() < now_et.tz_convert(NY_TZ).date()


def download_spx_from_yahoo(daily_period: str = "5y") -> pd.DataFrame:
    """Descarga ^GSPC (S&P 500) diario desde Yahoo Finance."""
    raw_1d = yf.download(
        "^GSPC",
        period=daily_period,
        interval="1d",
        auto_adjust=False,
        progress=False,
    )
    if raw_1d.empty:
        raise RuntimeError("Yahoo Finance devolvio 0 velas diarias para ^GSPC.")
    return raw_1d


def get_spx_data(
    force_refresh: bool = False,
    db_path: Path = DEFAULT_DB_PATH,
    daily_period: str = "5y",
) -> tuple[pd.DataFrame, dict]:
    """
    Descarga y cachea en SQLite la serie diaria del S&P 500 (^GSPC).
    Actualiza automaticamente una vez al dia (hora NY) o cuando force_refresh=True.
    """
    init_spx_tables(db_path)
    now_et = _now_ny()
    should_fetch = force_refresh or needs_spx_refresh(db_path, now_et=now_et)

    if should_fetch:
        raw_1d = download_spx_from_yahoo(daily_period=daily_period)
        df_spx = normalize_spx_daily(raw_1d)
        upsert_spx_daily(df_spx, db_path=db_path)
        set_spx_last_updated(now_et, db_path=db_path)
        refreshed = True
    else:
        df_spx = load_spx_daily_from_db(db_path)
        refreshed = False

    last_upd = get_spx_last_updated(db_path)
    status = {
        "refreshed": refreshed,
        "last_updated_et": last_upd.strftime("%Y-%m-%d %H:%M:%S %Z") if last_upd else "N/A",
        "total_daily": len(df_spx),
        "date_min": df_spx.index.min() if not df_spx.empty else None,
        "date_max": df_spx.index.max() if not df_spx.empty else None,
        "db_path": str(db_path),
    }
    return df_spx, status