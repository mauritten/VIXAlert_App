from __future__ import annotations

import pandas as pd


def align_vix_and_spx(
    df_vix_metrics: pd.DataFrame,
    df_spx_daily: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """
    Strictly aligns daily VIX metrics with the S&P 500 (^GSPC) on exact matching
    dates (inner join) with zero forward-fill.
    Returns (df_aligned, align_info) with mismatch diagnostics.
    """
    vix = df_vix_metrics.sort_index().copy()
    spx = df_spx_daily[["Open", "High", "Low", "Close"]].sort_index().copy()
    spx.columns = ["SPX_Open", "SPX_High", "SPX_Low", "SPX_Close"]

    vix.index = vix.index.astype(str)
    spx.index = spx.index.astype(str)

    vix_dates = set(vix.index)
    spx_dates = set(spx.index)
    vix_only = sorted(vix_dates - spx_dates)
    spx_only = sorted(spx_dates - vix_dates)

    # Strict inner join: no forward-fill, no synthetic dates
    aligned = vix.join(spx, how="inner").sort_index()
    aligned.index.name = "Date"

    last_vix = vix.index.max() if not vix.empty else None
    last_spx = spx.index.max() if not spx.empty else None
    last_aligned = aligned.index.max() if not aligned.empty else None

    align_info = {
        "vix_rows": len(vix),
        "spx_rows": len(spx),
        "aligned_rows": len(aligned),
        "vix_only_count": len(vix_only),
        "spx_only_count": len(spx_only),
        "vix_only_sample": vix_only[-5:],
        "spx_only_sample": spx_only[-5:],
        "last_vix_date": last_vix,
        "last_spx_date": last_spx,
        "last_aligned_date": last_aligned,
        "date_mismatch": last_vix != last_spx,
    }
    return aligned, align_info


def classify_signals(df_aligned: pd.DataFrame) -> pd.DataFrame:
    """
    Assigns alert signals on the aligned VIX + SPX DataFrame:
      - 0 (NONE): no condition triggered
      - 1 (YELLOW): exactly 1 condition triggered (Z_RTH only or Pct_RTH only)
      - 2 (RED): both conditions triggered (Z_RTH >= threshold and Pct_RTH >= threshold)
    """
    required = {"Z_RTH", "Pct_RTH", "Alert_Z", "Alert_Pct"}
    missing = required - set(df_aligned.columns)
    if missing:
        raise ValueError(f"Missing required columns to classify signals: {sorted(missing)}")

    out = df_aligned.copy()
    valid = out["Z_RTH"].notna() & out["Pct_RTH"].notna()
    az = out["Alert_Z"].fillna(False).astype(bool) & valid
    ap = out["Alert_Pct"].fillna(False).astype(bool) & valid

    level = az.astype(int) + ap.astype(int)
    out["Valid_Metrics"] = valid
    out["Signal_Level"] = level

    color_map = {0: "NONE", 1: "YELLOW", 2: "RED"}
    label_map = {
        0: "No Signal",
        1: "Yellow (1 condition)",
        2: "Red (Both conditions)",
    }
    out["Signal_Color"] = level.map(color_map)
    out["Signal_Label"] = level.map(label_map)

    details = []
    for is_z, is_p in zip(az, ap):
        if is_z and is_p:
            details.append("Z_RTH + Pct_RTH")
        elif is_z:
            details.append("Z_RTH only")
        elif is_p:
            details.append("Pct_RTH only")
        else:
            details.append("None")
    out["Signal_Detail"] = details
    return out


def build_aligned_signals(
    df_vix_metrics: pd.DataFrame,
    df_spx_daily: pd.DataFrame,
    drop_warmup: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Full Phase 3 pipeline: strict date alignment + signal classification."""
    aligned, align_info = align_vix_and_spx(df_vix_metrics, df_spx_daily)
    classified = classify_signals(aligned)
    if drop_warmup:
        classified = classified.loc[classified["Valid_Metrics"]].copy()
    align_info["valid_signal_rows"] = len(classified)
    return classified, align_info