from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

import data_spx as dspx
import data_vix as dv
from metrics import compute_vix_metrics
from signals import build_aligned_signals

NY_TZ = "America/New_York"
DEFAULT_STATE_PATH = Path(__file__).resolve().parent / "alert_state.json"

WINDOW = 220
Z_THRESHOLD = 2.0
PCT_WARN = 80.0
PCT_ALERT = 95.0

APP_URL = "https://vixalertapp.streamlit.app/"

def match_ny_schedule_slot(now_ny: pd.Timestamp) -> str | None:
    """
    Matches the two official NY check slots (DST-safe, tolerant to GitHub Actions jitter):
      - 10:30 ET (1h after market open):  valid window 10:25 - 11:24 ET
      - 15:00 ET (1h before market close): valid window 14:55 - 15:54 ET
    Returns the slot label or None if outside both windows (or weekend).
    """
    ts = now_ny.tz_convert(NY_TZ) if now_ny.tz is not None else now_ny.tz_localize(NY_TZ)
    if ts.weekday() >= 5:  # Saturday=5, Sunday=6
        return None
    mins = ts.hour * 60 + ts.minute
    if 10 * 60 + 25 <= mins <= 11 * 60 + 24:
        return "OPEN+1H (10:30 ET)"
    if 14 * 60 + 55 <= mins <= 15 * 60 + 54:
        return "CLOSE-1H (15:00 ET)"
    return None


def load_alert_state(state_path: Path = DEFAULT_STATE_PATH) -> dict:
    if not state_path.exists():
        return {"last_date": None, "max_level_sent": 0}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return {
            "last_date": data.get("last_date"),
            "max_level_sent": int(data.get("max_level_sent", 0)),
        }
    except Exception:
        return {"last_date": None, "max_level_sent": 0}


def save_alert_state(date_str: str, level: int, state_path: Path = DEFAULT_STATE_PATH) -> None:
    payload = {"last_date": date_str, "max_level_sent": int(level)}
    state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def should_notify(date_str: str, signal_level: int, state: dict) -> bool:
    """
    Notifies if signal_level >= 1 (YELLOW=1, RED=2) AND either:
      - We have not notified today yet, OR
      - The alert escalated today (e.g., YELLOW at 10:30 ET -> RED at 15:00 ET).
    """
    if signal_level < 1:
        return False
    if state.get("last_date") != date_str:
        return True
    return signal_level > int(state.get("max_level_sent", 0))


def format_telegram_message(
    date_str: str,
    row: pd.Series,
    slot_label: str,
    window: int = WINDOW,
    is_test: bool = False,
) -> str:
    """Formats a concise, high-readability Telegram message in HTML parse_mode."""
    color = str(row["Signal_Color"])
    if color == "RED":
        header = "🔴 <b>VIX ALERT — RED SIGNAL (BOTH)</b>"
    elif color == "YELLOW":
        header = "🟡 <b>VIX ALERT — YELLOW SIGNAL (1 CONDITION)</b>"
    else:
        header = "🟢 <b>VIX ALERT — NORMAL REGIME (NO SIGNAL)</b>"

    prefix = "🧪 <i>[TEST MESSAGE]</i>\n" if is_test else ""
    link_line = f'\n\n📊 <a href="{APP_URL}">Open VIX Alert Chart</a>' if APP_URL else ""

    return (
        f"{prefix}{header}\n"
        f"📅 Session: <code>{date_str}</code> | Check: <b>{slot_label}</b>\n"
        f"────────────────────\n"
        f"• <b>Trigger:</b> {row['Signal_Detail']}\n"
        f"• <b>VIX RTH High:</b> <code>{row['High']:.2f}</code> (Upper Band: <code>{row['BB_Upper_RTH']:.2f}</code>)\n"
        f"• <b>Z_RTH ({window}d):</b> <code>{row['Z_RTH']:.2f}σ</code> (Threshold ≥ {Z_THRESHOLD:.1f}σ)\n"
        f"• <b>RTH Percentile ({window}d):</b> <code>{row['Pct_RTH']:.1f}%</code> (Alert ≥ {PCT_ALERT:.0f}%)\n"
        f"• <b>SPX:</b> <code>{row['SPX_Close']:,.2f}</code>"
        f"{link_line}"
    )


def send_telegram_message(token: str, chat_id: str, text: str) -> dict:
    """Sends a Telegram message using Python's standard library (zero extra dependencies)."""
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps(
        {
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Telegram API HTTP {exc.code}: {err_body}") from exc
    if not body.get("ok"):
        raise RuntimeError(f"Telegram API error: {body}")
    return body


def run_unit_tests() -> None:
    assert match_ny_schedule_slot(pd.Timestamp("2026-12-14 14:30:00", tz="UTC")) is None
    assert match_ny_schedule_slot(pd.Timestamp("2026-12-14 15:30:00", tz="UTC")) == "OPEN+1H (10:30 ET)"
    assert match_ny_schedule_slot(pd.Timestamp("2026-12-14 16:00:00", tz="UTC")) == "OPEN+1H (10:30 ET)"
    assert match_ny_schedule_slot(pd.Timestamp("2026-12-14 19:00:00", tz="UTC")) is None
    assert match_ny_schedule_slot(pd.Timestamp("2026-12-14 20:00:00", tz="UTC")) == "CLOSE-1H (15:00 ET)"
    assert match_ny_schedule_slot(pd.Timestamp("2026-07-14 14:30:00", tz="UTC")) == "OPEN+1H (10:30 ET)"
    assert match_ny_schedule_slot(pd.Timestamp("2026-07-14 15:30:00", tz="UTC")) is None
    assert match_ny_schedule_slot(pd.Timestamp("2026-07-14 19:00:00", tz="UTC")) == "CLOSE-1H (15:00 ET)"
    assert match_ny_schedule_slot(pd.Timestamp("2026-07-14 20:00:00", tz="UTC")) is None
    assert match_ny_schedule_slot(pd.Timestamp("2026-12-13 15:30:00", tz="UTC")) is None

    empty_state = {"last_date": None, "max_level_sent": 0}
    assert should_notify("2026-12-14", 0, empty_state) is False
    assert should_notify("2026-12-14", 1, empty_state) is True
    sent_yellow = {"last_date": "2026-12-14", "max_level_sent": 1}
    assert should_notify("2026-12-14", 1, sent_yellow) is False
    assert should_notify("2026-12-14", 2, sent_yellow) is True
    assert should_notify("2026-12-15", 1, sent_yellow) is True

    print("[OK] Unit tests passed (DST slots + jitter + anti-spam state).")


def main() -> int:
    parser = argparse.ArgumentParser(description="Check VIX RTH alerts and notify via Telegram.")
    parser.add_argument("--enforce-schedule", action="store_true", help="Exit cleanly if outside 10:30 ET or 15:00 ET window.")
    parser.add_argument("--require-today", action="store_true", help="Skip if latest aligned session is not today (US holiday guard).")
    parser.add_argument("--send-test", action="store_true", help="Send a live test message with latest market data even if NO SIGNAL.")
    parser.add_argument("--dry-run", action="store_true", help="Print message to console without sending to Telegram.")
    parser.add_argument("--self-test", action="store_true", help="Run internal unit tests and exit.")
    parser.add_argument("--state-file", type=str, default=str(DEFAULT_STATE_PATH), help="Path to JSON anti-spam state file.")
    args = parser.parse_args()

    if args.self_test:
        run_unit_tests()
        return 0

    now_ny = pd.Timestamp.now(tz=NY_TZ)
    slot = match_ny_schedule_slot(now_ny)

    if args.enforce_schedule and slot is None:
        print(f"[SKIP] Current NY time is {now_ny.strftime('%Y-%m-%d %H:%M %Z')} (outside 10:30 ET / 15:00 ET check windows).")
        return 0

    slot_label = slot or f"MANUAL ({now_ny.strftime('%H:%M %Z')})"
    print(f"[INFO] Running VIX Alert check | NY Time: {now_ny.strftime('%Y-%m-%d %H:%M:%S %Z')} | Slot: {slot_label}")

    df_vix, _, _ = dv.get_vix_data(force_refresh=True)
    df_spx, _ = dspx.get_spx_data(force_refresh=True)
    df_metrics = compute_vix_metrics(
        df_vix,
        window=WINDOW,
        z_threshold=Z_THRESHOLD,
        pct_warn=PCT_WARN,
        pct_alert=PCT_ALERT,
    )
    df_sig, _ = build_aligned_signals(df_metrics, df_spx, drop_warmup=True)

    if df_sig.empty:
        print("[WARN] No valid aligned sessions available.")
        return 0

    last_date = str(df_sig.index[-1])
    last_row = df_sig.iloc[-1]
    level = int(last_row["Signal_Level"])
    today_str = now_ny.strftime("%Y-%m-%d")

    print(
        f"[DATA] Latest aligned session: {last_date} | VIX High RTH={last_row['High']:.2f} | "
        f"Z_RTH={last_row['Z_RTH']:.2f}σ | Pct_RTH={last_row['Pct_RTH']:.1f}% | "
        f"SPX={last_row['SPX_Close']:,.2f} | Signal={last_row['Signal_Color']} ({last_row['Signal_Detail']})"
    )

    if args.require_today and last_date != today_str:
        print(f"[SKIP] Market appears closed today ({today_str}); latest aligned session is {last_date}.")
        return 0

    state_path = Path(args.state_file)
    state = load_alert_state(state_path)
    must_send = args.send_test or should_notify(last_date, level, state)

    if not must_send:
        print(f"[OK] No alert sent (Signal={last_row['Signal_Color']}, state={state}).")
        return 0

    msg = format_telegram_message(
        date_str=last_date,
        row=last_row,
        slot_label=slot_label,
        window=WINDOW,
        is_test=args.send_test,
    )

    if args.dry_run:
        print("\n--- DRY-RUN TELEGRAM MESSAGE ---")
        print(msg)
        print("--------------------------------")
        return 0

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[ERROR] Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID environment variables.", file=sys.stderr)
        return 1

    send_telegram_message(token, chat_id, msg)
    print("[SENT] Telegram alert delivered successfully.")

    if not args.send_test:
        save_alert_state(last_date, level, state_path)
        print(f"[STATE] Updated {state_path.name} -> date={last_date}, max_level_sent={level}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())