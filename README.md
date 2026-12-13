# VIX Alert

Interactive quantitative monitor tracking intraday **VIX** volatility stress during US Regular Trading Hours (**RTH: 09:00–16:59 ET**) and projecting synchronized alert signals onto the **S&P 500 (`^GSPC`)**.

## Methodology
- **Intraday RTH Z-Score (`Z_RTH`):** `(Today's RTH High - Rolling Mean of prior W Closes) / Rolling StdDev of prior W Closes`. Condition 1 triggers at `Z_RTH >= +2.0σ`.
- **Intraday RTH Percentile (`Pct_RTH`):** Empirical percentile of today's RTH High versus the previous `W` daily RTH Highs. Reference line at `80%`, Condition 2 triggers at `Pct_RTH >= 95%`.
- **SPX Signals:** **Yellow** when 1 condition is active; **Red** when both conditions are active simultaneously.
- **Strict Causality:** All rolling statistics use strictly closed prior sessions (`shift(1)`), with daily automatic SQLite caching and manual refresh.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py