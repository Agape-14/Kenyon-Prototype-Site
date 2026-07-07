# Volatile Stock Backtest Engine

Backtests a 50-stock high-volatility watchlist (crypto miners, high-beta tech,
quantum, EV/space/nuclear, fintech/meme, biotech) across **50 systematic
strategies**: long/short breakouts, trend crosses, pullbacks, mean reversion,
and volatility-regime hybrids. Produces a multi-sheet Excel research workbook.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python volatile_stock_backtest_engine.py                 # live yfinance data
python volatile_stock_backtest_engine.py --synthetic     # offline engine demo
```

Useful flags:

| Flag | Purpose |
|---|---|
| `--synthetic` | Run fully offline on seeded synthetic OHLCV. Validates the engine end-to-end; results are **not** market results. |
| `--cost-bps 25` | Change the per-side cost/slippage assumption (default 15). |
| `--tickers MSTR,COIN,TSLA` | Run a subset of the watchlist. |
| `--no-cache` / `--cache-dir DIR` | Control the on-disk price cache (default `.price_cache/`, refreshed after ~20h). |
| `--min-price` / `--min-dollar-volume` | Adjust liquidity filters. |
| `--output my.xlsx` | Change the output path. |

## Output workbook sheets

- **Universe** — volatility/liquidity profile of each ticker (±5% day counts, ATR%, realized vol).
- **Strategy_Definitions** — the full 50-strategy catalog with stops/targets/holds in ATR units.
- **Strategy_Summary** — per-strategy stats: win rate, avg return, avg R multiple, profit factor, t-stat, max drawdown, max consecutive losses, exit-reason mix, research score.
- **Per_Ticker_Strategy** / **Best_By_Ticker** — which strategy historically fit which name.
- **Theme_Summary** — results aggregated by theme (crypto beta, semis, quantum, …) and direction.
- **Trades** — every simulated trade with entry/exit, R multiple, MFE/MAE, exit reason.
- **Instructions** — methodology notes and caveats.

## Methodology (and what was fixed vs. the first draft)

- Signals computed on day *t* close, entered at day *t+1* open.
- Stops/targets evaluated on daily high/low; if both hit the same day, the
  **stop is assumed to fill first** (conservative).
- **No intraday look-ahead in trailing stops**: the trail only ratchets on
  *prior* days' extremes — the original draft raised the trail with the current
  day's high before checking the current day's low, which inflated results.
- **True entry-day gap filter**: `max_gap_at_entry_pct` is enforced against the
  actual entry-day open (the original only checked the signal day's gap).
- **Valid download window**: the original passed `period="18mo"` to yfinance,
  which is not an accepted period and failed every download; this version uses
  an explicit ~550-calendar-day start date.
- Downloads retry with backoff and are cached to CSV; tz-aware indexes are
  stripped so Excel export can't fail.
- Costs default to 15 bps per side (30 bps round trip).
- Added metrics: **R multiples** (return in units of initial ATR-stop risk),
  t-stat of mean trade return, max consecutive losses, hold in trading bars,
  tickers-traded per strategy, and a per-theme summary sheet.

## Caveats

This is research code, not financial advice. One year of daily data across 50
strategies is a strategy *screen*, not validation — expect survivorship bias in
the watchlist itself, and validate anything interesting out-of-sample with
earnings dates, borrow availability, and intraday fills before risking capital.
The `rank_by` field in the catalog is metadata for a future portfolio layer
(ranking concurrent signals under a position limit); it does not affect current
results.
