"""
Volatile Stock Backtest Engine
Purpose: Backtest a 50-stock high-volatility watchlist across 50 systematic strategies.

How to run locally:
  1) python -m venv .venv
  2) source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
  3) pip install -r requirements.txt
  4) python volatile_stock_backtest_engine.py

Useful flags:
  --synthetic            Run fully offline on seeded synthetic OHLCV (engine demo / CI).
  --no-cache             Skip the on-disk price cache and force fresh downloads.
  --cost-bps 25          Change per-side transaction cost assumption.
  --tickers MSTR,COIN    Restrict the universe to a subset.
  --output my.xlsx       Change the output workbook path.

Outputs:
  volatile_stock_backtest_results.xlsx

Notes:
  - Uses adjusted daily OHLCV from yfinance (or seeded synthetic data with --synthetic).
  - Signals are calculated on day t and entered at the next trading day's open.
  - Stops/targets use daily high/low. If stop and target both hit on the same day,
    the model assumes the adverse stop happened first. This is conservative.
  - The trailing stop is only ratcheted with *prior* days' highs/lows, never the
    current day's extreme, so there is no intraday look-ahead.
  - Default transaction cost/slippage model is 15 bps per side, or 30 bps round trip.
  - This is research code, not financial advice.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kwargs):
        return x

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
pd.options.mode.chained_assignment = None

# -----------------------------------------------------------------------------
# Universe
# -----------------------------------------------------------------------------

WATCHLIST: Dict[str, str] = {
    # Crypto / Bitcoin beta
    "MSTR": "Strategy / MicroStrategy",
    "COIN": "Coinbase",
    "MARA": "Marathon Digital",
    "RIOT": "Riot Platforms",
    "CLSK": "CleanSpark",
    "IREN": "Iris Energy",
    "CIFR": "Cipher Mining",
    "WULF": "TeraWulf",
    "HUT": "Hut 8",
    "BTDR": "Bitdeer",
    "CORZ": "Core Scientific",
    # AI / semiconductors / high-beta tech
    "MU": "Micron",
    "AMD": "Advanced Micro Devices",
    "INTC": "Intel",
    "MRVL": "Marvell",
    "SMCI": "Super Micro Computer",
    "ARM": "Arm Holdings",
    "SNDK": "SanDisk",
    "WDC": "Western Digital",
    "AEHR": "Aehr Test Systems",
    # Quantum / speculative tech
    "IONQ": "IonQ",
    "RGTI": "Rigetti Computing",
    "QBTS": "D-Wave Quantum",
    "QUBT": "Quantum Computing Inc.",
    "PLTR": "Palantir",
    "SOUN": "SoundHound AI",
    "BBAI": "BigBear.ai",
    # EV / space / nuclear / energy transition
    "TSLA": "Tesla",
    "RIVN": "Rivian",
    "LCID": "Lucid",
    "ACHR": "Archer Aviation",
    "JOBY": "Joby Aviation",
    "RKLB": "Rocket Lab",
    "LUNR": "Intuitive Machines",
    "ASTS": "AST SpaceMobile",
    "OKLO": "Oklo",
    "SMR": "NuScale Power",
    "NNE": "Nano Nuclear Energy",
    # High-beta fintech / consumer / meme
    "HOOD": "Robinhood",
    "AFRM": "Affirm",
    "SOFI": "SoFi",
    "UPST": "Upstart",
    "OPEN": "Opendoor",
    "CVNA": "Carvana",
    "RBLX": "Roblox",
    "GME": "GameStop",
    # Biotech / genomics
    "CRSP": "CRISPR Therapeutics",
    "BEAM": "Beam Therapeutics",
    "TGTX": "TG Therapeutics",
    "DNA": "Ginkgo Bioworks",
}

THEME: Dict[str, str] = {}
for t in ["MSTR", "COIN", "MARA", "RIOT", "CLSK", "IREN", "CIFR", "WULF", "HUT", "BTDR", "CORZ"]:
    THEME[t] = "Crypto / Bitcoin beta"
for t in ["MU", "AMD", "INTC", "MRVL", "SMCI", "ARM", "SNDK", "WDC", "AEHR"]:
    THEME[t] = "AI / semis / high-beta tech"
for t in ["IONQ", "RGTI", "QBTS", "QUBT", "PLTR", "SOUN", "BBAI"]:
    THEME[t] = "Quantum / speculative tech"
for t in ["TSLA", "RIVN", "LCID", "ACHR", "JOBY", "RKLB", "LUNR", "ASTS", "OKLO", "SMR", "NNE"]:
    THEME[t] = "EV / space / nuclear"
for t in ["HOOD", "AFRM", "SOFI", "UPST", "OPEN", "CVNA", "RBLX", "GME"]:
    THEME[t] = "High-beta fintech / consumer"
for t in ["CRSP", "BEAM", "TGTX", "DNA"]:
    THEME[t] = "Biotech / genomics"

# -----------------------------------------------------------------------------
# Config (defaults; several are overridable from the command line)
# -----------------------------------------------------------------------------

DOWNLOAD_CALENDAR_DAYS = 550       # ~18 months: warmup data while reporting last 12 months
REPORT_LAST_TRADING_DAYS = 252
MIN_PRICE = 3.00
MIN_AVG_DOLLAR_VOLUME = 2_000_000  # set to 10_000_000 for stricter institutional liquidity
COST_BPS_PER_SIDE = 15             # 10 bps slippage + 5 bps commission placeholder
OUTPUT_FILE = Path("volatile_stock_backtest_results.xlsx")
CACHE_DIR = Path(".price_cache")
CACHE_MAX_AGE_HOURS = 20
DOWNLOAD_RETRIES = 3


@dataclass(frozen=True)
class Strategy:
    name: str
    family: str
    direction: str  # "long" or "short"
    setup: str
    hold_days: int
    stop_atr: float
    target_atr: float
    trail_atr: Optional[float] = None
    min_atr_pct: float = 0.0
    max_gap_at_entry_pct: float = 100.0
    rank_by: str = "atr_pct"
    notes: str = ""


# -----------------------------------------------------------------------------
# Indicators
# -----------------------------------------------------------------------------

def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])

    df["ret_1d"] = df["Close"].pct_change()
    df["logret_1d"] = np.log(df["Close"] / df["Close"].shift(1))
    df["gap_pct"] = df["Open"] / df["Close"].shift(1) - 1
    df["range_pct"] = (df["High"] - df["Low"]) / df["Close"].shift(1)

    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    df["tr"] = tr
    df["atr14"] = tr.rolling(14).mean()
    df["atr_pct"] = df["atr14"] / df["Close"]

    for n in [2, 3, 5, 8, 10, 20, 21, 50, 55, 100, 200]:
        df[f"sma{n}"] = df["Close"].rolling(n).mean()
        df[f"ema{n}"] = df["Close"].ewm(span=n, min_periods=n, adjust=False).mean()
        df[f"ret_{n}d"] = df["Close"] / df["Close"].shift(n) - 1
        df[f"high{n}"] = df["High"].rolling(n).max()
        df[f"low{n}"] = df["Low"].rolling(n).min()

    for n in [10, 20, 50, 126, 252]:
        df[f"rv{n}"] = df["logret_1d"].rolling(n).std() * np.sqrt(252)
        df[f"vol_sma{n}"] = df["Volume"].rolling(n).mean()

    df["rsi2"] = rsi(df["Close"], 2)
    df["rsi3"] = rsi(df["Close"], 3)
    df["rsi7"] = rsi(df["Close"], 7)
    df["rsi14"] = rsi(df["Close"], 14)

    mid20 = df["Close"].rolling(20).mean()
    std20 = df["Close"].rolling(20).std()
    df["bb_mid20"] = mid20
    df["bb_upper20_2"] = mid20 + 2 * std20
    df["bb_lower20_2"] = mid20 - 2 * std20
    df["bb_width20"] = (df["bb_upper20_2"] - df["bb_lower20_2"]) / mid20
    df["bb_width20_pctile126"] = df["bb_width20"].rolling(126).rank(pct=True)

    df["up_days_3"] = (df["Close"] > df["Close"].shift(1)).rolling(3).sum()
    df["down_days_3"] = (df["Close"] < df["Close"].shift(1)).rolling(3).sum()
    df["up_days_5"] = (df["Close"] > df["Close"].shift(1)).rolling(5).sum()
    df["down_days_5"] = (df["Close"] < df["Close"].shift(1)).rolling(5).sum()

    df["vol_z20"] = (df["Volume"] - df["vol_sma20"]) / df["Volume"].rolling(20).std()
    df["dollar_volume"] = df["Close"] * df["Volume"]
    df["avg_dollar_volume20"] = df["dollar_volume"].rolling(20).mean()

    # Prior rolling levels, so today's close can break yesterday's channel.
    for n in [10, 20, 50, 55, 100]:
        df[f"prior_high{n}"] = df[f"high{n}"].shift(1)
        df[f"prior_low{n}"] = df[f"low{n}"].shift(1)

    # Defragment: the many column inserts above leave the frame fragmented,
    # which makes the row-wise trade simulation slow.
    return df.copy()


# -----------------------------------------------------------------------------
# Strategy catalog: 50 strategy variants
# -----------------------------------------------------------------------------

def build_strategy_catalog() -> List[Strategy]:
    s: List[Strategy] = []

    # 1-12: Long breakout / trend continuation
    s += [
        Strategy("L01_Donchian20_Volume", "long_breakout", "long", "donchian20_volume", 8, 1.8, 3.2, 2.5, 0.04, 0.12, "vol_z20"),
        Strategy("L02_Donchian55_Volume", "long_breakout", "long", "donchian55_volume", 12, 2.2, 4.0, 3.0, 0.04, 0.15, "vol_z20"),
        Strategy("L03_ThreeDayMomentum", "long_breakout", "long", "three_day_momo", 5, 1.6, 2.4, 2.0, 0.04, 0.12, "ret_3d"),
        Strategy("L04_FiveDayMomentum", "long_breakout", "long", "five_day_momo", 8, 1.8, 3.0, 2.5, 0.04, 0.15, "ret_5d"),
        Strategy("L05_GapGoPositive", "long_breakout", "long", "gap_go_positive", 4, 1.4, 2.2, 1.8, 0.04, 0.10, "gap_pct"),
        Strategy("L06_RangeExpansionLong", "long_breakout", "long", "range_expansion_long", 6, 1.6, 2.8, 2.2, 0.04, 0.12, "range_pct"),
        Strategy("L07_SqueezeBreakout", "long_breakout", "long", "squeeze_breakout", 10, 1.8, 3.5, 2.6, 0.03, 0.12, "bb_width20_pctile126"),
        Strategy("L08_EMA8_21Cross", "long_trend", "long", "ema8_21_cross_long", 10, 1.8, 3.0, 2.5, 0.03, 0.12, "ret_5d"),
        Strategy("L09_EMA20_50Cross", "long_trend", "long", "ema20_50_cross_long", 15, 2.2, 4.0, 3.0, 0.03, 0.15, "ret_20d"),
        Strategy("L10_PullbackInUptrend_RSI2", "long_pullback", "long", "pullback_uptrend_rsi2", 4, 1.3, 1.8, None, 0.03, 0.10, "atr_pct"),
        Strategy("L11_PullbackInUptrend_BB", "long_pullback", "long", "pullback_uptrend_bb", 5, 1.4, 2.0, None, 0.03, 0.10, "atr_pct"),
        Strategy("L12_RSI50TrendReclaim", "long_trend", "long", "rsi50_reclaim", 8, 1.6, 2.5, 2.0, 0.03, 0.12, "ret_10d"),
    ]

    # 13-24: Long mean reversion / panic bounce
    s += [
        Strategy("L13_RSI2_ExtremeReversion", "long_mean_reversion", "long", "rsi2_extreme", 3, 1.2, 1.6, None, 0.04, 0.12, "atr_pct"),
        Strategy("L14_RSI3_ExtremeReversion", "long_mean_reversion", "long", "rsi3_extreme", 4, 1.3, 1.8, None, 0.04, 0.12, "atr_pct"),
        Strategy("L15_ThreeDownDaysBounce", "long_mean_reversion", "long", "three_down_bounce", 4, 1.3, 2.0, None, 0.04, 0.12, "atr_pct"),
        Strategy("L16_FiveDownDaysBounce", "long_mean_reversion", "long", "five_down_bounce", 5, 1.5, 2.2, None, 0.04, 0.12, "atr_pct"),
        Strategy("L17_GapDownFade", "long_mean_reversion", "long", "gap_down_fade", 3, 1.2, 1.8, None, 0.04, 0.15, "gap_pct"),
        Strategy("L18_ATRShockDown", "long_mean_reversion", "long", "atr_shock_down", 4, 1.4, 2.2, None, 0.04, 0.15, "range_pct"),
        Strategy("L19_LowerBBReclaim", "long_mean_reversion", "long", "lower_bb_reclaim", 5, 1.3, 2.0, None, 0.03, 0.12, "atr_pct"),
        Strategy("L20_MeanRevertToEMA5", "long_mean_reversion", "long", "mean_revert_to_ema5", 3, 1.2, 1.5, None, 0.03, 0.12, "atr_pct"),
        Strategy("L21_VolumeCapitulationBounce", "long_mean_reversion", "long", "volume_capitulation", 4, 1.4, 2.4, None, 0.04, 0.15, "vol_z20"),
        Strategy("L22_OutsideDayReversalLong", "long_mean_reversion", "long", "outside_day_reversal_long", 5, 1.4, 2.3, None, 0.04, 0.12, "range_pct"),
        Strategy("L23_LowToHighReversal", "long_mean_reversion", "long", "low_to_high_reversal", 4, 1.3, 2.0, None, 0.04, 0.12, "range_pct"),
        Strategy("L24_FailedBreakdownLong", "long_mean_reversion", "long", "failed_breakdown_long", 6, 1.5, 2.5, None, 0.04, 0.12, "atr_pct"),
    ]

    # 25-36: Short breakdown / downtrend continuation
    s += [
        Strategy("S01_Donchian20Breakdown", "short_breakdown", "short", "donchian20_breakdown", 8, 1.8, 3.0, 2.5, 0.04, 0.12, "vol_z20"),
        Strategy("S02_Donchian55Breakdown", "short_breakdown", "short", "donchian55_breakdown", 12, 2.2, 4.0, 3.0, 0.04, 0.15, "vol_z20"),
        Strategy("S03_ThreeDaySelloff", "short_breakdown", "short", "three_day_selloff", 5, 1.6, 2.5, 2.0, 0.04, 0.12, "ret_3d"),
        Strategy("S04_FiveDaySelloff", "short_breakdown", "short", "five_day_selloff", 8, 1.8, 3.0, 2.5, 0.04, 0.12, "ret_5d"),
        Strategy("S05_GapDownGo", "short_breakdown", "short", "gap_down_go", 4, 1.4, 2.2, 1.8, 0.04, 0.10, "gap_pct"),
        Strategy("S06_RangeExpansionShort", "short_breakdown", "short", "range_expansion_short", 6, 1.6, 2.8, 2.2, 0.04, 0.12, "range_pct"),
        Strategy("S07_EMA8_21CrossShort", "short_trend", "short", "ema8_21_cross_short", 10, 1.8, 3.0, 2.5, 0.03, 0.12, "ret_5d"),
        Strategy("S08_EMA20_50CrossShort", "short_trend", "short", "ema20_50_cross_short", 15, 2.2, 4.0, 3.0, 0.03, 0.15, "ret_20d"),
        Strategy("S09_RallyToEMA20Reject", "short_pullback", "short", "rally_to_ema20_reject", 5, 1.4, 2.2, None, 0.03, 0.12, "atr_pct"),
        Strategy("S10_RSI2OverboughtDowntrend", "short_pullback", "short", "rsi2_overbought_downtrend", 4, 1.3, 1.9, None, 0.03, 0.12, "atr_pct"),
        Strategy("S11_UpperBBRejectDowntrend", "short_pullback", "short", "upper_bb_reject_downtrend", 5, 1.4, 2.2, None, 0.03, 0.12, "atr_pct"),
        Strategy("S12_FailedBreakoutShort", "short_mean_reversion", "short", "failed_breakout_short", 6, 1.5, 2.5, None, 0.04, 0.12, "atr_pct"),
    ]

    # 37-50: Hybrid / regime / volatility-aware variations
    s += [
        Strategy("H01_LongOnlyHighRVBreakout", "hybrid", "long", "high_rv_breakout", 8, 2.0, 3.5, 2.8, 0.06, 0.15, "rv20"),
        Strategy("H02_LongOnlyLowVolSqueeze", "hybrid", "long", "lowvol_squeeze_long", 12, 1.8, 3.5, 2.8, 0.03, 0.12, "bb_width20_pctile126"),
        Strategy("H03_LongTrendPlusBTCProxy", "hybrid", "long", "trend_plus_market", 10, 1.8, 3.0, 2.5, 0.03, 0.12, "ret_20d"),
        Strategy("H04_LongReversalAboveSMA100", "hybrid", "long", "reversal_above_sma100", 5, 1.4, 2.2, None, 0.03, 0.12, "atr_pct"),
        Strategy("H05_ShortBreakdownBelowSMA100", "hybrid", "short", "breakdown_below_sma100", 8, 1.8, 3.0, 2.5, 0.04, 0.12, "atr_pct"),
        Strategy("H06_LongGapReversalGreenClose", "hybrid", "long", "gap_reversal_green_close", 5, 1.4, 2.2, None, 0.04, 0.15, "gap_pct"),
        Strategy("H07_ShortGapReversalRedClose", "hybrid", "short", "gap_reversal_red_close", 5, 1.4, 2.2, None, 0.04, 0.15, "gap_pct"),
        Strategy("H08_LongATHStyleBreakout", "hybrid", "long", "ath_style_breakout", 15, 2.2, 4.5, 3.2, 0.03, 0.15, "ret_50d"),
        Strategy("H09_ShortMultiMonthLow", "hybrid", "short", "multi_month_low_short", 12, 2.0, 3.5, 3.0, 0.04, 0.15, "ret_50d"),
        Strategy("H10_LongPostCrashStabilization", "hybrid", "long", "post_crash_stabilization", 7, 1.5, 2.8, None, 0.05, 0.12, "atr_pct"),
        Strategy("H11_LongVolCompressionExpansion", "hybrid", "long", "vol_compression_expansion", 10, 1.8, 3.2, 2.5, 0.03, 0.12, "range_pct"),
        Strategy("H12_ShortVolCompressionBreakdown", "hybrid", "short", "vol_compression_breakdown", 10, 1.8, 3.2, 2.5, 0.03, 0.12, "range_pct"),
        Strategy("H13_LongMAStack", "hybrid", "long", "ma_stack_long", 10, 1.8, 3.0, 2.5, 0.03, 0.12, "ret_20d"),
        Strategy("H14_ShortMAStack", "hybrid", "short", "ma_stack_short", 10, 1.8, 3.0, 2.5, 0.03, 0.12, "ret_20d"),
    ]

    assert len(s) == 50, f"Expected 50 strategies, got {len(s)}"
    return s


# -----------------------------------------------------------------------------
# Signal definitions
# -----------------------------------------------------------------------------

def signal_for_strategy(df: pd.DataFrame, st: Strategy) -> pd.Series:
    c, o, h, l, v = df["Close"], df["Open"], df["High"], df["Low"], df["Volume"]
    base_liquid = (c >= MIN_PRICE) & (df["avg_dollar_volume20"] >= MIN_AVG_DOLLAR_VOLUME) & (df["atr_pct"] >= st.min_atr_pct)
    base_gap = df["gap_pct"].abs() <= st.max_gap_at_entry_pct
    uptrend = c > df["sma50"]
    strong_uptrend = (c > df["sma50"]) & (df["sma50"] > df["sma100"])
    downtrend = c < df["sma50"]
    strong_downtrend = (c < df["sma50"]) & (df["sma50"] < df["sma100"])

    setup = st.setup
    sig = pd.Series(False, index=df.index)

    if setup == "donchian20_volume":
        sig = (c > df["prior_high20"]) & (df["Volume"] > 1.5 * df["vol_sma20"])
    elif setup == "donchian55_volume":
        sig = (c > df["prior_high55"]) & (df["Volume"] > 1.3 * df["vol_sma20"])
    elif setup == "three_day_momo":
        sig = (df["ret_3d"] > 0.12) & (c > df["ema8"]) & (df["Volume"] > df["vol_sma20"])
    elif setup == "five_day_momo":
        sig = (df["ret_5d"] > 0.18) & (c > df["ema10"]) & (df["Volume"] > df["vol_sma20"])
    elif setup == "gap_go_positive":
        sig = (df["gap_pct"] > 0.04) & (c > o) & (c > df["prior_high10"])
    elif setup == "range_expansion_long":
        sig = (df["range_pct"] > 1.5 * df["atr_pct"].shift(1)) & (c > o) & (c > df["prior_high10"])
    elif setup == "squeeze_breakout":
        sig = (df["bb_width20_pctile126"] < 0.25) & (c > df["bb_upper20_2"].shift(1)) & (df["Volume"] > df["vol_sma20"])
    elif setup == "ema8_21_cross_long":
        sig = (df["ema8"] > df["ema21"]) & (df["ema8"].shift(1) <= df["ema21"].shift(1))
    elif setup == "ema20_50_cross_long":
        sig = (df["ema20"] > df["ema50"]) & (df["ema20"].shift(1) <= df["ema50"].shift(1))
    elif setup == "pullback_uptrend_rsi2":
        sig = strong_uptrend & (df["rsi2"] < 10) & (c < df["ema5"])
    elif setup == "pullback_uptrend_bb":
        sig = strong_uptrend & (c < df["bb_lower20_2"]) & (df["rsi3"] < 20)
    elif setup == "rsi50_reclaim":
        sig = uptrend & (df["rsi14"] > 50) & (df["rsi14"].shift(1) <= 50)
    elif setup == "rsi2_extreme":
        sig = (df["rsi2"] < 5) & (c > df["sma100"])
    elif setup == "rsi3_extreme":
        sig = (df["rsi3"] < 10) & (c > df["sma100"])
    elif setup == "three_down_bounce":
        sig = (df["down_days_3"] >= 3) & (df["ret_3d"] < -0.10) & (c > df["sma100"])
    elif setup == "five_down_bounce":
        sig = (df["down_days_5"] >= 5) & (df["ret_5d"] < -0.15) & (c > df["sma100"])
    elif setup == "gap_down_fade":
        sig = (df["gap_pct"] < -0.05) & (c > o) & (c > df["sma100"])
    elif setup == "atr_shock_down":
        sig = (df["ret_1d"] < -1.5 * df["atr_pct"].shift(1)) & (c > df["sma100"])
    elif setup == "lower_bb_reclaim":
        sig = (l < df["bb_lower20_2"]) & (c > df["bb_lower20_2"]) & (c > df["sma100"])
    elif setup == "mean_revert_to_ema5":
        sig = (c < df["ema5"] * 0.93) & (c > df["sma100"])
    elif setup == "volume_capitulation":
        sig = (df["ret_1d"] < -0.08) & (df["vol_z20"] > 2.0) & (c > df["sma100"])
    elif setup == "outside_day_reversal_long":
        sig = (h > h.shift(1)) & (l < l.shift(1)) & (c > o) & (c > c.shift(1)) & (df["ret_3d"] < 0)
    elif setup == "low_to_high_reversal":
        sig = (l <= df["prior_low10"]) & (c > o) & (c > c.shift(1))
    elif setup == "failed_breakdown_long":
        sig = (l < df["prior_low20"]) & (c > df["prior_low20"]) & (c > o)

    # Short-side setups
    elif setup == "donchian20_breakdown":
        sig = (c < df["prior_low20"]) & (df["Volume"] > 1.3 * df["vol_sma20"])
    elif setup == "donchian55_breakdown":
        sig = (c < df["prior_low55"]) & (df["Volume"] > 1.3 * df["vol_sma20"])
    elif setup == "three_day_selloff":
        sig = (df["ret_3d"] < -0.12) & (c < df["ema8"]) & (df["Volume"] > df["vol_sma20"])
    elif setup == "five_day_selloff":
        sig = (df["ret_5d"] < -0.18) & (c < df["ema10"]) & (df["Volume"] > df["vol_sma20"])
    elif setup == "gap_down_go":
        sig = (df["gap_pct"] < -0.04) & (c < o) & (c < df["prior_low10"])
    elif setup == "range_expansion_short":
        sig = (df["range_pct"] > 1.5 * df["atr_pct"].shift(1)) & (c < o) & (c < df["prior_low10"])
    elif setup == "ema8_21_cross_short":
        sig = (df["ema8"] < df["ema21"]) & (df["ema8"].shift(1) >= df["ema21"].shift(1))
    elif setup == "ema20_50_cross_short":
        sig = (df["ema20"] < df["ema50"]) & (df["ema20"].shift(1) >= df["ema50"].shift(1))
    elif setup == "rally_to_ema20_reject":
        sig = strong_downtrend & (h >= df["ema20"]) & (c < df["ema20"]) & (c < o)
    elif setup == "rsi2_overbought_downtrend":
        sig = strong_downtrend & (df["rsi2"] > 90) & (c > df["ema5"])
    elif setup == "upper_bb_reject_downtrend":
        sig = strong_downtrend & (h > df["bb_upper20_2"]) & (c < df["bb_upper20_2"]) & (c < o)
    elif setup == "failed_breakout_short":
        sig = (h > df["prior_high20"]) & (c < df["prior_high20"]) & (c < o)

    # Hybrid setups
    elif setup == "high_rv_breakout":
        sig = (df["rv20"] > df["rv20"].rolling(126).quantile(0.70)) & (c > df["prior_high20"]) & (c > o)
    elif setup == "lowvol_squeeze_long":
        sig = (df["bb_width20_pctile126"] < 0.15) & (c > df["prior_high10"]) & (df["Volume"] > 1.2 * df["vol_sma20"])
    elif setup == "trend_plus_market":
        # Placeholder: single-name trend; add QQQ/BTC filters externally if desired.
        sig = (c > df["sma50"]) & (df["ret_20d"] > 0.15) & (df["rsi14"] > 55)
    elif setup == "reversal_above_sma100":
        sig = (c > df["sma100"]) & (df["rsi2"] < 8) & (df["ret_5d"] < -0.10)
    elif setup == "breakdown_below_sma100":
        sig = (c < df["sma100"]) & (c < df["prior_low20"]) & (df["Volume"] > df["vol_sma20"])
    elif setup == "gap_reversal_green_close":
        sig = (df["gap_pct"] < -0.05) & (c > o) & (c > (h + l) / 2)
    elif setup == "gap_reversal_red_close":
        sig = (df["gap_pct"] > 0.05) & (c < o) & (c < (h + l) / 2)
    elif setup == "ath_style_breakout":
        sig = (c > df["prior_high100"]) & (df["ret_50d"] > 0.20) & (df["Volume"] > df["vol_sma20"])
    elif setup == "multi_month_low_short":
        sig = (c < df["prior_low100"]) & (df["ret_50d"] < -0.20) & (df["Volume"] > df["vol_sma20"])
    elif setup == "post_crash_stabilization":
        sig = (df["ret_20d"] < -0.30) & (df["rsi2"] < 10) & (c > o)
    elif setup == "vol_compression_expansion":
        sig = (df["bb_width20_pctile126"] < 0.25) & (df["range_pct"] > 1.3 * df["atr_pct"].shift(1)) & (c > o)
    elif setup == "vol_compression_breakdown":
        sig = (df["bb_width20_pctile126"] < 0.25) & (df["range_pct"] > 1.3 * df["atr_pct"].shift(1)) & (c < o)
    elif setup == "ma_stack_long":
        sig = (df["ema8"] > df["ema21"]) & (df["ema21"] > df["sma50"]) & (df["sma50"] > df["sma100"]) & (df["ret_5d"] > 0.05)
    elif setup == "ma_stack_short":
        sig = (df["ema8"] < df["ema21"]) & (df["ema21"] < df["sma50"]) & (df["sma50"] < df["sma100"]) & (df["ret_5d"] < -0.05)
    else:
        raise ValueError(f"Unknown setup: {setup}")

    return (sig & base_liquid & base_gap).fillna(False)


# -----------------------------------------------------------------------------
# Event-driven trade simulation
# -----------------------------------------------------------------------------

def simulate_trades_for_ticker(df: pd.DataFrame, ticker: str, st: Strategy) -> pd.DataFrame:
    sig = signal_for_strategy(df, st)
    rows = []
    dates = list(df.index)
    i = 0
    round_trip_cost = 2 * COST_BPS_PER_SIDE / 10_000.0

    while i < len(df) - 2:
        if not sig.iloc[i]:
            i += 1
            continue

        entry_idx = i + 1
        entry_date = dates[entry_idx]
        entry_row = df.iloc[entry_idx]
        entry_price = float(entry_row["Open"])
        entry_atr = float(df["atr14"].iloc[i])
        entry_atr_pct = float(df["atr_pct"].iloc[i])
        signal_close = float(df["Close"].iloc[i])

        if not np.isfinite(entry_price) or not np.isfinite(entry_atr) or entry_price < MIN_PRICE:
            i += 1
            continue

        # True entry-day gap filter: skip entries where the open gaps through
        # the setup by more than the strategy allows (fills would be far from
        # the modeled level). The signal-day gap filter still applies upstream.
        entry_gap = entry_price / signal_close - 1
        if abs(entry_gap) > st.max_gap_at_entry_pct:
            i += 1
            continue

        if st.direction == "long":
            stop = entry_price - st.stop_atr * entry_atr
            target = entry_price + st.target_atr * entry_atr
        else:
            stop = entry_price + st.stop_atr * entry_atr
            target = entry_price - st.target_atr * entry_atr
        trail_stop = stop

        exit_price = None
        exit_date = None
        exit_reason = "time"
        mfe = 0.0
        mae = 0.0
        highest = entry_price
        lowest = entry_price
        max_j = min(len(df) - 1, entry_idx + st.hold_days)

        for j in range(entry_idx, max_j + 1):
            row = df.iloc[j]
            high = float(row["High"])
            low = float(row["Low"])
            date = dates[j]

            highest = max(highest, high)
            lowest = min(lowest, low)

            # The stop level checked today was set from PRIOR days only; the
            # trail is ratcheted after the exit checks so today's favorable
            # extreme can never protect us from today's adverse extreme.
            active_stop = trail_stop

            if st.direction == "long":
                mfe = max(mfe, (highest / entry_price) - 1)
                mae = min(mae, (lowest / entry_price) - 1)
                # Conservative same-day ordering: stop before target.
                if low <= active_stop:
                    exit_price, exit_date, exit_reason = active_stop, date, "stop_or_trail"
                    break
                if high >= target:
                    exit_price, exit_date, exit_reason = target, date, "target"
                    break
                if st.trail_atr is not None:
                    trail_stop = max(trail_stop, highest - st.trail_atr * entry_atr)
            else:
                mfe = max(mfe, (entry_price / lowest) - 1)
                mae = min(mae, (entry_price / highest) - 1)
                if high >= active_stop:
                    exit_price, exit_date, exit_reason = active_stop, date, "stop_or_trail"
                    break
                if low <= target:
                    exit_price, exit_date, exit_reason = target, date, "target"
                    break
                if st.trail_atr is not None:
                    trail_stop = min(trail_stop, lowest + st.trail_atr * entry_atr)

        if exit_price is None:
            exit_date = dates[max_j]
            exit_price = float(df.iloc[max_j]["Close"])
            exit_reason = "time"
            exit_j = max_j
        else:
            exit_j = j

        if st.direction == "long":
            gross_ret = exit_price / entry_price - 1
        else:
            gross_ret = entry_price / exit_price - 1
        net_ret = gross_ret - round_trip_cost

        # R multiple: profit measured in units of initial risk (stop distance).
        initial_risk_pct = st.stop_atr * entry_atr / entry_price
        r_multiple = net_ret / initial_risk_pct if initial_risk_pct > 0 else np.nan

        rows.append({
            "ticker": ticker,
            "strategy": st.name,
            "family": st.family,
            "direction": st.direction,
            "entry_date": entry_date,
            "exit_date": exit_date,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "gross_return": gross_ret,
            "net_return": net_ret,
            "r_multiple": r_multiple,
            "win": net_ret > 0,
            "hold_days": (pd.Timestamp(exit_date) - pd.Timestamp(entry_date)).days,
            "hold_bars": exit_j - entry_idx + 1,
            "exit_reason": exit_reason,
            "mfe": mfe,
            "mae": mae,
            "entry_atr_pct": entry_atr_pct,
            "entry_gap_pct": entry_gap,
        })

        # No overlapping trades for same ticker/strategy.
        i = max_j + 1

    return pd.DataFrame(rows)


def max_drawdown_from_returns(returns: Iterable[float]) -> float:
    returns = list(returns)
    equity = pd.Series(np.cumprod([1.0] + [1 + r for r in returns]))
    peak = equity.cummax()
    dd = equity / peak - 1
    return float(dd.min()) if len(dd) else np.nan


def summarize_trades(trades: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    empty = pd.DataFrame()
    if trades.empty:
        return empty, empty, empty, empty

    def profit_factor(x: pd.Series) -> float:
        gains = x[x > 0].sum()
        losses = -x[x < 0].sum()
        if losses == 0:
            return np.inf if gains > 0 else np.nan
        return gains / losses

    def max_consecutive_losses(wins: pd.Series) -> int:
        worst = run = 0
        for w in wins:
            run = 0 if w else run + 1
            worst = max(worst, run)
        return worst

    summary_rows = []
    for strat, g in trades.sort_values("exit_date").groupby("strategy"):
        rets = g["net_return"].dropna().tolist()
        avg = np.mean(rets) if rets else np.nan
        sd = np.std(rets, ddof=1) if len(rets) > 1 else np.nan
        t_stat = avg / (sd / np.sqrt(len(rets))) if rets and np.isfinite(sd) and sd > 0 else np.nan
        summary_rows.append({
            "strategy": strat,
            "family": g["family"].iloc[0],
            "direction": g["direction"].iloc[0],
            "trades": len(g),
            "tickers_traded": g["ticker"].nunique(),
            "win_rate": g["win"].mean(),
            "avg_trade_return": avg,
            "median_trade_return": np.median(rets) if rets else np.nan,
            "avg_r_multiple": g["r_multiple"].mean(),
            "total_compounded_trade_return": np.prod([1 + r for r in rets]) - 1 if rets else np.nan,
            "profit_factor": profit_factor(g["net_return"]),
            "t_stat": t_stat,
            "max_trade_drawdown": max_drawdown_from_returns(rets),
            "max_consecutive_losses": max_consecutive_losses(g["win"]),
            "best_trade": np.max(rets) if rets else np.nan,
            "worst_trade": np.min(rets) if rets else np.nan,
            "avg_hold_days_calendar": g["hold_days"].mean(),
            "avg_hold_bars": g["hold_bars"].mean(),
            "target_exits_pct": (g["exit_reason"] == "target").mean(),
            "stop_exits_pct": (g["exit_reason"] == "stop_or_trail").mean(),
            "time_exits_pct": (g["exit_reason"] == "time").mean(),
            "score": score_strategy(g),
        })
    strategy_summary = pd.DataFrame(summary_rows).sort_values("score", ascending=False)

    per_ticker = []
    for (strat, ticker), g in trades.groupby(["strategy", "ticker"]):
        rets = g["net_return"].dropna().tolist()
        per_ticker.append({
            "strategy": strat,
            "ticker": ticker,
            "trades": len(g),
            "win_rate": g["win"].mean(),
            "avg_trade_return": np.mean(rets) if rets else np.nan,
            "avg_r_multiple": g["r_multiple"].mean(),
            "total_compounded_trade_return": np.prod([1 + r for r in rets]) - 1 if rets else np.nan,
            "profit_factor": profit_factor(g["net_return"]),
        })
    per_ticker_summary = pd.DataFrame(per_ticker).sort_values(["strategy", "total_compounded_trade_return"], ascending=[True, False])

    best_by_ticker_rows = []
    for ticker, g in per_ticker_summary.groupby("ticker"):
        valid = g[g["trades"] >= 3].copy()
        if valid.empty:
            continue
        valid["ticker_score"] = valid["avg_trade_return"] * np.sqrt(valid["trades"]) * (valid["win_rate"] + 0.25)
        row = valid.sort_values("ticker_score", ascending=False).iloc[0].to_dict()
        best_by_ticker_rows.append(row)
    best_by_ticker = pd.DataFrame(best_by_ticker_rows).sort_values("ticker_score", ascending=False) if best_by_ticker_rows else pd.DataFrame()

    theme_rows = []
    themed = trades.assign(theme=trades["ticker"].map(THEME).fillna("Other"))
    for (theme, direction), g in themed.groupby(["theme", "direction"]):
        rets = g["net_return"].dropna().tolist()
        theme_rows.append({
            "theme": theme,
            "direction": direction,
            "trades": len(g),
            "tickers": g["ticker"].nunique(),
            "win_rate": g["win"].mean(),
            "avg_trade_return": np.mean(rets) if rets else np.nan,
            "avg_r_multiple": g["r_multiple"].mean(),
            "profit_factor": profit_factor(g["net_return"]),
            "best_strategy_by_avg": g.groupby("strategy")["net_return"].mean().idxmax() if len(g) else "",
        })
    theme_summary = pd.DataFrame(theme_rows).sort_values(["theme", "direction"])

    return strategy_summary, per_ticker_summary, best_by_ticker, theme_summary


def score_strategy(g: pd.DataFrame) -> float:
    # Penalize tiny sample sizes and unstable strategies.
    n = len(g)
    if n < 20:
        sample_penalty = n / 20
    else:
        sample_penalty = 1.0
    avg = g["net_return"].mean()
    wr = g["win"].mean()
    pf_gains = g.loc[g["net_return"] > 0, "net_return"].sum()
    pf_losses = -g.loc[g["net_return"] < 0, "net_return"].sum()
    pf = pf_gains / pf_losses if pf_losses > 0 else 3.0
    pf = min(pf, 3.0)
    mdd = abs(max_drawdown_from_returns(g.sort_values("exit_date")["net_return"].tolist()))
    # Custom research score: expected value, frequency, win rate, PF, drawdown.
    return float(sample_penalty * (avg * 100 + 0.5 * wr + 0.2 * pf - 0.5 * mdd))


# -----------------------------------------------------------------------------
# Data: yfinance download with cache + retries, or synthetic generation
# -----------------------------------------------------------------------------

def _strip_tz(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
        df = df.copy()
        df.index = df.index.tz_localize(None)
    return df


def _cache_path(cache_dir: Path, ticker: str) -> Path:
    return cache_dir / f"{ticker}.csv"


def _load_cached(cache_dir: Path, ticker: str) -> Optional[pd.DataFrame]:
    p = _cache_path(cache_dir, ticker)
    if not p.exists():
        return None
    age_hours = (time.time() - p.stat().st_mtime) / 3600
    if age_hours > CACHE_MAX_AGE_HOURS:
        return None
    try:
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        return df if not df.empty else None
    except Exception:
        return None


def download_data(tickers: List[str], cache_dir: Optional[Path]) -> Dict[str, pd.DataFrame]:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise SystemExit("Install dependencies first: pip install -r requirements.txt") from exc

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    start = (pd.Timestamp.today().normalize() - pd.Timedelta(days=DOWNLOAD_CALENDAR_DAYS)).strftime("%Y-%m-%d")
    data: Dict[str, pd.DataFrame] = {}
    needed = ["Open", "High", "Low", "Close", "Volume"]

    for ticker in tqdm(tickers, desc="Downloading data"):
        raw = _load_cached(cache_dir, ticker) if cache_dir is not None else None
        if raw is None:
            for attempt in range(DOWNLOAD_RETRIES):
                try:
                    raw = yf.download(
                        ticker,
                        start=start,
                        auto_adjust=True,
                        progress=False,
                        group_by="column",
                        threads=False,
                    )
                    if raw is not None and not raw.empty:
                        break
                except Exception as e:
                    if attempt == DOWNLOAD_RETRIES - 1:
                        print(f"Download failed for {ticker}: {e}")
                        raw = None
                time.sleep(1.5 * (attempt + 1))
            if raw is None or raw.empty:
                print(f"No data: {ticker}")
                continue
            # yfinance sometimes returns multiindex columns.
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            if any(c not in raw.columns for c in needed):
                print(f"Missing OHLCV columns: {ticker}")
                continue
            raw = _strip_tz(raw[needed].dropna())
            if cache_dir is not None:
                raw.to_csv(_cache_path(cache_dir, ticker))
        else:
            raw = _strip_tz(raw[needed].dropna())

        if len(raw) < 60:
            print(f"Too little history for {ticker}: {len(raw)} rows (skipping)")
            continue
        data[ticker] = add_indicators(raw)
    return data


def generate_synthetic_data(tickers: List[str], n_days: int = 380, seed: int = 7) -> Dict[str, pd.DataFrame]:
    """Seeded regime-switching GBM with gaps and volume spikes.

    Exists so the full engine (indicators, all 50 setups, trade sim, report
    generation) can run and be validated offline. Results from this mode are
    for engine verification only and say nothing about real market edge.
    """
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)
    data: Dict[str, pd.DataFrame] = {}

    for k, ticker in enumerate(tqdm(tickers, desc="Generating synthetic data")):
        rng = np.random.default_rng(seed + k * 1009)
        start_price = float(rng.uniform(5, 300))
        base_vol = float(rng.uniform(0.035, 0.09))       # daily vol: genuinely volatile names
        drift = float(rng.normal(0.0004, 0.0012))

        # Two-state volatility regime (calm / stressed) with sticky transitions.
        stressed = False
        closes, opens, highs, lows, vols = [], [], [], [], []
        close = start_price
        base_volume = float(rng.uniform(1e6, 4e7))
        for _ in range(n_days):
            if stressed:
                stressed = rng.random() > 0.10
            else:
                stressed = rng.random() < 0.04
            day_vol = base_vol * (2.2 if stressed else 1.0)

            gap = float(rng.normal(0, day_vol * 0.45))
            # Occasional news gap.
            if rng.random() < 0.03:
                gap += float(rng.choice([-1, 1])) * float(rng.uniform(0.05, 0.18))
            o = close * float(np.exp(gap))
            ret = drift + float(rng.normal(0, day_vol))
            c = o * float(np.exp(ret))
            span = abs(float(rng.normal(0, day_vol))) + day_vol * 0.5
            h = max(o, c) * float(np.exp(abs(rng.normal(0, span * 0.4))))
            l = min(o, c) * float(np.exp(-abs(rng.normal(0, span * 0.4))))
            v = base_volume * float(np.exp(rng.normal(0, 0.5))) * (1 + 6 * abs(ret))
            close = c
            opens.append(o); highs.append(h); lows.append(l); closes.append(c); vols.append(v)

        raw = pd.DataFrame(
            {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": vols},
            index=dates,
        )
        data[ticker] = add_indicators(raw)
    return data


def build_universe_report(data: Dict[str, pd.DataFrame], data_source: str) -> pd.DataFrame:
    rows = []
    for t, df in data.items():
        if df.empty:
            continue
        last = df.iloc[-1]
        look = df.tail(REPORT_LAST_TRADING_DAYS)
        rows.append({
            "ticker": t,
            "company": WATCHLIST.get(t, ""),
            "theme": THEME.get(t, ""),
            "data_source": data_source,
            "history_days": len(df),
            "last_close": last["Close"],
            "passes_price_filter_$3": bool(last["Close"] >= MIN_PRICE),
            "avg_dollar_volume20": last.get("avg_dollar_volume20", np.nan),
            "atr_pct": last.get("atr_pct", np.nan),
            "realized_vol_20d": last.get("rv20", np.nan),
            "realized_vol_126d": last.get("rv126", np.nan),
            "one_year_high": look["High"].max(),
            "one_year_low": look["Low"].min(),
            "pct_off_one_year_high": last["Close"] / look["High"].max() - 1,
            "plus_5pct_days_1y": int((look["ret_1d"] >= 0.05).sum()),
            "minus_5pct_days_1y": int((look["ret_1d"] <= -0.05).sum()),
            "two_way_days_total": int((look["ret_1d"].abs() >= 0.05).sum()),
        })
    return pd.DataFrame(rows).sort_values("two_way_days_total", ascending=False)


# -----------------------------------------------------------------------------
# Main run
# -----------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Backtest a volatile-stock watchlist across 50 systematic strategies.")
    p.add_argument("--synthetic", action="store_true", help="Run offline on seeded synthetic OHLCV (engine demo, not market results).")
    p.add_argument("--no-cache", action="store_true", help="Skip the on-disk price cache.")
    p.add_argument("--cache-dir", type=Path, default=CACHE_DIR, help="Directory for cached price CSVs.")
    p.add_argument("--cost-bps", type=float, default=COST_BPS_PER_SIDE, help="Transaction cost in bps per side.")
    p.add_argument("--min-price", type=float, default=MIN_PRICE, help="Minimum share price filter.")
    p.add_argument("--min-dollar-volume", type=float, default=MIN_AVG_DOLLAR_VOLUME, help="Minimum 20d average dollar volume.")
    p.add_argument("--tickers", type=str, default="", help="Comma-separated subset of the watchlist to run.")
    p.add_argument("--output", type=Path, default=OUTPUT_FILE, help="Output .xlsx path.")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    global COST_BPS_PER_SIDE, MIN_PRICE, MIN_AVG_DOLLAR_VOLUME
    args = parse_args(argv)
    COST_BPS_PER_SIDE = args.cost_bps
    MIN_PRICE = args.min_price
    MIN_AVG_DOLLAR_VOLUME = args.min_dollar_volume

    tickers = list(WATCHLIST.keys())
    if args.tickers:
        wanted = {t.strip().upper() for t in args.tickers.split(",") if t.strip()}
        unknown = wanted - set(tickers)
        if unknown:
            raise SystemExit(f"Not in watchlist: {sorted(unknown)}")
        tickers = [t for t in tickers if t in wanted]

    data_source = "synthetic (seeded RNG — engine demo only)" if args.synthetic else "yfinance adjusted daily OHLCV"
    print(f"Running volatile-stock backtest for {len(tickers)} tickers and 50 strategies.")
    print(f"Data source: {data_source}")
    print(f"Price filter: current and entry-day close/open must be >= ${MIN_PRICE:.2f}")
    print(f"Cost model: {COST_BPS_PER_SIDE:g} bps per side.")

    if args.synthetic:
        data = generate_synthetic_data(tickers)
    else:
        cache_dir = None if args.no_cache else args.cache_dir
        data = download_data(tickers, cache_dir)
    if not data:
        raise SystemExit("No data available. Check internet connection or yfinance availability, or run with --synthetic.")

    universe_report = build_universe_report(data, data_source)
    valid_tickers = universe_report.loc[universe_report["passes_price_filter_$3"], "ticker"].tolist()
    print(f"{len(valid_tickers)} tickers pass the current ${MIN_PRICE:.2f} price filter.")

    strategies = build_strategy_catalog()
    strategy_definitions = pd.DataFrame([asdict(x) for x in strategies])

    all_trades = []
    for ticker in tqdm(valid_tickers, desc="Backtesting tickers"):
        df_full = data[ticker]
        # Keep enough warmup, but report trades entered only during last 252 trading days.
        report_start = df_full.index[-REPORT_LAST_TRADING_DAYS] if len(df_full) > REPORT_LAST_TRADING_DAYS else df_full.index[0]
        for st in strategies:
            trades = simulate_trades_for_ticker(df_full, ticker, st)
            if not trades.empty:
                trades = trades[trades["entry_date"] >= report_start]
                all_trades.append(trades)

    trades_df = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    print(f"{len(trades_df)} trades simulated in the report window.")
    strategy_summary, per_ticker_summary, best_by_ticker, theme_summary = summarize_trades(trades_df)

    instructions = pd.DataFrame([
        {"section": "Data source", "detail": data_source},
        {"section": "Read first", "detail": "Signals are calculated at the close and entered at the next open. Stop/target is modeled using daily high/low. If stop and target hit the same day, stop wins. Trailing stops only ratchet on prior days' extremes (no intraday look-ahead)."},
        {"section": "Costs", "detail": f"Results include {COST_BPS_PER_SIDE:g} bps per side. Raise this for thin stocks or market orders."},
        {"section": "Price filter", "detail": f"Stocks under ${MIN_PRICE:.2f} are excluded at the current-universe stage and at trade entry."},
        {"section": "Gap filter", "detail": "Entries are skipped when the actual entry-day open gaps beyond the strategy's max_gap_at_entry_pct from the signal close."},
        {"section": "R multiples", "detail": "avg_r_multiple expresses the average trade in units of initial risk (ATR stop distance). Positive expectancy in R is more comparable across strategies than raw returns."},
        {"section": "Minimum sample", "detail": "Ignore strategies with very few trades. For this universe, prefer 50+ total trades across stocks and 3+ trades on a specific ticker before trusting a ticker-specific conclusion."},
        {"section": "Next improvement", "detail": "Add QQQ, BTC-USD, sector ETF, earnings dates, short-borrow availability, option IV rank, and intraday data for better realism."},
        {"section": "Not advice", "detail": "Research output only. Validate out-of-sample and paper trade before risking capital."},
    ])

    # openpyxl cannot serialize tz-aware timestamps.
    if not trades_df.empty:
        for col in ["entry_date", "exit_date"]:
            s = pd.to_datetime(trades_df[col])
            trades_df[col] = s.dt.tz_localize(None) if s.dt.tz is not None else s

    with pd.ExcelWriter(args.output, engine="openpyxl") as writer:
        universe_report.to_excel(writer, sheet_name="Universe", index=False)
        strategy_definitions.to_excel(writer, sheet_name="Strategy_Definitions", index=False)
        strategy_summary.to_excel(writer, sheet_name="Strategy_Summary", index=False)
        per_ticker_summary.to_excel(writer, sheet_name="Per_Ticker_Strategy", index=False)
        best_by_ticker.to_excel(writer, sheet_name="Best_By_Ticker", index=False)
        theme_summary.to_excel(writer, sheet_name="Theme_Summary", index=False)
        trades_df.to_excel(writer, sheet_name="Trades", index=False)
        instructions.to_excel(writer, sheet_name="Instructions", index=False)

    print(f"Done. Wrote {args.output.resolve()}")
    if not strategy_summary.empty:
        print("\nTop 10 strategies by research score:")
        cols = ["strategy", "family", "direction", "trades", "win_rate", "avg_trade_return", "avg_r_multiple", "profit_factor", "max_trade_drawdown", "score"]
        print(strategy_summary[cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
