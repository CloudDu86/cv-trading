"""
Script 01: Fetch Historical OHLCV Data (Multi-Symbol)
======================================================

Downloads data for a basket of US stocks at 3 timeframes (1d, 1h, 15m)
from Yahoo Finance, normalizes to UTC, and saves as parquet files.

Usage:
    python scripts/01_fetch_data.py

Output:
    data/raw/{SYMBOL}/{tf}.parquet  (for each symbol and timeframe)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tqdm import tqdm

from src.data.fetcher import USStockFetcher

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SYMBOLS = [
    "SPY",   # S&P 500 benchmark
    "IWM",   # Russell 2000 small-cap ETF
    "NVDA",  # High-momentum mega-cap tech
    "JPM",   # Financials — macro/rate sensitive
    "XOM",   # Energy — commodity cycle driven
    "UNH",   # Healthcare — defensive
    "WMT",   # Consumer staples — counter-cyclical
    "CAT",   # Industrials — pro-cyclical
    "TSLA",  # High-vol, meme dynamics
    "COIN",  # Crypto proxy — extreme volatility
    "NEE",   # Utilities — dividend heavy, low vol
    "BA",    # Distressed/event-driven
]

# yfinance period limits per interval
TIMEFRAME_PERIODS = {
    "1d": "730d",
    "1h": "730d",
    "15m": "60d",
}
TIMEFRAMES = list(TIMEFRAME_PERIODS.keys())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print(f"  Multi-Symbol Data Fetcher")
    print(f"  Symbols    : {SYMBOLS}")
    print(f"  Timeframes : {TIMEFRAMES}")
    print("=" * 60 + "\n")

    total_tasks = len(SYMBOLS) * len(TIMEFRAMES)
    success = 0
    errors = []

    t0 = time.perf_counter()

    for symbol in tqdm(SYMBOLS, desc="Symbols"):
        fetcher = USStockFetcher(symbol)
        data_dir = PROJECT_ROOT / "data" / "raw" / symbol

        for tf in TIMEFRAMES:
            period = TIMEFRAME_PERIODS[tf]
            desc = f"{symbol}/{tf}"

            try:
                df = fetcher.fetch(interval=tf, period=period)
                filepath = data_dir / f"{tf}.parquet"
                fetcher.save_to_parquet(df, filepath)

                tqdm.write(
                    f"  {desc:>12s}:  {len(df):>6,} candles  "
                    f"[{df.index[0].strftime('%Y-%m-%d')} → {df.index[-1].strftime('%Y-%m-%d')}]"
                )

                assert df.index.tz is not None
                assert str(df.index.tz) == "UTC"
                assert not df.index.duplicated().any()

                success += 1

            except Exception as e:
                tqdm.write(f"  {desc:>12s}:  ERROR — {e}")
                errors.append(desc)

    elapsed = time.perf_counter() - t0

    print(f"\n{'='*60}")
    print(f"  Fetch complete!")
    print(f"  Success : {success}/{total_tasks}")
    print(f"  Errors  : {len(errors)}")
    print(f"  Time    : {elapsed:.1f}s")
    if errors:
        print(f"  Failed  : {errors}")
    print("=" * 60)


if __name__ == "__main__":
    main()
