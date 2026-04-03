"""
Script 01: Import Local Institutional FX/Crypto Data (Multi-Symbol)
====================================================================

Reads raw CSV files from data/raw_csv/ (Finam/MetaTrader format),
cleans and normalizes them, and saves as parquet files.

Auto-discovers all symbols by scanning for *_1h.csv files.

Usage:
    python scripts/01_import_local_data.py

Input:
    data/raw_csv/{SYMBOL}_1d.csv
    data/raw_csv/{SYMBOL}_4h.csv
    data/raw_csv/{SYMBOL}_1h.csv

Output:
    data/raw/{SYMBOL}/1d.parquet
    data/raw/{SYMBOL}/4h.parquet
    data/raw/{SYMBOL}/1h.parquet
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

RAW_CSV_DIR = PROJECT_ROOT / "data" / "raw_csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"
TIMEFRAMES = ["1d", "4h", "1h"]


def import_csv(csv_path: Path) -> pd.DataFrame:
    """Read a Finam-format CSV and return a clean OHLCV DataFrame."""
    df = pd.read_csv(csv_path, dtype={"<DTYYYYMMDD>": str, "<TIME>": str})

    # TIME is HHMM format (4 digits). Left-pad to 4 (HHMM), then right-pad to 6 (HHMMSS).
    # e.g. "0" -> "0000" -> "000000", "0200" -> "0200" -> "020000"
    df["<TIME>"] = df["<TIME>"].str.zfill(4).str.ljust(6, "0")

    # Build DatetimeIndex from date+time
    dt_str = df["<DTYYYYMMDD>"] + df["<TIME>"]
    df.index = pd.to_datetime(dt_str, format="%Y%m%d%H%M%S", utc=True)
    df.index.name = "Datetime"

    # Rename and select columns
    df = df.rename(columns={
        "<OPEN>": "Open",
        "<HIGH>": "High",
        "<LOW>": "Low",
        "<CLOSE>": "Close",
        "<VOL>": "Volume",
    })
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()

    # Sort and dedup
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df = df.dropna(subset=["Open", "High", "Low", "Close"])

    return df


def discover_symbols() -> list[str]:
    """Auto-discover symbols by scanning for *_1h.csv files."""
    symbols = set()
    for f in RAW_CSV_DIR.glob("*_1h.csv"):
        # e.g. BTCUSD_1h.csv -> BTCUSD
        sym = f.stem.rsplit("_", 1)[0]
        symbols.add(sym)
    return sorted(symbols)


def main() -> None:
    symbols = discover_symbols()

    if not symbols:
        print(f"ERROR: No CSV files found in {RAW_CSV_DIR}")
        sys.exit(1)

    print("=" * 60)
    print(f"  Multi-Symbol Data Importer (Finam/MetaTrader CSV → Parquet)")
    print(f"  Symbols    : {len(symbols)} ({', '.join(symbols)})")
    print(f"  Timeframes : {TIMEFRAMES}")
    print(f"  Source      : {RAW_CSV_DIR}")
    print(f"  Output      : {OUTPUT_DIR}")
    print("=" * 60 + "\n")

    for symbol in symbols:
        out_dir = OUTPUT_DIR / symbol
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"  {symbol}:")
        for tf in TIMEFRAMES:
            csv_path = RAW_CSV_DIR / f"{symbol}_{tf}.csv"
            if not csv_path.exists():
                print(f"    {tf:>3s}: MISSING ({csv_path.name}), skipping")
                continue

            df = import_csv(csv_path)
            out_path = out_dir / f"{tf}.parquet"
            df.to_parquet(out_path, engine="pyarrow")

            print(f"    {tf:>3s}: {len(df):>8,} candles  "
                  f"[{df.index[0].strftime('%Y-%m-%d')} → {df.index[-1].strftime('%Y-%m-%d')}]")

    print(f"\n{'=' * 60}")
    print(f"  Import complete! {len(symbols)} symbols × {len(TIMEFRAMES)} TFs")
    print("=" * 60)


if __name__ == "__main__":
    main()
