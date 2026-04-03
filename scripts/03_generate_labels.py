"""
Script 03: Multi-Dimension Label Generator
============================================

Generates forward-return labels from 1h anchor data across all symbols.
Supports configurable horizon and threshold for multi-dimension ablation.

Label encoding:  2 = Up  |  1 = Neutral  |  0 = Down

Usage:
    python scripts/03_generate_labels.py
    python scripts/03_generate_labels.py --horizon 24 --threshold 0.005
    python scripts/03_generate_labels.py --horizon 6  --threshold 0.002

Output:
    data/labels_h{horizon}_t{threshold}.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate multi-dimension forward-return labels")
    parser.add_argument("--horizon", type=int, default=12,
                        help="Forward candles to look ahead (default: 12)")
    parser.add_argument("--threshold", type=float, default=0.003,
                        help="Return threshold for Up/Down (default: 0.003 = 0.3%%)")
    parser.add_argument("--data_dir", type=str, default="data/raw",
                        help="Input directory containing symbol folders (default: data/raw)")
    parser.add_argument("--out_dir", type=str, default="data",
                        help="Output directory for label CSV (default: data)")
    args = parser.parse_args()

    data_dir = (PROJECT_ROOT / args.data_dir).resolve()
    out_dir = (PROJECT_ROOT / args.out_dir).resolve()

    # Discover symbols
    symbols = sorted([
        d.name for d in data_dir.iterdir()
        if d.is_dir() and (d / "1h.parquet").exists()
    ])

    if not symbols:
        print(f"ERROR: No symbols found in {data_dir}")
        sys.exit(1)

    print("=" * 60)
    print("  Multi-Dimension Label Generator")
    print(f"  Symbols    : {len(symbols)} ({', '.join(symbols)})")
    print(f"  Horizon    : {args.horizon} candles ({args.horizon}h)")
    print(f"  Threshold  : {args.threshold} ({args.threshold * 100:.1f}%)")
    print(f"  Classes    : 2=Up | 1=Neutral | 0=Down")
    print("=" * 60 + "\n")

    all_dfs: list[pd.DataFrame] = []

    for symbol in symbols:
        fp = data_dir / symbol / "1h.parquet"
        df = pd.read_parquet(fp)

        # Resolve close column (capitalized or lowercase)
        close_col = "Close" if "Close" in df.columns else "close"
        close = df[close_col]

        # Vectorized forward return
        future_return = (close.shift(-args.horizon) - close) / close

        # Classification: 0=Down, 1=Neutral, 2=Up
        label = pd.Series(1, index=df.index, dtype=int)
        label[future_return > args.threshold] = 2
        label[future_return < -args.threshold] = 0

        # Build label DataFrame
        ldf = pd.DataFrame({
            "symbol": symbol,
            "timestamp": df.index,
            "forward_return": future_return,
            "label": label,
        })

        # Drop tail NaN from shift
        ldf = ldf.dropna(subset=["forward_return"])

        print(f"  {symbol:>8s}: {len(ldf):>6,} samples")
        all_dfs.append(ldf)

    if not all_dfs:
        print("ERROR: No labels generated.")
        sys.exit(1)

    # Merge and sort chronologically
    merged = pd.concat(all_dfs, ignore_index=True)
    merged = merged.sort_values("timestamp").reset_index(drop=True)

    # Save with dynamic filename
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"labels_h{args.horizon}_t{args.threshold}.csv"
    out_path = out_dir / fname
    merged.to_csv(out_path, index=False)

    # ----- Distribution report -----
    total = len(merged)
    counts = merged["label"].value_counts().sort_index()

    label_names = {0: "Down    (0)", 1: "Neutral (1)", 2: "Up      (2)"}

    print(f"\n{'=' * 60}")
    print(f"  Label Distribution  [h={args.horizon}, t={args.threshold}]")
    print(f"  Total: {total:,} samples across {len(symbols)} symbols")
    print(f"{'=' * 60}")

    for lv in [0, 1, 2]:
        c = counts.get(lv, 0)
        pct = c / total * 100
        bar = "#" * int(pct / 2)
        print(f"  {label_names[lv]}:  {c:>7,}  ({pct:5.1f}%)  {bar}")

    # Per-symbol breakdown
    print(f"\n  Per-Symbol Breakdown:")
    for symbol in symbols:
        sym = merged[merged["symbol"] == symbol]
        n = len(sym)
        d = (sym["label"] == 0).sum()
        ne = (sym["label"] == 1).sum()
        u = (sym["label"] == 2).sum()
        print(f"    {symbol:>8s}: {n:>6,}  (D:{d:>5}  N:{ne:>5}  U:{u:>5})")

    # Forward return stats
    fwd = merged["forward_return"]
    print(f"\n  Forward Return Stats:")
    print(f"    mean={fwd.mean():+.6f}  std={fwd.std():.6f}")
    print(f"    min ={fwd.min():+.6f}  max={fwd.max():+.6f}")

    print(f"\n  Saved -> {out_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
