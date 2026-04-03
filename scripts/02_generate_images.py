"""
Script 02: Generate Chart Images with Volume + MA Overlay (Multi-Symbol, Multiprocess)
=======================================================================================

Renders candlestick charts with volume bars and MA20/MA60 overlay lines.
MA values are pre-computed on full history before windowing (no NaN artefacts).
Uses multiprocessing for industrial-scale throughput.

Naming convention: {symbol}_{tf}_{unix_ts}.png

Usage:
    python scripts/02_generate_images.py              # Full run
    python scripts/02_generate_images.py --debug       # First 100 samples/symbol
    python scripts/02_generate_images.py --workers 4   # Force 4 workers

Output:
    data/images/1d/{symbol}_1d_{unix_ts}.png
    data/images/4h/{symbol}_4h_{unix_ts}.png
    data/images/1h/{symbol}_1h_{unix_ts}.png
"""

from __future__ import annotations

import argparse
import gc
import shutil
import sys
import time
from multiprocessing import Pool, cpu_count
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tqdm import tqdm

from src.data.alignment import TimeframeAligner
from src.data.fetcher import USStockFetcher
from src.rendering.candle_renderer import CandleRenderer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

IMAGE_DIR = PROJECT_ROOT / "data" / "images"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
TIMEFRAMES = ["1d", "4h", "1h"]
ANCHOR_TF = "1h"
LOOKBACK = 60
DEBUG_LIMIT = 100
MA_PERIODS = [20, 60]


# ---------------------------------------------------------------------------
# Multiprocessing worker
# ---------------------------------------------------------------------------

_renderer: CandleRenderer | None = None


def _init_worker() -> None:
    """Initialize renderer with volume + MA overlay in each worker process."""
    global _renderer
    import matplotlib
    matplotlib.use("Agg")
    _renderer = CandleRenderer(volume=True, ma_periods=MA_PERIODS)


def _render_one(args: tuple) -> None:
    """Render a single candlestick chart image (called in worker process)."""
    window_df, filepath_str = args
    _renderer.render_to_file(window_df, Path(filepath_str))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate chart images with volume + MA overlay")
    parser.add_argument("--debug", action="store_true",
                        help=f"Limit to {DEBUG_LIMIT} samples per symbol")
    parser.add_argument("--workers", type=int, default=None,
                        help="Number of worker processes (default: cpu_count - 1)")
    parser.add_argument("--symbols", type=str, default=None,
                        help="Comma-separated symbols to process (default: all)")
    args = parser.parse_args()

    num_workers = args.workers or max(1, cpu_count() - 1)

    # ----- Discover symbols -----
    all_symbols = sorted([
        d.name for d in RAW_DIR.iterdir()
        if d.is_dir() and (d / "1h.parquet").exists()
    ])
    if args.symbols:
        requested = set(s.strip() for s in args.symbols.split(","))
        symbols = [s for s in all_symbols if s in requested]
    else:
        symbols = all_symbols

    if not symbols:
        print(f"ERROR: No symbol data found in {RAW_DIR}")
        sys.exit(1)

    # ----- Clean old images (only for symbols being processed) -----
    for tf in TIMEFRAMES:
        tf_dir = IMAGE_DIR / tf
        tf_dir.mkdir(parents=True, exist_ok=True)
        for sym in symbols:
            removed = 0
            for f in tf_dir.glob(f"{sym}_{tf}_*.png"):
                f.unlink()
                removed += 1
            if removed:
                tqdm.write(f"  [CLEAN] {sym}/{tf}: removed {removed:,} old images")
    print()

    # ----- Banner -----
    print("=" * 60)
    print("  Pure Price-Action Renderer")
    print(f"  Symbols    : {len(symbols)} ({', '.join(symbols)})")
    print(f"  Timeframes : {TIMEFRAMES}")
    print(f"  Lookback   : {LOOKBACK} candles")
    print(f"  Workers    : {num_workers}")
    print(f"  Debug      : {args.debug}")
    print(f"  Volume     : ON")
    print(f"  MA overlay : {MA_PERIODS}")
    print("=" * 60 + "\n")

    total_rendered = 0
    skipped_symbols: list[str] = []
    t0 = time.perf_counter()

    pool = Pool(processes=num_workers, initializer=_init_worker)

    try:
        for symbol in symbols:
            data_dir = RAW_DIR / symbol

            # Load parquet files for all timeframes
            data: dict = {}
            skip = False
            for tf in TIMEFRAMES:
                fp = data_dir / f"{tf}.parquet"
                if not fp.exists():
                    tqdm.write(f"  [SKIP] {symbol}: missing {tf}.parquet")
                    skipped_symbols.append(symbol)
                    skip = True
                    break
                df = USStockFetcher.load_from_parquet(fp)
                # Pre-compute MA on FULL history so windowed slices carry valid values
                close_col = "Close" if "Close" in df.columns else "close"
                for p in MA_PERIODS:
                    df[f"MA{p}"] = df[close_col].rolling(p).mean()
                data[tf] = df
            if skip:
                continue

            # Build alignment index
            aligner = TimeframeAligner(data, anchor_tf=ANCHOR_TF, lookback=LOOKBACK)
            index = aligner.build_index()

            if len(index) == 0:
                tqdm.write(f"  [SKIP] {symbol}: no valid aligned samples")
                skipped_symbols.append(symbol)
                continue

            if args.debug:
                index = index.head(DEBUG_LIMIT)

            # Collect render tasks for this symbol
            tasks: list[tuple] = []
            for _, row in index.iterrows():
                anchor_ts = row["anchor_ts"]
                unix_ts = int(anchor_ts.timestamp())
                sample = aligner.get_sample(row)
                for tf in TIMEFRAMES:
                    window = sample[tf]
                    filepath = str(IMAGE_DIR / tf / f"{symbol}_{tf}_{unix_ts}.png")
                    tasks.append((window, filepath))

            # Parallel render with progress bar
            desc = f"{symbol:>8s} [{len(tasks):>6,} imgs]"
            for _ in tqdm(
                pool.imap_unordered(_render_one, tasks, chunksize=16),
                total=len(tasks),
                desc=desc,
                unit="img",
            ):
                pass

            total_rendered += len(tasks)

            # Free memory before next symbol
            del tasks, aligner, data, index
            gc.collect()

    finally:
        pool.close()
        pool.join()

    # ----- Summary -----
    elapsed = time.perf_counter() - t0
    rate = total_rendered / elapsed if elapsed > 0 else 0

    print(f"\n{'=' * 60}")
    print(f"  Rendering complete!")
    print(f"  Total images : {total_rendered:,}")
    print(f"  Elapsed      : {elapsed:.1f}s ({elapsed / 60:.1f} min)")
    print(f"  Rate         : {rate:.1f} img/s")
    if skipped_symbols:
        print(f"  Skipped      : {skipped_symbols}")
    print(f"  Output       :")
    for tf in TIMEFRAMES:
        tf_dir = IMAGE_DIR / tf
        n = len(list(tf_dir.glob("*.png"))) if tf_dir.exists() else 0
        print(f"    {tf_dir}  ({n:,} files)")
    print("=" * 60)


if __name__ == "__main__":
    main()
