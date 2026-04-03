"""
Script 02c: Build SQLite Image Cache
=====================================

Packs all pre-rendered PNG images into SQLite databases (one per timeframe)
to eliminate NTFS small-file I/O bottleneck during training.

Each DB contains a single table:
    CREATE TABLE images (key TEXT PRIMARY KEY, data BLOB)
    -- key = "{symbol}_{tf}_{unix_ts}"  (PNG stem)
    -- data = raw PNG bytes

Usage:
    python scripts/02c_build_image_cache.py
    python scripts/02c_build_image_cache.py --force   # Rebuild even if .db exists

Output:
    data/cache/1d.db
    data/cache/4h.db
    data/cache/1h.db
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

IMAGE_DIR = PROJECT_ROOT / "data" / "images"
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
TIMEFRAMES = ["1d", "4h", "1h"]
BATCH_SIZE = 10_000  # Commit every N inserts


def build_cache(tf: str, force: bool = False) -> None:
    """Pack all PNGs for one timeframe into a SQLite database."""
    tf_dir = IMAGE_DIR / tf
    db_path = CACHE_DIR / f"{tf}.db"

    if db_path.exists() and not force:
        print(f"  [SKIP] {db_path} already exists (use --force to rebuild)")
        return

    if not tf_dir.exists():
        print(f"  [SKIP] {tf_dir} does not exist")
        return

    png_files = sorted(tf_dir.glob("*.png"))
    if not png_files:
        print(f"  [SKIP] {tf_dir} has no PNG files")
        return

    # Remove old DB if rebuilding
    if db_path.exists():
        db_path.unlink()

    print(f"  [{tf}] Packing {len(png_files):,} PNGs -> {db_path}")
    t0 = time.perf_counter()

    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("CREATE TABLE images (key TEXT PRIMARY KEY, data BLOB)")

    batch: list[tuple[str, bytes]] = []
    for i, png_path in enumerate(png_files):
        key = png_path.stem  # e.g. "BTCUSD_1h_1500336000"
        data = png_path.read_bytes()
        batch.append((key, data))

        if len(batch) >= BATCH_SIZE:
            conn.executemany("INSERT INTO images VALUES (?, ?)", batch)
            conn.commit()
            batch.clear()
            print(f"    ... {i + 1:,} / {len(png_files):,}", end="\r")

    # Final batch
    if batch:
        conn.executemany("INSERT INTO images VALUES (?, ?)", batch)
        conn.commit()

    # Verify count
    count = conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]
    conn.close()

    elapsed = time.perf_counter() - t0
    size_mb = db_path.stat().st_size / (1024 * 1024)
    rate = count / elapsed if elapsed > 0 else 0

    print(f"  [{tf}] Done: {count:,} rows, {size_mb:.1f} MB, "
          f"{elapsed:.1f}s ({rate:.0f} img/s)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pack PNG images into SQLite cache for fast training I/O")
    parser.add_argument("--force", action="store_true",
                        help="Rebuild cache even if .db files exist")
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  SQLite Image Cache Builder")
    print(f"  Source : {IMAGE_DIR}")
    print(f"  Target : {CACHE_DIR}")
    print("=" * 60 + "\n")

    t_total = time.perf_counter()

    for tf in TIMEFRAMES:
        build_cache(tf, force=args.force)

    elapsed = time.perf_counter() - t_total
    print(f"\n  Total time: {elapsed:.1f}s ({elapsed / 60:.1f} min)")

    # Summary
    print(f"\n  Cache files:")
    for tf in TIMEFRAMES:
        db_path = CACHE_DIR / f"{tf}.db"
        if db_path.exists():
            size_mb = db_path.stat().st_size / (1024 * 1024)
            conn = sqlite3.connect(str(db_path))
            count = conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]
            conn.close()
            print(f"    {db_path.name:8s} : {count:>8,} rows, {size_mb:>8.1f} MB")
    print("=" * 60)


if __name__ == "__main__":
    main()
