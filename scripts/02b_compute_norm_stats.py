"""
Script 02b: Compute Image Normalization Statistics
====================================================

Scans rendered candlestick chart images and computes per-channel (R, G, B)
mean and std for use as normalization parameters in the training pipeline.

These stats replace ImageNet defaults (which are wrong for black-bg K-line charts).

Usage:
    python scripts/02b_compute_norm_stats.py

Output:
    Prints mean=[R, G, B] and std=[R, G, B] to console.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

IMAGE_DIR = PROJECT_ROOT / "data" / "images" / "1h"
MAX_SAMPLES = 5000  # Random sample cap (0 = use all)
SEED = 42


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # Gather all PNG files
    all_files = sorted(IMAGE_DIR.glob("*.png"))
    if not all_files:
        print(f"ERROR: No PNG files found in {IMAGE_DIR}")
        sys.exit(1)

    print(f"Found {len(all_files):,} images in {IMAGE_DIR}")

    # Sample if needed
    if MAX_SAMPLES > 0 and len(all_files) > MAX_SAMPLES:
        rng = np.random.default_rng(SEED)
        indices = rng.choice(len(all_files), size=MAX_SAMPLES, replace=False)
        files = [all_files[i] for i in sorted(indices)]
        print(f"Randomly sampled {len(files):,} images (seed={SEED})")
    else:
        files = all_files

    # Welford's online algorithm for numerically stable mean/variance
    # across all pixels in all images, per channel.
    n = 0  # Total pixel count
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)

    for fp in tqdm(files, desc="Computing stats"):
        img = Image.open(fp).convert("RGB")
        arr = np.array(img, dtype=np.float64) / 255.0  # [H, W, 3] in [0, 1]

        pixels = arr.reshape(-1, 3)  # [H*W, 3]
        n += pixels.shape[0]
        channel_sum += pixels.sum(axis=0)
        channel_sq_sum += (pixels ** 2).sum(axis=0)

    mean = channel_sum / n
    std = np.sqrt(channel_sq_sum / n - mean ** 2)

    # Print results
    print(f"\n{'='*60}")
    print(f"  Normalization Statistics (computed over {len(files):,} images)")
    print(f"  Total pixels: {n:,}")
    print(f"{'='*60}")
    print(f"  mean = [{mean[0]:.6f}, {mean[1]:.6f}, {mean[2]:.6f}]")
    print(f"  std  = [{std[0]:.6f}, {std[1]:.6f}, {std[2]:.6f}]")
    print(f"{'='*60}")
    print()
    print("  Copy these into config/default.yaml under normalization:")
    print()
    print("  normalization:")
    print(f"    mean: [{mean[0]:.6f}, {mean[1]:.6f}, {mean[2]:.6f}]")
    print(f"    std:  [{std[0]:.6f}, {std[1]:.6f}, {std[2]:.6f}]")
    print()

    # Sanity checks
    print("  Sanity checks:")
    print(f"    Mean range [0,1]: {all(0 <= m <= 1 for m in mean)}")
    print(f"    Std > 0:          {all(s > 0 for s in std)}")
    print(f"    Mostly dark:      mean < 0.15 = {all(m < 0.15 for m in mean)}")
    print(f"      (expected for black-background charts)")


if __name__ == "__main__":
    main()
