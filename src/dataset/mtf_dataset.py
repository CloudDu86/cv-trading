"""
Multi-Timeframe PyTorch Dataset (Multi-Symbol)
================================================

Loads pre-rendered candlestick chart PNG images for 3 timeframes
(1d, 4h, 1h) across multiple symbols and returns normalised tensors
paired with integer labels.

Supports two backends:
  1. SQLite cache (data/cache/{tf}.db) — fast, single-file sequential reads
  2. Individual PNG files (data/images/{tf}/) — fallback

Label encoding: 0 = Down, 1 = Neutral, 2 = Up (used directly as class indices).

Image filename convention: {symbol}_{tf}_{unix_ts}.png
Returns (img_1d, img_4h, img_1h, label) per sample.
"""

from __future__ import annotations

import io
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class MTFDataset(Dataset):
    """PyTorch Dataset for multi-symbol, multi-timeframe candlestick images.

    Parameters
    ----------
    labels_df : pd.DataFrame
        Must contain columns 'symbol', 'timestamp', and 'label'.
        Labels are integers: 0 (Down), 1 (Neutral), 2 (Up).
    image_dirs : dict[str, Path]
        Mapping of timeframe → directory, e.g.
        {"1d": Path("data/images/1d"), "4h": ..., "1h": ...}.
    mean : list[float]
        Per-channel mean for normalisation (R, G, B).
    std : list[float]
        Per-channel std for normalisation (R, G, B).
    """

    NUM_CLASSES = 3
    TF_ORDER = ["1d", "4h", "1h"]

    def __init__(
        self,
        labels_df: pd.DataFrame,
        image_dirs: dict[str, Path],
        mean: list[float],
        std: list[float],
        augment: bool = False,
        cache_dir: Path | None = None,
    ) -> None:
        self.labels_df = labels_df.reset_index(drop=True)
        self.image_dirs = {tf: Path(d) for tf, d in image_dirs.items()}

        # --- SQLite cache detection ---
        # Auto-detect if cache_dir not explicitly provided
        if cache_dir is None:
            default_cache = Path(image_dirs[self.TF_ORDER[0]]).parent.parent / "cache"
            if default_cache.exists():
                cache_dir = default_cache

        self.use_cache = False
        self.cache_paths: dict[str, str] = {}
        if cache_dir is not None:
            cache_dir = Path(cache_dir)
            all_exist = all((cache_dir / f"{tf}.db").exists() for tf in self.TF_ORDER)
            if all_exist:
                self.use_cache = True
                self.cache_paths = {
                    tf: str(cache_dir / f"{tf}.db") for tf in self.TF_ORDER
                }
                print(f"  [MTFDataset] Using SQLite cache from {cache_dir}")

        # Lazy per-worker SQLite connections (cannot pickle across processes)
        self._db_conns: dict[str, sqlite3.Connection] = {}

        xforms = [transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)]
        if augment:
            xforms.append(transforms.RandomErasing(p=0.3, scale=(0.02, 0.2), value="random"))
        self.transform = transforms.Compose(xforms)

        # Determine timestamp column name (support both 'timestamp' and 'anchor_ts')
        if "timestamp" in self.labels_df.columns:
            ts_col = "timestamp"
        elif "anchor_ts" in self.labels_df.columns:
            ts_col = "anchor_ts"
        else:
            raise ValueError("labels_df must contain 'timestamp' or 'anchor_ts' column")

        # Pre-compute unix timestamps for filename lookup
        self.unix_ts = self.labels_df[ts_col].apply(
            lambda t: int(pd.Timestamp(t).timestamp())
        ).values

        # Pre-compute symbols
        if "symbol" in self.labels_df.columns:
            self.symbols = self.labels_df["symbol"].values
        else:
            self.symbols = None

        # Filter to samples where all 3 timeframe images exist.
        if self.use_cache:
            available_per_tf = self._scan_available_from_cache()
        else:
            available_per_tf = self._scan_available_from_files()

        # Intersection: sample must have images in ALL 3 TFs
        available = available_per_tf[0]
        for s in available_per_tf[1:]:
            available &= s

        # Build boolean mask via set lookup
        valid_mask = np.array([
            (self.symbols[i] if self.symbols is not None else "",
             self.unix_ts[i]) in available
            for i in range(len(self.labels_df))
        ])

        n_before = len(self.labels_df)
        self.labels_df = self.labels_df[valid_mask].reset_index(drop=True)
        self.unix_ts = self.unix_ts[valid_mask]
        if self.symbols is not None:
            self.symbols = self.symbols[valid_mask]
        n_after = len(self.labels_df)
        if n_after < n_before:
            print(f"  [MTFDataset] Filtered {n_before:,} -> {n_after:,} "
                  f"({n_before - n_after:,} missing images dropped)")

    def _scan_available_from_files(self) -> list[set[tuple[str, int]]]:
        """Scan image directories for available (symbol, unix_ts) pairs."""
        available_per_tf: list[set[tuple[str, int]]] = []
        for tf in self.TF_ORDER:
            tf_set: set[tuple[str, int]] = set()
            tf_dir = self.image_dirs[tf]
            if tf_dir.exists():
                for f in tf_dir.iterdir():
                    if f.suffix == ".png":
                        parts = f.stem.rsplit("_", 2)
                        if len(parts) == 3:
                            tf_set.add((parts[0], int(parts[2])))
            available_per_tf.append(tf_set)
        return available_per_tf

    def _scan_available_from_cache(self) -> list[set[tuple[str, int]]]:
        """Query SQLite caches for available (symbol, unix_ts) pairs."""
        available_per_tf: list[set[tuple[str, int]]] = []
        for tf in self.TF_ORDER:
            tf_set: set[tuple[str, int]] = set()
            conn = sqlite3.connect(self.cache_paths[tf])
            for (key,) in conn.execute("SELECT key FROM images"):
                parts = key.rsplit("_", 2)
                if len(parts) == 3:
                    tf_set.add((parts[0], int(parts[2])))
            conn.close()
            available_per_tf.append(tf_set)
        return available_per_tf

    def _get_conn(self, tf: str) -> sqlite3.Connection:
        """Get or create a SQLite connection for this worker process."""
        if tf not in self._db_conns:
            self._db_conns[tf] = sqlite3.connect(
                self.cache_paths[tf], check_same_thread=False
            )
        return self._db_conns[tf]

    def __len__(self) -> int:
        return len(self.labels_df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Returns (img_1d, img_4h, img_1h, class_index)."""
        unix = self.unix_ts[idx]
        class_idx = int(self.labels_df.loc[idx, "label"])

        # Build key / filename
        if self.symbols is not None:
            symbol = self.symbols[idx]
            key_fn = lambda tf: f"{symbol}_{tf}_{unix}"
        else:
            key_fn = lambda tf: f"{tf}_{unix}"

        tensors = []
        for tf in self.TF_ORDER:
            key = key_fn(tf)
            if self.use_cache:
                conn = self._get_conn(tf)
                row = conn.execute(
                    "SELECT data FROM images WHERE key=?", (key,)
                ).fetchone()
                img = Image.open(io.BytesIO(row[0])).convert("RGB")
            else:
                img_path = self.image_dirs[tf] / f"{key}.png"
                img = Image.open(img_path).convert("RGB")
            tensors.append(self.transform(img))

        return tensors[0], tensors[1], tensors[2], class_idx

    def get_class_weights(self) -> torch.Tensor:
        """Compute inverse-frequency class weights: w[i] = N / (3 * N_i)."""
        labels = self.labels_df["label"].values
        total = len(labels)
        weights = []
        for c in range(self.NUM_CLASSES):
            count = (labels == c).sum()
            w = total / (self.NUM_CLASSES * count) if count > 0 else 1.0
            weights.append(w)
        return torch.tensor(weights, dtype=torch.float32)
