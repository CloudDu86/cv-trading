"""
Script 05: Dump Model Predictions on Test Set
===============================================

Loads a trained model checkpoint, runs inference on the chronological test
split, and saves per-sample softmax probabilities alongside metadata
(symbol, timestamp, forward_return, true label).

Usage:
    python scripts/05_dump_predictions.py \
        --model outputs/models/fusion_mtf_20260403_015023.pt \
        --label_file data/labels_h12_t0.005.csv

Output:
    outputs/predictions/pred_{model_timestamp}.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.mtf_dataset import MTFDataset
from src.dataset.splitter import ChronologicalSplitter
from src.model.fusion import MultiTimeframeFusionNet


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export test-set predictions with softmax probabilities")
    parser.add_argument("--model", type=str, required=True,
                        help="Path to model checkpoint (.pt)")
    parser.add_argument("--label_file", type=str, required=True,
                        help="Path to label CSV (must contain forward_return)")
    args = parser.parse_args()

    # --- Config ---
    config_path = PROJECT_ROOT / "config" / "default.yaml"
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # --- Device ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # --- Load labels ---
    labels_path = PROJECT_ROOT / args.label_file
    if not labels_path.exists():
        print(f"ERROR: Label file not found: {labels_path}")
        sys.exit(1)

    labels_df = pd.read_csv(labels_path)
    labels_df["timestamp"] = pd.to_datetime(labels_df["timestamp"], utc=True)
    labels_df = labels_df.sort_values("timestamp").reset_index(drop=True)
    print(f"Labels: {labels_path.name} ({len(labels_df):,} total)")

    # --- Chronological split (same as training) ---
    splitter = ChronologicalSplitter(
        train_ratio=cfg["dataset"]["train_ratio"],
        val_ratio=cfg["dataset"]["val_ratio"],
        test_ratio=cfg["dataset"]["test_ratio"],
        gap_rows=cfg["dataset"]["gap_candles"],
    )
    _, _, test_df = splitter.split(labels_df)
    print(f"Test split: {len(test_df):,} samples")

    # --- Dataset ---
    image_dirs = {
        "1d": PROJECT_ROOT / "data" / "images" / "1d",
        "4h": PROJECT_ROOT / "data" / "images" / "4h",
        "1h": PROJECT_ROOT / "data" / "images" / "1h",
    }
    norm = cfg["normalization"]
    test_ds = MTFDataset(test_df, image_dirs, norm["mean"], norm["std"])
    print(f"Test dataset: {len(test_ds):,} samples (after image filtering)")

    # --- Model ---
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    if not model_path.exists():
        print(f"ERROR: Model file not found: {model_path}")
        sys.exit(1)

    model = MultiTimeframeFusionNet(
        num_classes=cfg["model"]["num_classes"],
        dropout_fc1=cfg["model"]["dropout_fc1"],
        dropout_fc2=cfg["model"]["dropout_fc2"],
    )
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    print(f"Model loaded: {model_path.name}")

    # --- Inference ---
    bs = cfg["training"]["batch_size"]
    nw = cfg["dataset"].get("num_workers", 4)
    loader = DataLoader(
        test_ds, batch_size=bs, shuffle=False,
        pin_memory=True, num_workers=nw, persistent_workers=nw > 0,
    )

    all_probs: list[list[float]] = []
    all_preds: list[int] = []

    print(f"\nRunning inference on {len(test_ds):,} samples...")
    with torch.no_grad():
        for img_1d, img_4h, img_1h, labels in tqdm(loader, desc="  Inference",
                                                      unit="batch", leave=True):
            img_1d = img_1d.to(device)
            img_4h = img_4h.to(device)
            img_1h = img_1h.to(device)

            logits = model(img_1d, img_4h, img_1h)
            probs = F.softmax(logits, dim=1).cpu()

            all_probs.extend(probs.tolist())
            all_preds.extend(logits.argmax(1).cpu().tolist())

    # --- Build output DataFrame ---
    # test_ds.labels_df is the filtered version (idx-aligned with predictions)
    meta = test_ds.labels_df[["symbol", "timestamp", "forward_return", "label"]].copy()
    meta["pred_class"] = all_preds
    meta["prob_down"] = [p[0] for p in all_probs]
    meta["prob_neutral"] = [p[1] for p in all_probs]
    meta["prob_up"] = [p[2] for p in all_probs]

    # --- Save ---
    out_dir = PROJECT_ROOT / "outputs" / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Extract timestamp from model filename (e.g. fusion_mtf_20260403_015023.pt)
    model_stem = model_path.stem
    parts = model_stem.split("_")
    if len(parts) >= 4:
        model_ts = "_".join(parts[-2:])  # "20260403_015023"
    else:
        model_ts = model_stem

    out_path = out_dir / f"pred_{model_ts}.csv"
    meta.to_csv(out_path, index=False)

    # --- Summary ---
    print(f"\n{'='*60}")
    print(f"  Predictions saved: {out_path}")
    print(f"  Rows: {len(meta):,}")
    print(f"  Prob sanity check (mean sum): "
          f"{meta[['prob_down','prob_neutral','prob_up']].sum(axis=1).mean():.6f}")

    # Quick accuracy check
    correct = (meta["pred_class"] == meta["label"]).sum()
    acc = correct / len(meta)
    print(f"  Accuracy: {acc:.4f} ({correct:,}/{len(meta):,})")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
