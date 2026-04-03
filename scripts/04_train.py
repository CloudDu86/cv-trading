"""
Script 04: Train Multi-Timeframe Fusion Model
===============================================

Trains a 3-branch CNN fusion network on 1d/4h/1h candlestick chart images.
Uses inverse-frequency class weights and Macro F1 as primary metric to
prevent shortcut learning on imbalanced datasets.

Usage:
    python scripts/04_train.py --label_file data/labels/labels_h12_t0.003.csv
    python scripts/04_train.py --overfit_test --label_file data/labels/labels_h12_t0.003.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
import yaml
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.mtf_dataset import MTFDataset
from src.dataset.splitter import ChronologicalSplitter
from src.model.fusion import MultiTimeframeFusionNet
from src.training.trainer import Trainer

CLASS_NAMES = ["Down (0)", "Neutral (1)", "Up (2)"]


def _setup_device() -> torch.device:
    """Detect and configure compute device with full diagnostics."""
    print("=" * 60)
    print("  GPU Diagnostics")
    print("=" * 60)
    print(f"  PyTorch version : {torch.__version__}")
    print(f"  CUDA available  : {torch.cuda.is_available()}")
    print(f"  CUDA version    : {torch.version.cuda}")

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            cap = torch.cuda.get_device_capability(i)
            props = torch.cuda.get_device_properties(i)
            mem = getattr(props, "total_memory", getattr(props, "total_mem", 0)) / 1024**3
            print(f"  GPU {i}: {name} (sm_{cap[0]}{cap[1]}, {mem:.1f} GB)")

        try:
            torch.zeros(1, device="cuda")
            device = torch.device("cuda")
            torch.backends.cudnn.benchmark = True
            print(f"  Status: GPU ACTIVE (cuDNN benchmark ON)")
        except RuntimeError as e:
            print(f"  WARNING: CUDA kernel incompatible — {e}")
            print(f"  Status: Falling back to CPU")
            device = torch.device("cpu")
    else:
        print(f"  WARNING: No CUDA device found")
        print(f"  Status: Using CPU")
        device = torch.device("cpu")

    print("=" * 60)
    print(f"  Device: {device}")
    print("=" * 60 + "\n")
    return device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--overfit_test", action="store_true",
                        help="10-sample overfit sanity check (100 epochs, no val)")
    parser.add_argument("--label_file", type=str,
                        default="data/labels/labels_h12_t0.003.csv",
                        help="Path to label CSV (default: data/labels/labels_h12_t0.003.csv)")
    parser.add_argument("--symbols", type=str, default=None,
                        help="Comma-separated symbols to train on (default: all)")
    args = parser.parse_args()

    # --- Device ---
    device = _setup_device()

    # --- Load config ---
    config_path = PROJECT_ROOT / "config" / "default.yaml"
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # --- Load labels ---
    labels_path = PROJECT_ROOT / args.label_file
    if not labels_path.exists():
        print(f"ERROR: Label file not found: {labels_path}")
        sys.exit(1)

    labels_df = pd.read_csv(labels_path)
    labels_df["timestamp"] = pd.to_datetime(labels_df["timestamp"], utc=True)
    labels_df = labels_df.sort_values("timestamp").reset_index(drop=True)

    # Filter to requested symbols
    if args.symbols:
        requested = set(s.strip() for s in args.symbols.split(","))
        labels_df = labels_df[labels_df["symbol"].isin(requested)].reset_index(drop=True)

    n_symbols = labels_df["symbol"].nunique()
    print(f"Labels  : {labels_path.name}")
    print(f"Samples : {len(labels_df):,} across {n_symbols} symbols")

    # Class distribution
    counts = labels_df["label"].value_counts().sort_index()
    for lv, name in enumerate(CLASS_NAMES):
        c = counts.get(lv, 0)
        pct = c / len(labels_df) * 100
        print(f"  {name}: {c:>7,} ({pct:5.1f}%)")

    # --- Image dirs ---
    image_dirs = {
        "1d": PROJECT_ROOT / "data" / "images" / "1d",
        "4h": PROJECT_ROOT / "data" / "images" / "4h",
        "1h": PROJECT_ROOT / "data" / "images" / "1h",
    }

    norm = cfg["normalization"]

    if args.overfit_test:
        _run_overfit_test(labels_df, image_dirs, norm, device, cfg)
    else:
        _run_normal_training(labels_df, image_dirs, norm, device, cfg, labels_path)


def _run_overfit_test(labels_df, image_dirs, norm, device, cfg):
    """Train on 10 samples for 100 epochs — loss must -> 0, F1 must -> 1."""
    print("\n" + "=" * 60)
    print("  OVERFIT TEST: 10 samples, 100 epochs, no validation")
    print("=" * 60 + "\n")

    # Build full dataset (filters to image-matched samples), then take first 10
    full_ds = MTFDataset(
        labels_df=labels_df,
        image_dirs=image_dirs,
        mean=norm["mean"],
        std=norm["std"],
    )

    if len(full_ds) == 0:
        print("ERROR: No samples with matching images found.")
        sys.exit(1)

    subset_indices = list(range(min(10, len(full_ds))))
    dataset = torch.utils.data.Subset(full_ds, subset_indices)

    loader = DataLoader(dataset, batch_size=len(subset_indices), shuffle=True, num_workers=0)

    model = MultiTimeframeFusionNet(
        num_classes=cfg["model"]["num_classes"],
        dropout_fc1=0.0,
        dropout_fc2=0.0,
    )

    trainer = Trainer(
        model=model,
        train_loader=loader,
        val_loader=None,
        device=device,
        lr=cfg["training"]["learning_rate"],
        weight_decay=0.0,
        class_weights=None,
        grad_clip=cfg["training"]["grad_clip_norm"],
        patience=0,
    )

    result = trainer.fit(epochs=100)

    print(f"\n{'='*60}")
    print("  Overfit test completed.")
    print("  Check: train_loss -> 0, train_acc -> 1.0, train_f1 -> 1.0")
    print(f"{'='*60}")


def _run_normal_training(labels_df, image_dirs, norm, device, cfg, labels_path):
    """Standard train/val/test split training with Macro F1 checkpoint."""
    # --- Split ---
    splitter = ChronologicalSplitter(
        train_ratio=cfg["dataset"]["train_ratio"],
        val_ratio=cfg["dataset"]["val_ratio"],
        test_ratio=cfg["dataset"]["test_ratio"],
        gap_rows=cfg["dataset"]["gap_candles"],
    )
    train_df, val_df, test_df = splitter.split(labels_df)

    print(f"\nSplit: train={len(train_df):,}  val={len(val_df):,}  test={len(test_df):,}")
    print(f"Gap: {cfg['dataset']['gap_candles']} rows discarded between each segment")

    # --- Datasets (augment training set only, controlled by config) ---
    augment = cfg["training"].get("augment", False)
    train_ds = MTFDataset(train_df, image_dirs, norm["mean"], norm["std"], augment=augment)
    val_ds = MTFDataset(val_df, image_dirs, norm["mean"], norm["std"])
    test_ds = MTFDataset(test_df, image_dirs, norm["mean"], norm["std"])

    # --- Inverse-frequency class weights ---
    use_cw = cfg["training"].get("use_class_weights", True)
    if use_cw:
        class_weights = train_ds.get_class_weights()
        print(f"\nClass weights (inverse frequency):")
        for i, name in enumerate(CLASS_NAMES):
            print(f"  {name}: {class_weights[i]:.4f}")
    else:
        class_weights = None
        print("\nClass weights: disabled (uniform)")

    # --- DataLoaders ---
    bs = cfg["training"]["batch_size"]
    nw = cfg["dataset"].get("num_workers", 8)
    loader_kw = dict(pin_memory=True, num_workers=nw, persistent_workers=nw > 0)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, **loader_kw)

    # --- Model ---
    model = MultiTimeframeFusionNet(
        num_classes=cfg["model"]["num_classes"],
        dropout_fc1=cfg["model"]["dropout_fc1"],
        dropout_fc2=cfg["model"]["dropout_fc2"],
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"\nModel: {total:,} params total, {trainable:,} trainable")

    # --- Trainer ---
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
        class_weights=class_weights,
        grad_clip=cfg["training"]["grad_clip_norm"],
        patience=cfg["training"]["early_stopping_patience"],
        scheduler_type=cfg["training"]["scheduler"],
        scheduler_T0=cfg["training"]["scheduler_T0"],
        scheduler_Tmult=cfg["training"]["scheduler_Tmult"],
        epochs=cfg["training"]["epochs"],
        label_smoothing=cfg["training"]["label_smoothing"],
    )

    # --- Train ---
    print(f"\nTraining for up to {cfg['training']['epochs']} epochs...\n")
    result = trainer.fit(epochs=cfg["training"]["epochs"])

    print(f"\n{'='*60}")
    print(f"  Training complete!")
    print(f"  Best val Macro F1 : {result['best_val_f1']:.4f}")
    print(f"  Best val accuracy : {result['best_val_acc']:.3f}")
    print(f"  Best val loss     : {result['best_val_loss']:.4f}")
    print(f"  Stopped epoch     : {result['stopped_epoch']}")
    print(f"{'='*60}")

    # --- Save model with timestamp ---
    run_ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    save_dir = PROJECT_ROOT / "outputs" / "models"
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"fusion_mtf_{run_ts}.pt"
    torch.save(model.state_dict(), save_path)
    print(f"  Model saved to {save_path}")

    # --- Test evaluation with full classification report ---
    print(f"\nEvaluating on test set ({len(test_ds)} samples)...")
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for img_1d, img_4h, img_1h, labels in test_loader:
            img_1d = img_1d.to(device)
            img_4h = img_4h.to(device)
            img_1h = img_1h.to(device)
            labels = labels.to(device)
            logits = model(img_1d, img_4h, img_1h)
            all_preds.extend(logits.argmax(1).cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    test_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    test_acc = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)

    print(f"\n  Test Accuracy : {test_acc:.4f}")
    print(f"  Test Macro F1 : {test_f1:.4f}")
    print(f"\n  Classification Report:")
    report_text = classification_report(all_labels, all_preds,
                                        target_names=CLASS_NAMES, zero_division=0)
    print(report_text)

    # --- Save experiment log as JSON ---
    log_dir = PROJECT_ROOT / "outputs" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    experiment_log = {
        "run_id": run_ts,
        "label_file": str(labels_path.name),
        "device": str(device),
        "split": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
            "train_after_filter": len(train_ds),
            "val_after_filter": len(val_ds),
            "test_after_filter": len(test_ds),
        },
        "hyperparameters": {
            "batch_size": cfg["training"]["batch_size"],
            "learning_rate": cfg["training"]["learning_rate"],
            "weight_decay": cfg["training"]["weight_decay"],
            "epochs": cfg["training"]["epochs"],
            "early_stopping_patience": cfg["training"]["early_stopping_patience"],
            "grad_clip_norm": cfg["training"]["grad_clip_norm"],
            "label_smoothing": cfg["training"]["label_smoothing"],
            "scheduler_T0": cfg["training"]["scheduler_T0"],
            "scheduler_Tmult": cfg["training"]["scheduler_Tmult"],
            "dropout_fc1": cfg["model"]["dropout_fc1"],
            "dropout_fc2": cfg["model"]["dropout_fc2"],
        },
        "results": {
            "best_val_loss": round(result["best_val_loss"], 6),
            "best_val_acc": round(result["best_val_acc"], 4),
            "best_val_f1": round(result["best_val_f1"], 4),
            "stopped_epoch": result["stopped_epoch"],
            "test_acc": round(test_acc, 4),
            "test_f1": round(test_f1, 4),
        },
        "epoch_history": result.get("epoch_history", []),
        "model_path": str(save_path.relative_to(PROJECT_ROOT)),
    }

    log_path = log_dir / f"run_{run_ts}.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(experiment_log, f, indent=2, ensure_ascii=False)
    print(f"  Experiment log saved to {log_path}")


if __name__ == "__main__":
    main()
