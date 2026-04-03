# Vision Quant — Project Handover Document
> Updated: 2026-03-31 | Claude Opus 4.6
> Purpose: Enable a new Claude session to seamlessly take over this project.

---

## 1. Project Overview & Goal

**Project name:** cv-trading (Vision Quant)
**Root directory:** `D:\cv-trading\`
**Python env:** `D:\cv-trading\cv_trading_env\Scripts\python.exe`
**Hardware:** NVIDIA RTX 5060 Ti (16 GB), CUDA 12.8, PyTorch 2.12

### Mission
Train a native multi-timeframe CNN model that reads **pure price-action candlestick chart images** — not raw numbers — and classifies each 1H candle close as:

| Label | Class | Meaning |
|-------|-------|---------|
| `2`   | Up      | forward return > +threshold |
| `1`   | Neutral | move within +/- threshold |
| `0`   | Down    | forward return < -threshold |

Label parameters are configurable via `scripts/03_generate_labels.py --horizon N --threshold T`.

**Why images, not raw OHLCV?**
We believe pattern recognition via CNN captures non-linear chart geometry (pin bars, engulfing, trend structure) that tabular models miss.

**Current strategy: Ablation-first.**
We intentionally train on **naked candlestick charts** (no MA, no volume) to establish a pure price-action baseline. MA/volume overlays will be added later as controlled ablation experiments to measure their true contribution.

---

## 2. Core Architecture

### 2.1 Backbone: QuantVisionNet
`src/model/fusion.py`

Custom 4-layer lightweight CNN, **trained from scratch** (no ImageNet weights). ~3M parameters.

```
Input  [B, 3, 224, 224]
  Block 1: Conv2d(3->32,  k=3) + BN + ReLU + MaxPool2d -> [B, 32,  112, 112]
  Block 2: Conv2d(32->64, k=3) + BN + ReLU + MaxPool2d -> [B, 64,   56,  56]
  Block 3: Conv2d(64->128,k=3) + BN + ReLU + MaxPool2d -> [B,128,   28,  28]
  Block 4: Conv2d(128->256,k=3)+ BN + ReLU + MaxPool2d -> [B,256,   14,  14]
  AdaptiveAvgPool2d(1,1)                                -> [B,256,    1,   1]
  Flatten -> Linear(256->512) + ReLU + Dropout(0.3)     -> [B, 512]
```

### 2.2 Fusion: MultiTimeframeFusionNet
`src/model/fusion.py`

Three independent QuantVisionNet branches (1D / 4H / 1H), combined via **Cross-Attention**:

```
f_1d   = branch_1d(img_1d)           # [B, 512]
f_4h   = branch_4h(img_4h)           # [B, 512]
f_1h   = branch_1h(img_1h)           # [B, 512]

Q = f_1h.unsqueeze(1)                # [B, 1, 512]  <- 1H is the Query (micro view)
K = V = stack([f_1d, f_4h], dim=1)   # [B, 2, 512]  <- 1D/4H are Key/Value (macro context)
attn_out = MultiheadAttention(Q,K,V) # [B, 1, 512]  (8 heads, dropout=0.3)

enhanced_1h = f_1h + attn_out        # Residual connection

fused = cat([f_1d, f_4h, enhanced_1h])  # [B, 1536]
-> Classifier: Linear(1536->256) + BN + ReLU + Dropout(0.6)
             + Linear(256->64)   + BN + ReLU + Dropout(0.4)
             + Linear(64->3)     -> logits [B, 3]
```

**Key invariant:** ALL parameters are trainable. Any frozen param count is a fatal error (assert in `__init__`).

### 2.3 Data Specs
- **Symbols (10):** BTCUSD, ETHUSD, EURUSD, GBPJPY, GBPUSD, NAS100, US30, USDJPY, USOIL, XAUUSD
- **Timeframes:** 1D, 4H, 1H (lookback = 60 candles per window)
- **Timezone:** GMT+0 (raw CSV is `<DTYYYYMMDD>` + `<TIME>` HHMM format, parsed to UTC)
- **Parquet columns:** Capitalized: `Open, High, Low, Close, Volume`
- **Parquet index:** DatetimeIndex (UTC), name="Datetime"
- **Image size:** 224x224 px, RGB, black background
- **Candle style:** Green up (#00FF00), Red down (#FF0000), no axes/labels/volume/MA
- **Total images:** ~633K across 10 symbols x 3 TFs

---

## 3. Phase Progress Summary

| Phase | Status | Summary |
|-------|--------|---------|
| **Phase 1** | Done | Project scaffold: `src/`, `scripts/`, `config/`, `data/` layout |
| **Phase 2** | Done | `CandleRenderer` — mplfinance black-bg chart -> 224x224 PNG |
| **Phase 3** | Done | `TimeframeAligner` — strict no-future-leakage multi-TF alignment |
| **Phase 4** | Done | `QuantVisionNet` + `MultiTimeframeFusionNet` with cross-attention |
| **Phase 5** | Done | `ForwardReturnLabeler` — configurable horizon & threshold |
| **Phase 6** | Done | `MTFDataset` + `ChronologicalSplitter` (70/15/15, gap=60 candles) |
| **Phase 7** | Done | `Trainer` — cosine warm restarts, class-weighted CE, early stopping, Macro F1 |
| **Phase 8** | Done | Multi-symbol pipeline: all scripts generalized for 10 symbols |
| **Phase 9** | Done | Pure price-action baseline: naked K-line rendering (no MA, no volume) |
| **Phase 10** | Done | Multi-dimension labeling: configurable horizon/threshold, label scheme 0/1/2 |
| **Phase 11** | Done | Anti-shortcut training: inverse-freq weights, Macro F1 metric, RandomErasing augmentation |
| **Phase 12** | **Current** | First training run + anti-overfitting tuning |

---

## 4. File Structure

```
D:\cv-trading\
|-- config\
|   +-- default.yaml              <- Central config (lookback, threshold, LR, etc.)
|
|-- data\
|   |-- raw_csv\                  <- Source CSVs (Finam/MetaTrader HHMM format)
|   |   +-- ... (30 files: 10 symbols x 3 TFs)
|   |-- raw\                      <- Processed Parquet (output of script 01)
|   |   +-- {SYMBOL}\{1d,4h,1h}.parquet  (10 symbols)
|   |-- images\                   <- Pure price-action chart PNGs (output of script 02)
|   |   |-- 1d\{symbol}_1d_{unix_ts}.png
|   |   |-- 4h\{symbol}_4h_{unix_ts}.png
|   |   +-- 1h\{symbol}_1h_{unix_ts}.png  (~633K total)
|   +-- labels\
|       |-- labels_h12_t0.003.csv    <- h=12, t=0.3% (intraday baseline)
|       |-- labels_h120_t0.015.csv   <- h=120, t=1.5% (weekly)
|       +-- labels_h480_t0.04.csv    <- h=480, t=4.0% (monthly)
|
|-- outputs\
|   +-- models\
|       +-- fusion_mtf_best.pt    <- Saved fusion model checkpoint
|
|-- scripts\
|   |-- 01_import_local_data.py   <- Multi-symbol CSV -> Parquet (auto-discovers symbols)
|   |-- 02_generate_images.py     <- Multiprocess pure K-line renderer (no MA, no volume)
|   |-- 02b_compute_norm_stats.py <- Compute per-channel mean/std for normalization
|   |-- 03_generate_labels.py     <- Multi-dimension labels (argparse: --horizon, --threshold)
|   |-- 04_train.py               <- Train fusion model (argparse: --label_file, --overfit_test)
|   +-- 05_run_inference.py       <- Inference pipeline
|
|-- src\
|   |-- data\
|   |   |-- alignment.py          <- TimeframeAligner (no-leakage core, auto-dedup)
|   |   +-- fetcher.py            <- USStockFetcher.load_from_parquet()
|   |-- dataset\
|   |   |-- mtf_dataset.py        <- MTFDataset (image filtering, RandomErasing augment)
|   |   +-- splitter.py           <- ChronologicalSplitter
|   |-- model\
|   |   |-- baseline.py           <- SingleTFBaseline (ResNet18)
|   |   +-- fusion.py             <- QuantVisionNet + MultiTimeframeFusionNet <- CORE
|   |-- rendering\
|   |   +-- candle_renderer.py    <- CandleRenderer (volume param, NaN-safe)
|   |-- labeling\
|   |   +-- returns_labeler.py    <- ForwardReturnLabeler
|   |-- training\
|   |   +-- trainer.py            <- Trainer (Macro F1, F1-based checkpoint)
|   +-- inference\
|       +-- pipeline.py           <- InferencePipeline
|
|-- tests\
|   +-- test_no_leakage.py
+-- pyproject.toml / requirements.txt
```

---

## 5. How to Run (Full Pipeline)

```bash
PY="D:/cv-trading/cv_trading_env/Scripts/python.exe"

# Step 1: CSV -> Parquet (auto-discovers all symbols in data/raw_csv/)
$PY scripts/01_import_local_data.py

# Step 2: Parquet -> Pure price-action chart PNGs (multiprocess)
$PY scripts/02_generate_images.py              # Full run (~633K images)
$PY scripts/02_generate_images.py --debug      # Debug: 100 samples/symbol

# Step 2b: Recompute normalization stats (after regenerating images)
$PY scripts/02b_compute_norm_stats.py

# Step 3: Generate labels (multi-dimension, configurable)
$PY scripts/03_generate_labels.py                                    # default: h=12, t=0.003
$PY scripts/03_generate_labels.py --horizon 120 --threshold 0.015    # weekly
$PY scripts/03_generate_labels.py --horizon 480 --threshold 0.04     # monthly

# Step 4: Train
$PY scripts/04_train.py --label_file data/labels/labels_h12_t0.003.csv
$PY scripts/04_train.py --overfit_test --label_file data/labels/labels_h12_t0.003.csv
```

---

## 6. Label System

### Multi-dimension labels
Labels are generated independently per horizon/threshold combination. Each produces its own CSV:
`data/labels/labels_h{horizon}_t{threshold}.csv`

| File | Horizon | Threshold | Use case |
|------|---------|-----------|----------|
| `labels_h12_t0.003.csv` | 12h | 0.3% | Intraday baseline |
| `labels_h120_t0.015.csv` | 120h (~1 week) | 1.5% | Swing trading |
| `labels_h480_t0.04.csv` | 480h (~1 month) | 4.0% | Position trading |

### Label encoding (0/1/2)
| Class | Name | Condition |
|-------|------|-----------|
| 2 | Up | forward_return > +threshold |
| 1 | Neutral | within +/- threshold |
| 0 | Down | forward_return < -threshold |

### h=12 class distribution (644K samples)
- Down (0): 167K (25.9%)
- Neutral (1): 295K (45.7%)
- Up (2): 183K (28.3%)

### Known data issue
USOIL April 2020 WTI crash ($0.05 close + 5-hour data gap) creates max forward_return of +330 (33,000%). This is a real event but produces unrealistic return statistics. Consider clipping extreme returns in future iterations.

---

## 7. Training System

### Anti-shortcut measures
1. **Inverse-frequency class weights**: `w[i] = N_total / (3 * N_i)` — prevents model from predicting majority class
2. **Macro F1 as primary metric**: Best model checkpoint by val Macro F1, not accuracy
3. **Label smoothing**: 0.1 — softens hard labels for uncertain market regimes
4. **RandomErasing augmentation**: p=0.3, scale=(0.02, 0.2) — prevents pixel memorization
5. **Weight decay**: 5e-2 (AdamW) — strong L2 regularization

### Evaluation
- Per-epoch: train/val loss, accuracy, Macro F1
- Test set: full `sklearn.metrics.classification_report` (per-class P/R/F1)
- Early stopping: based on val_loss (patience=10)
- Best model: saved by val Macro F1

### First training run results (h=12 baseline)
Severe overfitting observed: train metrics improved steadily but val_f1 collapsed to 0.22 by epoch 3. Early stopping at epoch 11. Anti-overfitting tuning (RandomErasing, weight_decay 5e-2) applied, awaiting second run.

### MTFDataset image filtering
`MTFDataset.__init__` automatically scans image directories and filters label rows to only those with matching images in all 3 timeframes. This handles the mismatch between label coverage (all 1h candles) and image coverage (alignment-window filtered).

---

## 8. Key Config Values (default.yaml)

```yaml
data:
  lookback: 60          # Candles per window
  anchor_tf: "1h"       # Finest TF = alignment anchor

normalization:          # From 02b_compute_norm_stats.py (pure K-line images)
  mean: [0.033194, 0.033748, 0.000000]
  std:  [0.157937, 0.159403, 1.000000]  # Blue=1.0 avoids div-by-zero

training:
  batch_size: 32
  learning_rate: 1.0e-4
  weight_decay: 5.0e-2
  epochs: 50
  early_stopping_patience: 10
  scheduler: cosine_warm_restarts (T0=10, Tmult=2)
  loss: cross_entropy_weighted (label_smoothing=0.1)
```

---

## 9. Critical Invariants (Do Not Break)

1. **No future leakage** — `TimeframeAligner` uses `candle_close_time <= anchor_ts`. Never use raw open times.
2. **All params trainable** — `MultiTimeframeFusionNet.__init__` asserts `total == trainable`. Do not freeze branches.
3. **Chronological split** — Train/Val/Test split is time-ordered with a 60-candle gap. Never shuffle across the split.
4. **Custom normalization** — Mean/std in `default.yaml` are computed from our black-background charts. Blue channel std=1.0 (no blue pixels). Do not replace with ImageNet defaults.
5. **Image naming** — `{symbol}_{tf}_{unix_ts}.png` — unix_ts is `int(anchor_ts.timestamp())`. `MTFDataset` relies on this exact pattern.
6. **Label encoding** — 0=Down, 1=Neutral, 2=Up. Used directly as PyTorch class indices (no mapping layer).
7. **CSV time format** — Raw CSVs use `HHMM` (4-digit) `<TIME>` field. Import uses `zfill(4).ljust(6,"0")`, NOT `zfill(6)`.

---

## 10. Bugs Fixed This Session

| Bug | Root Cause | Fix |
|-----|-----------|-----|
| All parquet data was NaN | `01_import_local_data.py` hardcoded EURUSD only, not generalized | Rewrote to auto-discover all symbols |
| Timestamps parsed as minutes instead of hours | `zfill(6)` left-padded `0200` to `000200` (00:02) instead of `020000` (02:00) | Changed to `zfill(4).ljust(6,"0")` |
| US30/USOIL duplicate timestamps crash | Raw CSV had duplicate entries | Added auto-dedup in `TimeframeAligner.__init__` (keep=last) |
| Column name case mismatch | Parquets used `Open/High/Low/Close`, validator expected `open/high/low/close` | Made `validate_ohlcv` case-insensitive |
| All-NaN windows crashed mplfinance | Some alignment windows had no valid OHLC data | Added NaN row drop in `CandleRenderer._prepare_df`, return black image if empty |
| Blue channel std=0 in normalization | Pure K-line images have zero blue pixels | Set blue channel std=1.0 in config (0/1=0, avoids div-by-zero) |

---

*End of handover document. Next action: run second training iteration with RandomErasing augmentation and weight_decay=5e-2, evaluate if overfitting is reduced.*
