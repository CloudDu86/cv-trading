"""
Training Loop
==============

Standard PyTorch training / validation loop with:
- AdamW optimiser
- Gradient clipping
- CosineAnnealingWarmRestarts LR scheduler
- Early stopping
- Per-epoch metrics (loss, accuracy, Macro F1)

Supports multi-timeframe input: each batch yields
(img_1d, img_4h, img_1h, labels).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import time

import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Early Stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss: float | None = None
        self.counter = 0

    def __call__(self, val_loss: float) -> bool:
        """Returns True if training should stop."""
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

@dataclass
class EpochMetrics:
    loss: float = 0.0
    correct: int = 0
    total: int = 0
    macro_f1: float = 0.0

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total > 0 else 0.0


class Trainer:
    """Trains and validates a PyTorch classification model.

    Handles multi-timeframe batches: (img_1d, img_4h, img_1h, labels).

    Parameters
    ----------
    model : nn.Module
    train_loader : DataLoader
    val_loader : DataLoader or None (None for overfit-test mode)
    device : torch.device
    lr : float
    weight_decay : float
    class_weights : Tensor or None
    grad_clip : float
    patience : int (early stopping patience; 0 = disabled)
    scheduler_T0 : int
    scheduler_Tmult : int
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        device: torch.device,
        lr: float = 1e-4,
        weight_decay: float = 1e-2,
        class_weights: torch.Tensor | None = None,
        grad_clip: float = 1.0,
        patience: int = 10,
        scheduler_type: str = "cosine",
        scheduler_T0: int = 10,
        scheduler_Tmult: int = 2,
        epochs: int = 50,
        label_smoothing: float = 0.1,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.grad_clip = grad_clip

        # Loss
        if class_weights is not None:
            class_weights = class_weights.to(device)
        self.criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)

        # Optimiser — only train unfrozen parameters
        self.optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr,
            weight_decay=weight_decay,
        )

        # LR scheduler
        if scheduler_type == "cosine_warm_restarts":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer, T_0=scheduler_T0, T_mult=scheduler_Tmult,
            )
        else:
            # Plain cosine decay to zero over total epochs — no restarts
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=epochs,
            )

        # Early stopping
        self.early_stopper = EarlyStopping(patience=patience) if patience > 0 else None

        # AMP (automatic mixed precision) — only on CUDA devices
        self.use_amp = device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    # ------------------------------------------------------------------

    def _run_epoch(self, loader: DataLoader, train: bool, epoch_str: str = "") -> EpochMetrics:
        """Run one epoch (train or eval).

        Each batch is (img_1d, img_4h, img_1h, labels).
        """
        self.model.train() if train else self.model.eval()
        metrics = EpochMetrics()
        all_preds: list[int] = []
        all_labels: list[int] = []

        phase = "train" if train else "val"
        desc = f"  {epoch_str} {phase}" if epoch_str else f"  {phase}"

        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            pbar = tqdm(loader, desc=desc, unit="batch", leave=False,
                        bar_format="{l_bar}{bar:20}{r_bar}")
            for img_1d, img_4h, img_1h, labels in pbar:
                img_1d = img_1d.to(self.device)
                img_4h = img_4h.to(self.device)
                img_1h = img_1h.to(self.device)
                labels = labels.to(self.device)

                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    logits = self.model(img_1d, img_4h, img_1h)
                    loss = self.criterion(logits, labels)

                if train:
                    self.optimizer.zero_grad()
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                preds = logits.argmax(dim=1)
                metrics.loss += loss.item() * labels.size(0)
                metrics.correct += (preds == labels).sum().item()
                metrics.total += labels.size(0)

                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())

                # Live stats in progress bar
                running_loss = metrics.loss / metrics.total
                running_acc = metrics.correct / metrics.total
                pbar.set_postfix(loss=f"{running_loss:.4f}", acc=f"{running_acc:.3f}")

        metrics.loss /= metrics.total
        metrics.macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
        return metrics

    # ------------------------------------------------------------------

    def fit(self, epochs: int) -> dict:
        """Full training loop.

        Returns
        -------
        dict with 'best_val_loss', 'best_val_acc', 'best_val_f1', 'stopped_epoch'.
        """
        best_val_loss = float("inf")
        best_val_acc = 0.0
        best_val_f1 = 0.0
        best_state = None
        epoch_history: list[dict] = []

        train_start = time.perf_counter()

        for epoch in range(1, epochs + 1):
            epoch_start = time.perf_counter()
            epoch_str = f"[{epoch}/{epochs}]"

            # Train
            train_m = self._run_epoch(self.train_loader, train=True, epoch_str=epoch_str)
            self.scheduler.step()

            lr = self.optimizer.param_groups[0]["lr"]

            epoch_record: dict = {
                "epoch": epoch,
                "lr": lr,
                "train_loss": round(train_m.loss, 6),
                "train_acc": round(train_m.accuracy, 4),
                "train_f1": round(train_m.macro_f1, 4),
            }

            # Validate
            if self.val_loader is not None:
                val_m = self._run_epoch(self.val_loader, train=False, epoch_str=epoch_str)

                epoch_elapsed = time.perf_counter() - epoch_start
                total_elapsed = time.perf_counter() - train_start
                avg_per_epoch = total_elapsed / epoch
                eta_seconds = avg_per_epoch * (epochs - epoch)
                eta_min = eta_seconds / 60

                print(
                    f"Epoch {epoch:3d}/{epochs}  "
                    f"train[loss={train_m.loss:.4f} acc={train_m.accuracy:.3f} f1={train_m.macro_f1:.3f}]  "
                    f"val[loss={val_m.loss:.4f} acc={val_m.accuracy:.3f} f1={val_m.macro_f1:.3f}]  "
                    f"lr={lr:.2e}  "
                    f"({epoch_elapsed:.0f}s/epoch, ETA {eta_min:.1f}min)"
                )
                epoch_record.update({
                    "val_loss": round(val_m.loss, 6),
                    "val_acc": round(val_m.accuracy, 4),
                    "val_f1": round(val_m.macro_f1, 4),
                })

                # Checkpoint best model by Macro F1
                if val_m.macro_f1 > best_val_f1:
                    best_val_f1 = val_m.macro_f1
                    best_val_loss = val_m.loss
                    best_val_acc = val_m.accuracy
                    best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}

                # Early stopping (still loss-based for stability)
                if self.early_stopper is not None and self.early_stopper(val_m.loss):
                    print(f"  Early stopping at epoch {epoch} (patience exhausted)")
                    epoch_history.append(epoch_record)
                    break
            else:
                # Overfit-test mode: no validation
                epoch_elapsed = time.perf_counter() - epoch_start
                total_elapsed = time.perf_counter() - train_start
                avg_per_epoch = total_elapsed / epoch
                eta_seconds = avg_per_epoch * (epochs - epoch)
                eta_min = eta_seconds / 60

                print(
                    f"Epoch {epoch:3d}/{epochs}  "
                    f"train_loss={train_m.loss:.4f}  train_acc={train_m.accuracy:.3f}  "
                    f"train_f1={train_m.macro_f1:.3f}  lr={lr:.2e}  "
                    f"({epoch_elapsed:.0f}s/epoch, ETA {eta_min:.1f}min)"
                )

            epoch_history.append(epoch_record)

        # Restore best model
        if best_state is not None:
            self.model.load_state_dict(best_state)

        return {
            "best_val_loss": best_val_loss,
            "best_val_acc": best_val_acc,
            "best_val_f1": best_val_f1,
            "stopped_epoch": epoch,
            "epoch_history": epoch_history,
        }
