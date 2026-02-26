"""
fitzpatrick_classifier/training/trainer.py
-------------------------------------------
Training loop for lesion-robust Fitzpatrick skin tone classifier.

Features:
  - Weighted cross-entropy + label smoothing + Inception aux loss
  - Mixed precision (torch.amp) for T4/V100/TPU
  - Progressive unfreezing (curriculum fine-tuning)
  - ReduceLROnPlateau scheduler with early stopping
  - TensorBoard logging + GCS checkpoint saving
  - Per-epoch macro-F1 tracking as primary validation metric
"""

import os
import time
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

import numpy as np
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

from fitzpatrick_classifier.models.inception_skin import LesionRobustInceptionV3
from fitzpatrick_classifier.training.losses import InceptionLoss

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────

def move_to_device(batch: Dict, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract image + label tensors and move to device."""
    images = batch["image"].to(device, non_blocking=True)
    labels = batch["label"].to(device, non_blocking=True)
    return images, labels


def compute_metrics(all_preds: np.ndarray, all_labels: np.ndarray) -> Dict[str, float]:
    """Compute accuracy and per-class + macro F1."""
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    per_class_f1 = f1_score(all_labels, all_preds, average=None, zero_division=0, labels=list(range(6)))
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(6)))
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class_f1": per_class_f1.tolist(),
        "confusion_matrix": cm,
    }


# ─────────────────────────────────────────────
# Trainer class
# ─────────────────────────────────────────────

class FitzpatrickTrainer:
    """
    Full training + validation loop.

    Parameters
    ----------
    model          : LesionRobustInceptionV3
    criterion      : InceptionLoss
    optimizer      : PyTorch optimiser
    scheduler      : LR scheduler
    train_loader   : DataLoader
    val_loader     : DataLoader
    device         : torch.device
    config         : training config dict (see build_training_config)
    writer         : optional TensorBoard SummaryWriter
    checkpoint_dir : local or GCS path for checkpoints
    """

    def __init__(
        self,
        model: LesionRobustInceptionV3,
        criterion: InceptionLoss,
        optimizer: optim.Optimizer,
        scheduler,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        config: Dict,
        writer: Optional[SummaryWriter] = None,
        checkpoint_dir: str = "./checkpoints",
    ):
        self.model = model.to(device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.config = config
        self.writer = writer
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Mixed precision scaler
        self.use_amp = config.get("use_amp", True) and device.type == "cuda"
        self.scaler = GradScaler(enabled=self.use_amp)

        # Early stopping state
        self.best_val_f1 = 0.0
        self.epochs_no_improve = 0
        self.patience = config.get("patience", 10)

        # Progressive unfreezing schedule
        # {epoch: action}  e.g. {5: "unfreeze_mixed_6", 10: "unfreeze_all"}
        self.unfreeze_schedule = config.get("unfreeze_schedule", {5: "unfreeze_mixed_6"})

    # ── Core training step ────────────────────────────────────────────────

    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        all_preds, all_labels = [], []

        for step, batch in enumerate(self.train_loader):
            images, labels = move_to_device(batch, self.device)
            self.optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=self.use_amp):
                logits, aux_logits = self.model(images)
                loss = self.criterion(logits, aux_logits, labels)

            self.scaler.scale(loss).backward()

            # Gradient clipping
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=self.config.get("grad_clip", 1.0)
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            preds = logits.detach().argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

            if step % 50 == 0:
                logger.info(
                    f"Epoch {epoch} [{step}/{len(self.train_loader)}] "
                    f"loss={loss.item():.4f}"
                )

        metrics = compute_metrics(np.array(all_preds), np.array(all_labels))
        metrics["loss"] = total_loss / len(self.train_loader)
        return metrics

    # ── Validation step ───────────────────────────────────────────────────

    @torch.no_grad()
    def _val_epoch(self) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        all_preds, all_labels = [], []

        for batch in self.val_loader:
            images, labels = move_to_device(batch, self.device)
            with autocast(enabled=self.use_amp):
                logits, _ = self.model(images)
                loss = self.criterion(logits, None, labels)

            total_loss += loss.item()
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

        metrics = compute_metrics(np.array(all_preds), np.array(all_labels))
        metrics["loss"] = total_loss / len(self.val_loader)
        return metrics

    # ── Checkpointing ─────────────────────────────────────────────────────

    def _save_checkpoint(self, epoch: int, val_f1: float, is_best: bool = False):
        ckpt = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "val_f1": val_f1,
            "config": self.config,
        }
        path = self.checkpoint_dir / f"epoch_{epoch:03d}_f1_{val_f1:.4f}.pt"
        torch.save(ckpt, path)
        logger.info(f"Checkpoint saved: {path}")

        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(ckpt, best_path)
            logger.info(f"New best model saved: {best_path} (macro-F1={val_f1:.4f})")

        # Optionally sync to GCS
        gcs_bucket = self.config.get("gcs_bucket")
        if gcs_bucket:
            self._sync_to_gcs(path, gcs_bucket)

    @staticmethod
    def _sync_to_gcs(local_path: Path, gcs_bucket: str):
        """Sync checkpoint to GCS bucket using gsutil."""
        import subprocess
        gcs_path = f"gs://{gcs_bucket}/checkpoints/{local_path.name}"
        result = subprocess.run(
            ["gsutil", "cp", str(local_path), gcs_path],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            logger.info(f"Synced to GCS: {gcs_path}")
        else:
            logger.warning(f"GCS sync failed: {result.stderr}")

    # ── TensorBoard logging ───────────────────────────────────────────────

    def _log_metrics(self, metrics: Dict, phase: str, epoch: int):
        if self.writer is None:
            return
        self.writer.add_scalar(f"{phase}/loss", metrics["loss"], epoch)
        self.writer.add_scalar(f"{phase}/accuracy", metrics["accuracy"], epoch)
        self.writer.add_scalar(f"{phase}/macro_f1", metrics["macro_f1"], epoch)
        for i, f1 in enumerate(metrics["per_class_f1"]):
            self.writer.add_scalar(f"{phase}/f1_fst{i+1}", f1, epoch)
        self.writer.add_scalar(
            "train/lr",
            self.optimizer.param_groups[0]["lr"],
            epoch
        )

    # ── Progressive unfreezing ────────────────────────────────────────────

    def _apply_unfreeze_schedule(self, epoch: int):
        if epoch not in self.unfreeze_schedule:
            return
        action = self.unfreeze_schedule[epoch]
        if action == "unfreeze_mixed_6":
            logger.info(f"Epoch {epoch}: Unfreezing Mixed_6a-6e")
            self.model.unfreeze_mixed_6()
            # Re-build optimizer with new parameters
            self._rebuild_optimizer()
        elif action == "unfreeze_all":
            logger.info(f"Epoch {epoch}: Unfreezing all layers")
            self.model.unfreeze_all()
            self._rebuild_optimizer()

    def _rebuild_optimizer(self):
        """Rebuild optimizer after unfreezing to include new parameters."""
        lr = self.optimizer.param_groups[0]["lr"]
        wd = self.optimizer.param_groups[0].get("weight_decay", 1e-4)
        self.optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=lr,
            weight_decay=wd,
        )
        logger.info(f"Optimizer rebuilt with {self.model.count_trainable_params():,} trainable params")

    # ── Main training loop ────────────────────────────────────────────────

    def fit(self, num_epochs: int) -> Dict[str, list]:
        history = {"train_loss": [], "val_loss": [], "train_f1": [], "val_f1": []}

        for epoch in range(1, num_epochs + 1):
            t_start = time.time()

            # Progressive unfreezing
            self._apply_unfreeze_schedule(epoch)

            # Train
            train_metrics = self._train_epoch(epoch)
            val_metrics = self._val_epoch()

            # Scheduler step (ReduceLROnPlateau uses val metric)
            self.scheduler.step(val_metrics["macro_f1"])

            # Log
            self._log_metrics(train_metrics, "train", epoch)
            self._log_metrics(val_metrics, "val", epoch)

            # History
            history["train_loss"].append(train_metrics["loss"])
            history["val_loss"].append(val_metrics["loss"])
            history["train_f1"].append(train_metrics["macro_f1"])
            history["val_f1"].append(val_metrics["macro_f1"])

            elapsed = time.time() - t_start
            logger.info(
                f"Epoch {epoch}/{num_epochs} | "
                f"Train loss={train_metrics['loss']:.4f} F1={train_metrics['macro_f1']:.4f} | "
                f"Val loss={val_metrics['loss']:.4f} F1={val_metrics['macro_f1']:.4f} | "
                f"Time={elapsed:.1f}s"
            )

            # Print per-class F1
            for i, f1 in enumerate(val_metrics["per_class_f1"]):
                logger.info(f"  FST {i+1} F1: {f1:.4f}")

            # Checkpointing
            is_best = val_metrics["macro_f1"] > self.best_val_f1
            if is_best:
                self.best_val_f1 = val_metrics["macro_f1"]
                self.epochs_no_improve = 0
                self._save_checkpoint(epoch, val_metrics["macro_f1"], is_best=True)
            else:
                self.epochs_no_improve += 1
                if epoch % self.config.get("save_every", 5) == 0:
                    self._save_checkpoint(epoch, val_metrics["macro_f1"])

            # Early stopping
            if self.epochs_no_improve >= self.patience:
                logger.info(f"Early stopping at epoch {epoch} (no improvement for {self.patience} epochs)")
                break

        if self.writer:
            self.writer.close()

        return history


# ─────────────────────────────────────────────
# Factory functions
# ─────────────────────────────────────────────

def build_optimizer(model: nn.Module, config: Dict) -> optim.Optimizer:
    """
    Differential learning rates: lower LR for early layers, higher for head.
    """
    # Separate param groups
    stem_params, mid_params, head_params = [], [], []
    stem_names = {"Conv2d_1a", "Conv2d_2a", "Conv2d_2b", "Conv2d_3b",
                  "Conv2d_4a", "Mixed_5b", "Mixed_5c", "Mixed_5d"}
    mid_names = {"Mixed_6a", "Mixed_6b", "Mixed_6c", "Mixed_6d", "Mixed_6e"}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        top = name.split(".")[1] if name.startswith("base.") else name.split(".")[0]
        if top in stem_names:
            stem_params.append(param)
        elif top in mid_names:
            mid_params.append(param)
        else:
            head_params.append(param)

    base_lr = config.get("lr", 1e-4)
    wd = config.get("weight_decay", 1e-4)

    param_groups = [
        {"params": stem_params, "lr": base_lr * 0.01, "name": "stem"},
        {"params": mid_params,  "lr": base_lr * 0.1,  "name": "mid"},
        {"params": head_params, "lr": base_lr,         "name": "head"},
    ]
    param_groups = [pg for pg in param_groups if pg["params"]]  # drop empty

    return optim.AdamW(param_groups, weight_decay=wd)


def build_scheduler(optimizer: optim.Optimizer, config: Dict):
    """ReduceLROnPlateau with warmup via LambdaLR."""
    warmup_epochs = config.get("warmup_epochs", 3)

    def warmup_fn(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        return 1.0

    warmup_scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup_fn)
    plateau_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",       # maximise macro-F1
        factor=0.5,
        patience=4,
        min_lr=1e-7,
        verbose=True,
    )
    # SequentialLR: warmup then plateau
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, plateau_scheduler],
        milestones=[warmup_epochs],
    )
    return scheduler


def build_training_config(
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    batch_size: int = 32,
    num_epochs: int = 50,
    use_amp: bool = True,
    patience: int = 10,
    warmup_epochs: int = 3,
    gcs_bucket: Optional[str] = None,
    save_every: int = 5,
    grad_clip: float = 1.0,
    unfreeze_schedule: Optional[Dict] = None,
) -> Dict:
    return {
        "lr": lr,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "num_epochs": num_epochs,
        "use_amp": use_amp,
        "patience": patience,
        "warmup_epochs": warmup_epochs,
        "gcs_bucket": gcs_bucket,
        "save_every": save_every,
        "grad_clip": grad_clip,
        "unfreeze_schedule": unfreeze_schedule or {5: "unfreeze_mixed_6"},
    }
