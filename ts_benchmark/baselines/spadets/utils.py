"""Training utilities for SpadeTS."""

from __future__ import annotations

import copy
import logging
import math

logger = logging.getLogger(__name__)


def adjust_learning_rate(optimizer, epoch: int, args) -> None:
    """Apply the configured epoch-wise learning-rate schedule."""
    if args.lradj == "type1":
        lr = args.lr * (0.5 ** (epoch - 1))
    elif args.lradj == "type2":
        schedule = {
            2: 5e-5,
            4: 1e-5,
            6: 5e-6,
            8: 1e-6,
            10: 5e-7,
            15: 1e-7,
            20: 5e-8,
        }
        if epoch not in schedule:
            return
        lr = schedule[epoch]
    elif args.lradj == "type3":
        lr = args.lr if epoch < 3 else args.lr * (0.9 ** (epoch - 3))
    elif args.lradj == "constant":
        lr = args.lr
    elif args.lradj in {"cosine", "cosine_warm"}:
        total = max(1, int(args.num_epochs))
        warmup = 3 if args.lradj == "cosine_warm" else 0
        if warmup and epoch <= warmup:
            lr = args.lr * epoch / warmup
        else:
            progress = (epoch - warmup) / max(1, total - warmup)
            progress = min(1.0, max(0.0, progress))
            lr = args.lr * 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        raise ValueError(f"Unknown learning-rate schedule: {args.lradj}")

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    logger.debug("Learning rate set to %.6g at epoch %d.", lr, epoch)


class EarlyStopping:
    """Validation-MSE early stopping that retains the best model weights."""

    def __init__(self, patience: int = 7, delta: float = 0.0):
        self.patience = patience
        self.counter = 0
        self.best_score: float | None = None
        self.early_stop = False
        self.val_loss_min = float("inf")
        self.best_val_mse = float("inf")
        self.best_val_mae = float("inf")
        self.delta = delta
        self.check_point: dict | None = None

    def __call__(self, val_mse: float, model, val_mae: float | None = None) -> None:
        if val_mae is None:
            val_mae = val_mse
        score = -val_mse
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_mse, model, val_mae)
        elif score < self.best_score + self.delta:
            self.counter += 1
            logger.debug("Early stopping counter: %d/%d", self.counter, self.patience)
            self.early_stop = self.counter >= self.patience
        else:
            self.best_score = score
            self.save_checkpoint(val_mse, model, val_mae)
            self.counter = 0

    def save_checkpoint(self, val_mse: float, model, val_mae: float) -> None:
        logger.info("Validation loss improved: %.6f -> %.6f", self.val_loss_min, val_mse)
        self.check_point = copy.deepcopy(model.state_dict())
        self.val_loss_min = float(val_mse)
        self.best_val_mse = float(val_mse)
        self.best_val_mae = float(val_mae)
        logger.info(
            "Best validation: mse=%.8f mae=%.8f",
            self.best_val_mse,
            self.best_val_mae,
        )
