"""Shared training loop of the CNN models M2, M3a and M3b.

A model returns a dict with ``logit`` (shape ``(B,)``, higher = attack) and, for models with
an auxiliary head, ``map`` (shape ``(B, 1, h, w)``, values in [0, 1]). The loss has the same
form for every model:

    L = BCE(logit, label) + aux_weight * MSE(map, target)

where the target map of the batch is resized to the head's resolution by area averaging and
the second term is absent for models without a map. Training uses AdamW with a linear
warm-up followed by cosine decay; after every epoch the validation AUC is computed and the
checkpoint with the best AUC is kept, so the choice does not depend on a threshold.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as nnf
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader


def seed_everything(seed: int) -> None:
    """Seed Python, numpy and torch and disable cuDNN autotuning for reported runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False


def torch_device(requested: str = "auto") -> torch.device:
    """``cuda``, then ``mps``, then ``cpu`` for ``"auto"``; otherwise the requested device."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def lr_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Learning-rate multiplier: linear warm-up to 1, then cosine decay to 0.

    Args:
        step: Optimisation step, starting at 0.
        warmup_steps: Steps of the linear warm-up.
        total_steps: All steps of the run.

    Returns:
        The factor applied to the base learning rate.
    """
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def compute_loss(
    outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], aux_weight: float
) -> torch.Tensor:
    """BCE on the logit plus the weighted map MSE when the model predicts a map.

    Raises:
        ValueError: If the model predicts a map but the batch has no target map.
    """
    loss = nnf.binary_cross_entropy_with_logits(outputs["logit"], batch["label"])
    if "map" in outputs:
        if "map" not in batch:
            raise ValueError("the model predicts a map but the batch has no target map")
        target = nnf.adaptive_avg_pool2d(batch["map"], outputs["map"].shape[-2:])
        loss = loss + aux_weight * nnf.mse_loss(outputs["map"], target)
    return loss


def _to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict:
    """Move every tensor of a batch to the device."""
    return {k: v.to(device) for k, v in batch.items()}


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    aux_weight: float,
) -> float:
    """One pass over the training data; returns the mean loss per sample."""
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        batch = _to_device(batch, device)
        loss = compute_loss(model(batch["image"]), batch, aux_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        total += loss.item() * len(batch["label"])
        n += len(batch["label"])
    return total / max(1, n)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    """Attack scores (logits) in loader order; use a loader without shuffling."""
    model.eval()
    scores = [model(b["image"].to(device))["logit"].float().cpu() for b in loader]
    return torch.cat(scores).numpy() if scores else np.empty(0, dtype=np.float32)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    val_labels: np.ndarray,
    cfg: dict,
    device: torch.device,
    checkpoint: Path,
) -> pd.DataFrame:
    """Train for the configured epochs and keep the checkpoint with the best validation AUC.

    Args:
        model: Model returning ``logit`` and optionally ``map``.
        train_loader: Shuffled training loader.
        val_loader: Validation loader without shuffling.
        val_labels: Validation labels in loader order.
        cfg: ``configs/cnn_common.yaml`` (sections ``optimizer``, ``schedule``, ``loss``).
        device: Training device.
        checkpoint: File for the best weights, written with ``torch.save`` as a dict with
            ``state_dict``, ``epoch`` and ``val_auc``.

    Returns:
        One row per epoch with ``epoch``, ``train_loss``, ``val_auc``, ``lr``, ``seconds``
        and ``best`` (whether the checkpoint was updated).
    """
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["optimizer"]["lr"],
        weight_decay=cfg["optimizer"]["weight_decay"],
    )
    epochs = int(cfg["schedule"]["epochs"])
    steps = epochs * len(train_loader)
    warmup = int(cfg["schedule"]["warmup_epochs"]) * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_factor(s, warmup, steps)
    )
    aux_weight = float(cfg["loss"]["aux_weight"])
    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    history, best_auc = [], -math.inf
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, device, aux_weight
        )
        val_auc = float(roc_auc_score(val_labels, predict(model, val_loader, device)))
        is_best = val_auc > best_auc
        if is_best:
            best_auc = val_auc
            torch.save(
                {"state_dict": model.state_dict(), "epoch": epoch, "val_auc": val_auc},
                checkpoint,
            )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_auc": val_auc,
                "lr": optimizer.param_groups[0]["lr"],
                "seconds": time.time() - t0,
                "best": is_best,
            }
        )
    return pd.DataFrame(history)
