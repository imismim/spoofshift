"""Loading trained CNN checkpoints and scoring protocol manifests with them.

A checkpoint written by the training notebooks holds the weights of the epoch with the best
validation AUC, that epoch, the frozen threshold computed on validation, and the two configs
the model was built from, so evaluation never depends on the current config files.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from spoofshift.models.mobilenet import MobileNetPAD, build_model
from spoofshift.train.data import CropDataset, EvalTransform, make_loader
from spoofshift.train.loop import predict


def load_cnn(checkpoint: Path, device: torch.device) -> tuple[MobileNetPAD, dict]:
    """Rebuild a trained CNN from its checkpoint.

    Args:
        checkpoint: File written by the training notebook.
        device: Device for the model.

    Returns:
        The model in evaluation mode and the checkpoint dict without the weights
        (``epoch``, ``val_auc``, ``threshold``, ``common``, ``model_cfg``).

    Raises:
        KeyError: If the checkpoint has no threshold or configs (training not finished).
    """
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    for key in ("threshold", "common", "model_cfg"):
        if key not in ckpt:
            raise KeyError(
                f"{checkpoint} has no {key!r}; run the validation step first"
            )
    model = build_model(ckpt["common"], ckpt["model_cfg"])
    model.load_state_dict(ckpt["state_dict"])
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return model.to(device).eval(), meta


def score_manifest(
    model: MobileNetPAD,
    df: pd.DataFrame,
    crops_root: Path,
    input_cfg: dict,
    device: torch.device,
    batch_size: int,
    num_workers: int,
) -> np.ndarray:
    """Attack scores (logits) of the crops of a manifest, in row order.

    Args:
        model: Trained model in evaluation mode.
        df: Manifest rows with ``crop_path`` and ``label``.
        crops_root: Root folder of the crops.
        input_cfg: The ``input`` section of the config the model was trained with.
        device: Inference device.
        batch_size: Crops per batch.
        num_workers: Loader worker processes.

    Returns:
        One score per row of ``df``.
    """
    loader = make_loader(
        CropDataset(df, crops_root, EvalTransform(input_cfg)),
        batch_size,
        shuffle=False,
        seed=0,
        num_workers=num_workers,
    )
    return predict(model, loader, device)
