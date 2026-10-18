"""M4 features: frozen CLIP ViT-B/16 image embeddings of the face crops, cached on disk.

The CLIP image encoder is never trained. Every crop (already 224 x 224) is resized to the
encoder's input size, normalised with the CLIP statistics and mapped to the projected image
embedding (512-d), which is L2-normalised as in CLIP. Embeddings of a list of crops are
cached as one ``.npy`` file named by a hash of the model id and the ordered crop paths, so
the adapter can be trained and evaluated many times without running the encoder again.
There is no augmentation: with a frozen encoder the features are computed once.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.v2 import functional as F

from spoofshift.preprocess.pipeline import batched


class ClipEncoder:
    """Frozen CLIP image encoder.

    Args:
        model: A ``transformers.CLIPModel``.
        image_size: Input side of the vision encoder.
        mean: Per-channel normalisation mean (RGB).
        std: Per-channel normalisation standard deviation (RGB).
        device: Inference device.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        image_size: int,
        mean: list[float],
        std: list[float],
        device: torch.device,
    ) -> None:
        self.model = model.to(device).eval()
        self.image_size = image_size
        self.mean, self.std = list(mean), list(std)
        self.device = device

    @classmethod
    def from_pretrained(cls, model_id: str, device: torch.device) -> ClipEncoder:
        """Load a CLIP model and its normalisation statistics from the hub."""
        from transformers import CLIPImageProcessor, CLIPModel

        model = CLIPModel.from_pretrained(model_id)
        proc = CLIPImageProcessor.from_pretrained(model_id)
        size = int(model.config.vision_config.image_size)
        return cls(model, size, proc.image_mean, proc.image_std, device)

    def _prepare(self, image: Image.Image) -> torch.Tensor:
        """Resize and normalise one RGB image to a CHW float tensor."""
        x = F.to_dtype(F.pil_to_tensor(image), torch.float32, scale=True)
        x = F.resize(x, [self.image_size, self.image_size], antialias=True)
        return F.normalize(x, self.mean, self.std)

    @torch.no_grad()
    def encode(self, images: list[Image.Image]) -> np.ndarray:
        """L2-normalised projected embeddings of RGB images, ``(N, projection_dim)``."""
        x = torch.stack([self._prepare(im) for im in images]).to(self.device)
        pooled = self.model.vision_model(pixel_values=x).pooler_output
        emb = self.model.visual_projection(pooled)
        emb = torch.nn.functional.normalize(emb, dim=-1)
        return emb.float().cpu().numpy()


def clip_cache_key(model_id: str, crop_paths: list[str]) -> str:
    """Cache key: a hash of the model id and the ordered crop paths."""
    text = json.dumps({"model": model_id}) + "\n".join(crop_paths)
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def extract_clip_features(
    crop_paths: list[str],
    crops_root: Path,
    model_id: str,
    encoder: ClipEncoder | None,
    cache_dir: Path,
    batch_size: int,
) -> np.ndarray:
    """CLIP embeddings of a list of crops, read from or written to the cache.

    Args:
        crop_paths: Crop paths relative to ``crops_root``; rows follow their order.
        crops_root: Root folder of the crops.
        model_id: CLIP model id, part of the cache key.
        encoder: Encoder used on a cache miss; None to require a cache hit.
        cache_dir: Folder of ``clip_<key>.npy`` files.
        batch_size: Crops per encoder call.

    Returns:
        float32 matrix ``(len(crop_paths), projection_dim)``.

    Raises:
        FileNotFoundError: On a cache miss without an encoder.
    """
    cache_file = Path(cache_dir) / f"clip_{clip_cache_key(model_id, crop_paths)}.npy"
    if cache_file.exists():
        return np.load(cache_file)
    if encoder is None:
        raise FileNotFoundError(f"no cached CLIP features {cache_file.name}")
    chunks = []
    for batch in batched(crop_paths, batch_size):
        images = [Image.open(Path(crops_root) / p).convert("RGB") for p in batch]
        chunks.append(encoder.encode(images))
    feats = np.concatenate(chunks).astype(np.float32)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_file, feats)
    return feats
