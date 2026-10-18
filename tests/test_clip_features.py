"""Tests for spoofshift.models.clip_features with a tiny random CLIP (no download)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from spoofshift.models import clip_features as cf


@pytest.fixture(scope="module")
def encoder() -> cf.ClipEncoder:
    """A randomly initialised CLIP with a 32 px vision encoder and 16-d projection."""
    from transformers import CLIPConfig, CLIPModel

    cfg = CLIPConfig(
        text_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "vocab_size": 100,
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 32,
            "patch_size": 16,
        },
        projection_dim=16,
    )
    torch.manual_seed(0)
    return cf.ClipEncoder(CLIPModel(cfg), 32, [0.5] * 3, [0.5] * 3, torch.device("cpu"))


def _crops(root: Path, n: int) -> list[str]:
    """Save n random 64 px crops and return their relative paths."""
    rng = np.random.default_rng(0)
    paths = []
    for i in range(n):
        rel = f"ds/{i}.png"
        (root / "ds").mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 256, (64, 64, 3), np.uint8)).save(root / rel)
        paths.append(rel)
    return paths


def test_encode_is_normalised(encoder: cf.ClipEncoder) -> None:
    """Embeddings have the projection size and unit length."""
    images = [Image.fromarray(np.full((64, 64, 3), v, np.uint8)) for v in (0, 128, 255)]
    emb = encoder.encode(images)
    assert emb.shape == (3, 16) and emb.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1.0, rtol=1e-5)


def test_extract_uses_cache(encoder: cf.ClipEncoder, tmp_path: Path) -> None:
    """The second call reads the cache; batching does not change the features."""
    paths = _crops(tmp_path / "crops", 5)
    cache = tmp_path / "cache"
    a = cf.extract_clip_features(paths, tmp_path / "crops", "tiny", encoder, cache, 2)
    assert a.shape == (5, 16)
    b = cf.extract_clip_features(paths, tmp_path / "crops", "tiny", None, cache, 2)
    np.testing.assert_array_equal(a, b)
    c = cf.extract_clip_features(paths, tmp_path / "crops", "tiny-2", encoder, cache, 5)
    np.testing.assert_allclose(a, c, atol=1e-5)
    assert len(list(cache.glob("clip_*.npy"))) == 2


def test_extract_cache_miss_without_encoder(tmp_path: Path) -> None:
    """Without an encoder a cache miss is an error."""
    with pytest.raises(FileNotFoundError):
        cf.extract_clip_features(["x.png"], tmp_path, "m", None, tmp_path, 4)


def test_cache_key_depends_on_model_and_order() -> None:
    """The key changes with the model id and the order of paths."""
    k = cf.clip_cache_key("m", ["a", "b"])
    assert k != cf.clip_cache_key("n", ["a", "b"])
    assert k != cf.clip_cache_key("m", ["b", "a"])
