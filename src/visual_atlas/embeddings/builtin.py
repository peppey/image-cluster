"""Abhängigkeitsfreier Fallback: Farbverteilung (8x8 RGB). NICHT semantisch – nur für Tests/Offline-Start."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from PIL import Image

from .base import ImageEmbedder, ModelInfo, l2_normalize

MODEL_KEY = "builtin-color"


class BuiltinColorEmbedder(ImageEmbedder):
    @property
    def info(self) -> ModelInfo:
        return ModelInfo(MODEL_KEY, "Builtin Color 8x8", "1", "builtin", 192, semantic=False)

    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        vecs = []
        for img in images:
            small = img.convert("RGB").resize((8, 8), Image.Resampling.BOX)
            v = np.asarray(small, dtype=np.float32).reshape(-1) / 255.0
            vecs.append(v - v.mean())
        return l2_normalize(np.stack(vecs))
