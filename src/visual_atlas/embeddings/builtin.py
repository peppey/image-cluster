"""Abhängigkeitsfreier Fallback: Farbverteilung (8x8 RGB). NICHT semantisch – nur für Tests/Offline-Start."""
from __future__ import annotations

import hashlib
import inspect
import json
from typing import Sequence

import numpy as np
from PIL import Image

from .base import ImageEmbedder, ModelInfo, l2_normalize

MODEL_KEY = "builtin-color"


class BuiltinColorEmbedder(ImageEmbedder):
    @property
    def info(self) -> ModelInfo:
        return ModelInfo(MODEL_KEY, "Builtin Color 8x8", "1", "builtin", 192, semantic=False)

    def shared_cache_identity(self) -> dict[str, str]:
        implementation = (inspect.getsource(type(self).embed_images)
                          + inspect.getsource(l2_normalize))
        digest = hashlib.sha256(implementation.encode("utf-8")).hexdigest()
        preprocessing = json.dumps(
            {"resize": [8, 8], "resampling": "BOX", "color": "RGB",
             "normalization": "subtract-mean,l2", "implementation": digest},
            sort_keys=True, separators=(",", ":"),
        )
        return {
            "model_hash": digest,
            "preprocessing": hashlib.sha256(preprocessing.encode("utf-8")).hexdigest(),
        }

    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        vecs = []
        for img in images:
            small = img.convert("RGB").resize((8, 8), Image.Resampling.BOX)
            v = np.asarray(small, dtype=np.float32).reshape(-1) / 255.0
            vecs.append(v - v.mean())
        return l2_normalize(np.stack(vecs))
