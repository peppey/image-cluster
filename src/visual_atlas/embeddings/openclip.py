"""CLIP/SigLIP über open_clip (optional: pip install 'visual-atlas[clip]'). Läuft komplett lokal."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from .base import ImageEmbedder, ModelInfo, l2_normalize

log = logging.getLogger(__name__)

DEFAULT_ARCH = "ViT-B-32"
DEFAULT_PRETRAINED = "laion2b_s34b_b79k"


def is_available() -> bool:
    try:
        import importlib.util
        return all(importlib.util.find_spec(m) for m in ("torch", "open_clip"))
    except Exception:
        return False


def resolve_device(requested: str) -> str:
    import torch
    if requested in ("cuda", "mps") :
        ok = torch.cuda.is_available() if requested == "cuda" else torch.backends.mps.is_available()
        if not ok:
            log.warning("Gerät '%s' nicht verfügbar – Fallback auf CPU", requested)
            return "cpu"
        return requested
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    return "cpu"


class OpenClipEmbedder(ImageEmbedder):
    def __init__(self, arch: str = DEFAULT_ARCH, pretrained: str = DEFAULT_PRETRAINED,
                 device: str = "auto", cache_dir: Path | None = None):
        self.arch, self.pretrained = arch, pretrained
        self.requested_device = device
        self.cache_dir = str(cache_dir) if cache_dir else None
        self._model = self._preprocess = self._tokenizer = None
        self._dim: int | None = None
        self._device = "cpu"
        self._version = "unbekannt"

    @property
    def info(self) -> ModelInfo:
        return ModelInfo(f"open_clip:{self.arch}:{self.pretrained}", f"{self.arch} ({self.pretrained})",
                         self._version, "open_clip", self._dim, semantic=True, device=self._device)

    def load(self) -> None:
        if self._model is not None:
            return
        import open_clip
        import torch
        self._device = resolve_device(self.requested_device)
        log.info("Lade %s/%s auf %s", self.arch, self.pretrained, self._device)
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.arch, pretrained=self.pretrained, device=self._device, cache_dir=self.cache_dir)
        model.eval()
        self._model, self._preprocess = model, preprocess
        self._tokenizer = open_clip.get_tokenizer(self.arch)
        self._version = f"open_clip {getattr(open_clip, '__version__', '?')}"
        with torch.no_grad():
            self._dim = int(model.encode_image(
                preprocess(Image.new("RGB", (64, 64))).unsqueeze(0).to(self._device)).shape[-1])

    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        import torch
        self.load()
        batch = torch.stack([self._preprocess(i.convert("RGB")) for i in images]).to(self._device)
        with torch.no_grad():
            feats = self._model.encode_image(batch)
        return l2_normalize(feats.float().cpu().numpy())

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        import torch
        self.load()
        tokens = self._tokenizer(list(texts)).to(self._device)
        with torch.no_grad():
            feats = self._model.encode_text(tokens)
        return l2_normalize(feats.float().cpu().numpy())
