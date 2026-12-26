"""CLIP/SigLIP über open_clip (optional: pip install 'visual-atlas[clip]'). Läuft komplett lokal."""
from __future__ import annotations

import hashlib
import inspect
import json
import logging
import enum
from pathlib import Path
from typing import Sequence
from urllib.parse import urlparse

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

    def shared_cache_identity(self) -> dict[str, str] | None:
        """Fingerprint loaded weights and the exact deterministic image transform."""
        if self._model is None or self._preprocess is None or not self._version or self._version == "unbekannt":
            return None
        try:
            digest = hashlib.sha256()
            digest.update(inspect.getsource(type(self).embed_images).encode("utf-8"))
            digest.update(inspect.getsource(l2_normalize).encode("utf-8"))
            import torch
            digest.update(str(torch.__version__).encode("ascii"))
            for name, tensor in sorted(self._model.state_dict().items()):
                value = tensor.detach().cpu().contiguous()
                digest.update(name.encode("utf-8"))
                digest.update(str(value.dtype).encode("ascii"))
                digest.update(json.dumps(list(value.shape), separators=(",", ":")).encode("ascii"))
                digest.update(value.numpy().tobytes())
            model_hash = digest.hexdigest()

            def encode_transform(value):
                if isinstance(value, enum.Enum):
                    return {"enum": f"{type(value).__module__}.{type(value).__qualname__}",
                            "name": value.name, "value": encode_transform(value.value)}
                if value is None or isinstance(value, (str, int, float, bool)):
                    return value
                if isinstance(value, (list, tuple)):
                    return [encode_transform(item) for item in value]
                if isinstance(value, dict):
                    return {str(key): encode_transform(item)
                            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
                if hasattr(value, "__dict__"):
                    fields = {}
                    for key, item in sorted(vars(value).items()):
                        if key.startswith("_") and key not in ("_transforms",):
                            continue
                        fields[key] = encode_transform(item)
                    return {"type": f"{type(value).__module__}.{type(value).__qualname__}",
                            "fields": fields}
                raise TypeError("Preprocessing kann nicht stabil serialisiert werden")

            raw_preprocess = json.dumps(encode_transform(self._preprocess), sort_keys=True,
                                        separators=(",", ":"), allow_nan=False)
            return {
                "model_hash": model_hash,
                "preprocessing": hashlib.sha256(raw_preprocess.encode("utf-8")).hexdigest(),
            }
        except (AttributeError, TypeError, ValueError, RuntimeError):
            # Unknown tensor/transform representation is not safe for sharing.
            return None

    def load_offline(self) -> None:
        """Lädt nur bereits lokal vorhandene Gewichte und einen lokalen Tokenizer."""
        if self._model is not None:
            return
        import open_clip

        config = open_clip.get_model_config(self.arch)
        if not config:
            raise RuntimeError("Modellkonfiguration nicht lokal verfügbar.")
        text_config = config.get("text_cfg")
        if (not text_config or text_config.get("hf_model_name")
                or text_config.get("hf_tokenizer_name")
                or text_config.get("tokenizer_type")
                or "siglip" in self.arch.lower()):
            raise RuntimeError("Dieser Tokenizer ist offline nicht unterstützt.")
        pretrained = open_clip.get_pretrained_cfg(self.arch, self.pretrained)
        if not pretrained:
            raise RuntimeError("Gewichtskonfiguration nicht lokal verfügbar.")
        weights = None
        hf_hub = pretrained.get("hf_hub")
        if hf_hub:
            from huggingface_hub import try_to_load_from_cache

            parts = hf_hub.rstrip("/").split("/")
            if len(parts) >= 2:
                repo_id = "/".join(parts[:2])
                filenames = ["/".join(parts[2:])] if len(parts) > 2 else [
                    "open_clip_model.safetensors", "open_clip_pytorch_model.bin"]
                for filename in filenames:
                    candidate = try_to_load_from_cache(repo_id, filename, cache_dir=self.cache_dir)
                    if isinstance(candidate, str) and Path(candidate).is_file():
                        weights = candidate
                        break
        url = pretrained.get("url")
        if not weights and url and self.cache_dir:
            candidate = Path(self.cache_dir) / Path(urlparse(url).path).name
            if candidate.is_file():
                weights = str(candidate)
        if not weights:
            raise RuntimeError("Modellgewichte sind nicht lokal vorhanden.")
        self._device = resolve_device(self.requested_device)
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.arch, pretrained=weights, device=self._device, cache_dir=self.cache_dir,
            pretrained_hf=False)
        model.eval()
        tokenizer = open_clip.get_tokenizer(self.arch)
        self._model, self._preprocess, self._tokenizer = model, preprocess, tokenizer
        self._version = f"open_clip {getattr(open_clip, '__version__', '?')}"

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
        self._dim = int(feats.shape[-1])
        return l2_normalize(feats.float().cpu().numpy())
