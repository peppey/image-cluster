"""Embedding-Schnittstelle. Bilder werden ausschließlich lokal verarbeitet."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from PIL import Image


class TextSearchNotSupported(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelInfo:
    id: str  # stabiler Schlüssel, z. B. "open_clip:ViT-B-32:laion2b_s34b_b79k"
    name: str
    version: str
    backend: str
    dim: int | None  # erst nach dem Laden bekannt
    semantic: bool  # True = Bild/Text im gemeinsamen Raum (für Freitextsuche geeignet)
    device: str = "cpu"


class ImageEmbedder(ABC):
    @property
    @abstractmethod
    def info(self) -> ModelInfo: ...

    def load(self) -> None:
        """Lädt Gewichte (teuer). Wird vor der ersten Nutzung aufgerufen."""

    def shared_cache_identity(self) -> dict[str, str] | None:
        """Return verifiable implementation identity, or disable shared reuse.

        Backends must include actual weights and their model preprocessing. The
        pipeline adds its own image-loading preprocessing identity.
        """
        return None

    @abstractmethod
    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Gibt L2-normalisierte float32-Matrix [n, dim] zurück."""

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Für spätere semantische Suche (Text im selben Raum wie die Bilder)."""
        raise TextSearchNotSupported(f"{self.info.name} unterstützt keine Textsuche")


def l2_normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.maximum(n, 1e-12)
