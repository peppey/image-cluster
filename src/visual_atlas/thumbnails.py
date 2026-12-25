"""Thumbnails, inhaltsadressiert (SHA-256) im Datenordner: identische Dateien teilen sich ein Thumbnail."""
from __future__ import annotations

import os
import uuid
from pathlib import Path

from PIL import Image

from .imaging import to_rgb


class ThumbnailStore:
    def __init__(self, root: Path, size: int = 320):
        self.root = Path(root)
        self.size = size

    def path_for(self, sha256: str) -> Path:
        return self.root / sha256[:2] / f"{sha256}.jpg"

    def exists(self, sha256: str) -> bool:
        return self.path_for(sha256).exists()

    def save_from(self, img: Image.Image, sha256: str) -> Path:
        dest = self.path_for(sha256)
        dest.parent.mkdir(parents=True, exist_ok=True)
        thumb = img.copy()
        thumb.thumbnail((self.size, self.size), Image.Resampling.LANCZOS)
        tmp = dest.with_suffix(f".{uuid.uuid4().hex}.tmp")  # eindeutig: parallele Worker, gleicher Inhalt
        to_rgb(thumb).save(tmp, "JPEG", quality=82, optimize=True)
        os.replace(tmp, dest)
        return dest

    def get_or_create(self, original_path: str, sha256: str) -> Path:
        """Erzeugt fehlende Thumbnails bei Bedarf (z. B. nach Löschen des Caches)."""
        dest = self.path_for(sha256)
        if not dest.exists():
            with Image.open(original_path) as img:
                img.draft("RGB", (self.size * 2, self.size * 2))
                self.save_from(img, sha256)
        return dest

    def remove(self, sha256: str) -> None:
        try:
            self.path_for(sha256).unlink()
        except OSError:
            pass


class PreviewStore(ThumbnailStore):
    """Größere Vorschau (z. B. für TIFF, die Browser nicht anzeigen können)."""

    def __init__(self, root: Path, size: int = 1600):
        super().__init__(root, size)
