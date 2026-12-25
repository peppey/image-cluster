from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from visual_atlas.config import ConfigStore
from visual_atlas.app import AppContext
from visual_atlas.embeddings.base import ImageEmbedder, ModelInfo, l2_normalize


class CountingEmbedder(ImageEmbedder):
    """Zählt Embedding-Aufrufe, um Idempotenz zu prüfen."""

    def __init__(self):
        self.images_embedded = 0
        self.batches: list[int] = []

    @property
    def info(self):
        return ModelInfo("test:model", "Test", "1", "test", 4, semantic=False)

    def embed_images(self, images):
        self.images_embedded += len(images)
        self.batches.append(len(images))
        return l2_normalize(np.array([np.asarray(i.resize((2, 2))).reshape(-1)[:4] + 1 for i in images]))


def make_image(path: Path, color=(200, 30, 30), size=(40, 30), fmt=None, exif_date: str | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color)
    kwargs = {}
    if exif_date:
        exif = Image.Exif()
        exif.get_ifd(0x8769)[0x9003] = exif_date
        kwargs["exif"] = exif
    img.save(path, fmt, **kwargs)
    return path


@pytest.fixture
def embedder():
    return CountingEmbedder()


@pytest.fixture
def ctx(tmp_path, embedder, monkeypatch):
    monkeypatch.setattr("visual_atlas.app.create_embedder", lambda *a, **k: embedder)
    c = AppContext(ConfigStore(tmp_path / "cfg"))
    c.set_storage(str(tmp_path / "data"), "new")
    c.config.batch_size = 4
    c.s.sync.batch_size = 4
    yield c
    c.close()


@pytest.fixture
def photos(tmp_path):
    root = tmp_path / "photos"
    root.mkdir()
    return root


def run_sync(ctx, **kw):
    job = ctx.s.sync.start(**kw)
    ctx.s.sync.wait(60)
    return ctx.s.sync.job
