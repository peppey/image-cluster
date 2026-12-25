"""Modellauswahl und Embedding-Pipeline (Batching, Wiederaufnahme, Fehlerisolierung)."""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from ..db import Repository
from ..imaging import load_for_embedding
from . import openclip
from .base import ImageEmbedder
from .builtin import MODEL_KEY as BUILTIN_KEY, BuiltinColorEmbedder

log = logging.getLogger(__name__)


def resolve_model_key(model: str) -> str:
    if model == "auto":
        return (f"open_clip:{openclip.DEFAULT_ARCH}:{openclip.DEFAULT_PRETRAINED}"
                if openclip.is_available() else BUILTIN_KEY)
    return model


def create_embedder(model: str, device: str, models_dir: Path | None) -> ImageEmbedder:
    key = resolve_model_key(model)
    if key == BUILTIN_KEY:
        return BuiltinColorEmbedder()
    if key.startswith("open_clip:"):
        if not openclip.is_available():
            raise RuntimeError("Für CLIP wird 'torch' und 'open_clip_torch' benötigt: "
                               "pip install 'visual-atlas[clip]'")
        _, arch, pretrained = key.split(":", 2)
        return openclip.OpenClipEmbedder(arch, pretrained, device, models_dir)
    raise ValueError(f"Unbekanntes Modell: {model}")


class EmbeddingPipeline:
    def __init__(self, repo: Repository, embedder: ImageEmbedder, batch_size: int = 32, workers: int = 4):
        self.repo, self.embedder = repo, embedder
        self.batch_size, self.workers = max(1, batch_size), max(1, workers)

    def register_model(self) -> str:
        self.embedder.load()
        i = self.embedder.info
        self.repo.upsert_model(i.id, i.name, i.version, i.backend, i.dim or 0)
        return i.id

    def pending_count(self) -> int:
        return self.repo.count_pending_embeddings(self.embedder.info.id)

    def run(self, should_stop: Callable[[], bool], on_progress: Callable[[int, int, int], None]) -> tuple[int, int]:
        """Erzeugt fehlende Embeddings batchweise. Gibt (erzeugt, fehlerhaft) zurück.

        Jeder Batch wird sofort committed → Abbruch/Absturz verliert höchstens einen Batch.
        """
        model_id = self.register_model()
        self.repo.reuse_embeddings(model_id)
        total = self.repo.count_pending_embeddings(model_id)
        done = failed = 0
        on_progress(0, total, 0)
        with ThreadPoolExecutor(self.workers) as pool:
            while not should_stop():
                rows = self.repo.pending_embeddings(model_id, self.batch_size)
                if not rows:
                    break
                # Inhaltsgleiche Bilder innerhalb des Batches nur einmal einbetten
                groups: dict = {}
                for r in rows:
                    groups.setdefault(r["sha256"] or f"id:{r['id']}", []).append(r)
                reps = [g[0] for g in groups.values()]
                loaded = list(pool.map(self._load, reps))
                ok, bad = [], []
                for g, (img, err) in zip(groups.values(), loaded):
                    (ok if img is not None else bad).append((g, img if img is not None else err))
                if bad:
                    with self.repo.db.tx() as c:
                        for g, err in bad:
                            self.repo.set_status(c, [r["id"] for r in g], "error", err)
                    failed += sum(len(g) for g, _ in bad)
                if ok:
                    vecs = self.embedder.embed_images([img for _, img in ok])
                    ids, idx = [], []
                    for n, (g, _) in enumerate(ok):
                        ids += [r["id"] for r in g]
                        idx += [n] * len(g)
                    self.repo.store_embeddings(model_id, ids, vecs[idx])
                    done += len(ids)
                self.repo.reuse_embeddings(model_id)
                on_progress(min(total, done + failed), total, failed)
        return done, failed

    @staticmethod
    def _load(row):
        try:
            return load_for_embedding(row["path"]), None
        except Exception as exc:
            log.warning("Embedding: Bild nicht ladbar %s: %s", row["path"], exc)
            return None, f"Bild nicht ladbar: {exc}"
