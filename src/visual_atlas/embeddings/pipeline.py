"""Modellauswahl und Embedding-Pipeline (Batching, Wiederaufnahme, Fehlerisolierung)."""
from __future__ import annotations

import logging
import hashlib
import inspect
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from PIL import __version__ as pillow_version

from ..db import Repository
from ..imaging import load_for_embedding, to_rgb
from ..shared_cache import SharedCache, normalized_relative_path, sha256_source_file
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
        self.shared_cache: SharedCache | None = None
        self._cache_identity: dict[str, str] | None = None

    def _identity_for_cache(self) -> dict[str, str] | None:
        supplied = self.embedder.shared_cache_identity()
        info = self.embedder.info
        if not supplied or not info.dim or info.dim < 1:
            return None
        model_hash, model_preprocessing = supplied.get("model_hash"), supplied.get("preprocessing")
        if (not isinstance(model_hash, str) or len(model_hash) != 64
                or any(char not in "0123456789abcdef" for char in model_hash)
                or not isinstance(model_preprocessing, str) or len(model_preprocessing) != 64
                or any(char not in "0123456789abcdef" for char in model_preprocessing)
                or not isinstance(info.version, str) or not info.version):
            return None
        try:
            preprocessing_data = {
                "backend_preprocessing": model_preprocessing,
                "loader": inspect.getsource(load_for_embedding),
                "rgb_conversion": inspect.getsource(to_rgb),
                "pillow": pillow_version,
            }
            preprocessing = hashlib.sha256(json.dumps(
                preprocessing_data, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")).hexdigest()
        except (OSError, TypeError, ValueError):
            return None
        return {
            "model_id": info.id,
            "model_hash": model_hash,
            "preprocessing": preprocessing,
            "model_version": info.version,
            "dimensions": info.dim,
        }

    def _shared_source(self, image_id: int) -> tuple[str, str] | None:
        row = self.repo.db.conn().execute(
            """SELECT s.path, s.source_id FROM images i JOIN sources s ON s.id=i.source_id
               WHERE i.id=? AND s.source_type IN ('shared', 'nas')""", (image_id,)
        ).fetchone()
        if not row:
            return None
        return row["path"], row["source_id"]

    def _cached_vector(self, row, cache: SharedCache, identity: dict) -> np.ndarray | None:
        if not isinstance(row["sha256"], str) or len(row["sha256"]) != 64:
            return None
        source = self._shared_source(row["id"])
        if not source:
            return None
        source_root, stable_id = source
        try:
            relative_path = normalized_relative_path(row["path"], source_root)
            actual_hash = sha256_source_file(source_root, relative_path)
            if actual_hash != row["sha256"]:
                return None
            content = cache.get_embedding(
                identity["model_id"], identity["model_hash"], identity["preprocessing"],
                identity["model_version"], stable_id, relative_path, actual_hash,
                identity["dimensions"],
            )
            if content is None or sha256_source_file(source_root, relative_path) != actual_hash:
                return None
            vector = np.frombuffer(content, dtype="<f4").astype(np.float32, copy=True)
            if (vector.size != identity["dimensions"] or not np.isfinite(vector).all()
                    or not np.isclose(np.linalg.norm(vector), 1.0, rtol=1e-3, atol=1e-3)):
                return None
            return vector
        except Exception:
            return None

    def _publish_vector(self, row, vector: np.ndarray, cache: SharedCache,
                        identity: dict) -> None:
        if not isinstance(row["sha256"], str) or len(row["sha256"]) != 64:
            return
        source = self._shared_source(row["id"])
        if not source:
            return
        source_root, stable_id = source
        try:
            relative_path = normalized_relative_path(row["path"], source_root)
            actual_hash = sha256_source_file(source_root, relative_path)
            if actual_hash != row["sha256"]:
                return
            # Canonical little-endian float32 makes the object format portable.
            content = np.asarray(vector, dtype="<f4").tobytes()
            cache.put_embedding(
                identity["model_id"], identity["model_hash"], identity["preprocessing"],
                identity["model_version"], identity["dimensions"], stable_id,
                relative_path, actual_hash, content,
            )
        except Exception:
            log.debug("Shared-cache write unavailable; keeping local embedding", exc_info=True)

    def register_model(self) -> str:
        self.embedder.load()
        i = self.embedder.info
        self.repo.upsert_model(i.id, i.name, i.version, i.backend, i.dim or 0)
        return i.id

    def pending_count(self) -> int:
        return self.repo.count_pending_embeddings(self.embedder.info.id)

    def run(self, should_stop: Callable[[], bool], on_progress: Callable[[int, int, int], None],
            source_ids: Sequence[int] | None = None) -> tuple[int, int]:
        """Erzeugt fehlende Embeddings batchweise. Gibt (erzeugt, fehlerhaft) zurück.

        Jeder Batch wird sofort committed → Abbruch/Absturz verliert höchstens einen Batch.
        """
        model_id = self.register_model()
        if self.shared_cache is not None:
            try:
                self._cache_identity = self._identity_for_cache()
            except Exception:
                # A backend whose identity cannot be established must never
                # participate in cross-device reuse.
                self._cache_identity = None
        self.repo.reuse_embeddings(model_id, source_ids)
        total = self.repo.count_pending_embeddings(model_id, source_ids)
        done = failed = 0
        on_progress(0, total, 0)
        with ThreadPoolExecutor(self.workers) as pool:
            while not should_stop():
                rows = self.repo.pending_embeddings(model_id, self.batch_size, source_ids)
                if not rows:
                    break
                # Inhaltsgleiche Bilder innerhalb des Batches nur einmal einbetten
                groups: dict = {}
                for r in rows:
                    # Keep private files out of the work group whose result may
                    # be written to a shared source's cache.
                    is_shared = self._shared_source(r["id"]) is not None
                    key = (r["sha256"] or f"id:{r['id']}", is_shared)
                    groups.setdefault(key, []).append(r)
                pending_groups = []
                for group in groups.values():
                    cached = None
                    if self.shared_cache is not None and self._cache_identity is not None:
                        cached = self._cached_vector(group[0], self.shared_cache, self._cache_identity)
                    if cached is None:
                        pending_groups.append(group)
                    else:
                        ids = [r["id"] for r in group]
                        self.repo.store_embeddings(model_id, ids, np.repeat(cached[None, :], len(ids), axis=0))
                reps = [g[0] for g in pending_groups]
                loaded = list(pool.map(self._load, reps))
                ok, bad = [], []
                for g, (img, err) in zip(pending_groups, loaded):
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
                    if self.shared_cache is not None and self._cache_identity is not None:
                        for n, (group, _) in enumerate(ok):
                            for row in group:
                                self._publish_vector(
                                    row, vecs[n], self.shared_cache, self._cache_identity)
                    done += len(ids)
                self.repo.reuse_embeddings(model_id, source_ids)
                on_progress(min(total, done + failed), total, failed)
        return done, failed

    @staticmethod
    def _load(row):
        try:
            return load_for_embedding(row["path"]), None
        except Exception as exc:
            log.warning("Embedding: Bild nicht ladbar %s: %s", row["path"], exc)
            return None, f"Bild nicht ladbar: {exc}"
