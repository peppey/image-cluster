"""Anwendungskontext: verdrahtet Konfiguration, Datenbank und Dienste; verwaltet Speicherortwechsel."""
from __future__ import annotations

import logging
import logging.handlers
import os
import threading
from pathlib import Path

from . import storage
from .config import DEVICES, ConfigStore
from .db import Database, Repository
from .embeddings import create_embedder, resolve_model_key
from .errors import AtlasError, ConflictError, NotConfiguredError, NotFoundError, StorageError
from .sync import SyncService
from .thumbnails import PreviewStore, ThumbnailStore

log = logging.getLogger(__name__)


class Services:
    """Alles, was vom Speicherort abhängt."""

    def __init__(self, root: Path, store: ConfigStore):
        cfg = store.config
        self.root = root
        self.db = Database(root / storage.DB_NAME)
        self.repo = Repository(self.db)
        self.repo.mark_interrupted_runs()  # Absturz/Abbruch in vorheriger Sitzung
        self.thumbs = ThumbnailStore(root / "thumbnails", cfg.thumbnail_size)
        self.previews = PreviewStore(root / "previews")
        self.sync = SyncService(
            self.repo, self.thumbs,
            lambda: create_embedder(store.config.model, store.config.device, root / "models"),
            cfg.batch_size, cfg.workers)


class AppContext:
    def __init__(self, store: ConfigStore | None = None):
        self.store = store or ConfigStore()
        self._lock = threading.RLock()
        self._services: Services | None = None
        if self.store.config.storage_path:
            self._open(Path(self.store.config.storage_path))

    # ----- Zugriff -----
    @property
    def configured(self) -> bool:
        return self._services is not None

    @property
    def s(self) -> Services:
        if not self._services:
            raise NotConfiguredError("Es wurde noch kein Speicherort festgelegt.")
        return self._services

    @property
    def config(self):
        return self.store.config

    def _open(self, root: Path) -> None:
        try:
            storage.check_location(root, min_free_mb=0)
        except StorageError as exc:
            log.error("Gespeicherter Speicherort nicht nutzbar: %s", exc.message)
            self.location_error = exc.message
            self._services = None
            return
        storage.init_location(root)
        self._setup_file_logging(root)
        self._services = Services(root, self.store)
        self.location_error = None

    location_error: str | None = None

    @staticmethod
    def _setup_file_logging(root: Path) -> None:
        for h in list(logging.getLogger().handlers):
            if getattr(h, "_atlas", False):
                logging.getLogger().removeHandler(h)
        h = logging.handlers.RotatingFileHandler(root / "logs" / "visual_atlas.log", maxBytes=2_000_000,
                                                 backupCount=3, encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        h._atlas = True  # type: ignore[attr-defined]
        logging.getLogger().addHandler(h)

    def close(self) -> None:
        if self._services:
            self._services.sync.cancel()
            self._services.sync.wait(30)
            self._services.db.close()
            self._services = None

    # ----- Speicherort -----
    def check_storage(self, path: str) -> dict:
        return storage.check_location(path, min_free_mb=self.config.min_free_mb)

    def set_storage(self, path: str, mode: str) -> dict:
        """mode: new (leerer Ordner / Erststart) | migrate (Daten kopieren) | link (vorhandene Daten nutzen)."""
        with self._lock:
            if self._services and self._services.sync.running:
                raise ConflictError("Während einer Synchronisation kann der Speicherort nicht geändert werden.")
            dst = Path(path).expanduser()
            if mode not in ("new", "migrate", "link"):
                raise AtlasError("Unbekannter Modus.")
            old = Path(self.config.storage_path) if self.config.storage_path else None
            info = storage.check_location(dst, min_free_mb=self.config.min_free_mb, create=(mode != "link"))
            if mode == "link":
                storage.link_existing(dst)
            elif mode == "migrate":
                if not old or not self._services:
                    raise StorageError("Es gibt keinen bisherigen Speicherort zum Migrieren.")
                self.close()
                try:
                    storage.migrate(old, dst, self.config.min_free_mb)
                except BaseException:
                    self._open(old)  # bei Fehler läuft die App unverändert weiter
                    raise
            else:
                if info["has_data"]:
                    raise StorageError("Im Ordner liegen bereits Visual-Atlas-Daten. "
                                       "Wähle 'Vorhandene Daten verknüpfen'.")
                self.close()
            self.close()
            self.config.storage_path = str(dst.resolve())
            self.store.save()
            self._open(dst.resolve())
            if not self._services:
                raise StorageError(self.location_error or "Speicherort konnte nicht geöffnet werden.")
            return {"path": self.config.storage_path, "old_path": str(old) if old else None}

    def update_settings(self, device: str | None, model: str | None, batch_size: int | None,
                        workers: int | None) -> None:
        if self._services and self._services.sync.running:
            raise ConflictError("Einstellungen können während einer Synchronisation nicht geändert werden.")
        c = self.config
        if device is not None:
            if device not in DEVICES:
                raise AtlasError(f"Unbekanntes Gerät: {device}")
            c.device = device
        if model is not None:
            if model != "auto" and not (model == "builtin-color" or model.startswith("open_clip:")):
                raise AtlasError(f"Unbekanntes Modell: {model}")
            c.model = model
        if batch_size is not None:
            c.batch_size = max(1, min(512, batch_size))
        if workers is not None:
            c.workers = max(1, min(32, workers))
        self.store.save()
        if self._services:
            sync = self._services.sync
            sync.batch_size, sync.workers = c.batch_size, c.workers

    # ----- Quellen -----
    def add_source(self, path: str) -> int:
        p = os.path.abspath(os.path.expanduser(path))
        if not os.path.isdir(p):
            raise AtlasError(f"Ordner nicht erreichbar oder nicht vorhanden: {p}")
        if not os.access(p, os.R_OK | os.X_OK):
            raise AtlasError(f"Keine Leserechte für: {p}")
        storage_root = Path(self.config.storage_path or "").resolve() if self.config.storage_path else None
        for s in self.s.repo.list_sources():
            q = s["path"]
            if p == q:
                raise AtlasError("Dieser Ordner ist bereits eine Bildquelle.")
            if p.startswith(q.rstrip(os.sep) + os.sep) or q.startswith(p.rstrip(os.sep) + os.sep):
                raise AtlasError(f"Der Ordner überschneidet sich mit der vorhandenen Quelle '{q}'.")
        if storage_root and (Path(p).resolve() == storage_root or storage_root in Path(p).resolve().parents):
            raise AtlasError("Der Datenordner der Anwendung kann keine Bildquelle sein.")
        return self.s.repo.add_source(p)

    def remove_source(self, source_id: int) -> None:
        if self.s.sync.running:
            raise ConflictError("Während einer Synchronisation können keine Quellen entfernt werden.")
        if not self.s.repo.get_source(source_id):
            raise NotFoundError("Quelle nicht gefunden.")
        for sha in self.s.repo.remove_source(source_id):  # nur Thumbnails im Datenordner, nie Originale
            self.s.thumbs.remove(sha)
            self.s.previews.remove(sha)

    def model_status(self) -> dict:
        key = resolve_model_key(self.config.model)
        models = [dict(m) for m in self.s.repo.list_models()]
        current = next((m for m in models if m["id"] == key), None)
        return {"configured": self.config.model, "resolved": key, "device": self.config.device,
                "current": current, "models": models,
                "pending": self.s.repo.count_pending_embeddings(key),
                "semantic": key.startswith("open_clip:")}
