"""Anwendungskontext: verdrahtet Konfiguration, Datenbank und Dienste; verwaltet Speicherortwechsel."""
from __future__ import annotations

import logging
import logging.handlers
import os
import stat
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from . import storage
from .config import DEVICES, ConfigStore
from .db import Database, Repository
from .embeddings import create_embedder, resolve_model_key
from .errors import AtlasError, ConflictError, NotConfiguredError, NotFoundError, StorageError
from .shared_cache import SharedCache
from .sync import SyncService
from .thumbnails import PreviewStore, ThumbnailStore

log = logging.getLogger(__name__)


def _absolute_no_symlink_path(path: str, label: str) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute() or ".." in candidate.parts:
        raise AtlasError(f"Der Pfad für {label} muss absolut und ohne '..' angegeben werden.")
    candidate = Path(os.path.abspath(candidate))
    if candidate == Path(candidate.anchor):
        raise AtlasError(f"Der Dateisystem-Stamm kann nicht als {label} verwendet werden.")
    cursor = Path(candidate.anchor)
    for part in candidate.parts[1:]:
        cursor /= part
        if cursor.is_symlink():
            raise AtlasError(f"Symlinks im Pfad für {label} sind nicht erlaubt.")
    # Keep the user's lexical choice: resolving after the checks could follow a
    # symlink swapped in between and authorize a different cache directory.
    # SharedCache opens each component without following symlinks at use time.
    return candidate


def _paths_overlap(left: Path, right: Path) -> bool:
    return left == right or left in right.parents or right in left.parents


def _validated_cache_path(path: str, protected: list[tuple[Path, str]]) -> Path:
    cache = _absolute_no_symlink_path(path, "den gemeinsamen Cache")
    for protected_path, label in protected:
        try:
            resolved = protected_path.expanduser().resolve(strict=False)
        except (OSError, RuntimeError):
            raise AtlasError(f"Der Pfad für {label} kann nicht sicher geprüft werden.") from None
        if _paths_overlap(cache, resolved):
            raise AtlasError(f"Der gemeinsame Cache darf sich nicht mit {label} überschneiden.")
    return cache


if TYPE_CHECKING:
    from .faces import FaceStore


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
        self.store = store
        self._face_store: FaceStore | None = None
        self._face_store_snapshot: tuple[object, ...] | None = None
        self.sync = SyncService(
            self.repo, self.thumbs,
            lambda: create_embedder(store.config.model, store.config.device, root / "models"),
            cfg.batch_size, cfg.workers, face_factory=self.face_store,
            shared_cache_factory=self.shared_cache)

    def shared_cache(self) -> SharedCache | None:
        path = self.store.config.shared_cache_path
        if not path:
            return None
        protected = [(self.root, "dem lokalen Datenordner")]
        protected.extend((Path(source["path"]), "einer Bildquelle")
                         for source in self.repo.list_sources())
        validated = _validated_cache_path(path, protected)
        return SharedCache(validated, writer=self.store.config.shared_cache_writer)

    def face_store(self) -> FaceStore | None:
        """Lädt lokale Modelle erst nach explizitem Opt-in und prüft Dateirechte."""
        cfg = self.store.config
        if not cfg.face_enabled:
            return None
        self.check_face_permissions()
        if not cfg.face_yunet_path or not cfg.face_sface_path:
            raise AtlasError("Bitte YuNet und SFace erneut ausdrücklich importieren.")
        paths = (Path(cfg.face_yunet_path), Path(cfg.face_sface_path))
        try:
            from .faces import FaceStore, YuNetSFace, face_model_snapshot, verify_face_models
            if self._face_store is not None:
                if face_model_snapshot(self.root, *paths) == self._face_store_snapshot:
                    return self._face_store
                self._face_store = None
                self._face_store_snapshot = None
            verify_face_models(self.root, *paths)
            before = face_model_snapshot(self.root, *paths)
        except Exception:
            self._face_store = None
            self._face_store_snapshot = None
            raise AtlasError("Die lokalen Modelle sind nicht vertrauenswürdig registriert oder "
                             "konnten nicht geprüft werden. Bitte YuNet und SFace aus "
                             "vertrauenswürdiger Quelle erneut ausdrücklich importieren.") from None
        try:
            store = FaceStore(self.repo, YuNetSFace(*paths))
            after = face_model_snapshot(self.root, *paths)
            if before != after:
                raise ValueError("Modellgewichte während des Ladens geändert")
            self._face_store = store
            self._face_store_snapshot = after
        except Exception:
            raise AtlasError("Die lokalen YuNet- und SFace-Modelle konnten nicht geladen werden. "
                             "Bitte OpenCV prüfen und die Modelle erneut ausdrücklich importieren.") from None
        return self._face_store

    def check_face_permissions(self) -> None:
        if os.name != "posix":
            raise AtlasError("Die Gesichtsfunktion ist unter Windows nicht verfügbar, "
                             "weil die Zugriffsrechte derzeit nicht sicher geprüft werden können.")
        if self.root.is_symlink() or self.root.stat().st_uid != os.geteuid():
            raise AtlasError("Der Datenordner muss dem aktuellen Benutzer gehören und darf "
                             "kein symbolischer Link sein. Es wurden keine Rechte geändert.")
        if stat.S_IMODE(self.root.stat().st_mode) & 0o077:
            raise AtlasError("Der Datenordner darf nur für den aktuellen Benutzer zugänglich sein. "
                             "Bitte entferne Gruppen- und sonstige Zugriffsrechte selbst; "
                             "es wurden keine Rechte geändert.")
        for path in (self.db.path, Path(str(self.db.path) + "-wal"),
                     Path(str(self.db.path) + "-shm")):
            if path.exists():
                if (path.is_symlink() or path.stat().st_uid != os.geteuid()
                        or not stat.S_ISREG(path.stat().st_mode)
                        or path.stat().st_nlink != 1):
                    raise AtlasError("Die Datenbankdateien müssen dem aktuellen Benutzer gehören "
                                     "und dürfen keine symbolischen oder mehrfachen Links haben. "
                                     "Es wurden keine Rechte geändert.")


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
            if self.config.shared_cache_path:
                protected = [(dst, "dem neuen lokalen Datenordner")]
                if self._services:
                    protected.extend((Path(source["path"]), "einer Bildquelle")
                                     for source in self._services.repo.list_sources())
                _validated_cache_path(self.config.shared_cache_path, protected)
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
                        workers: int | None, shared_cache_path: str | None = None,
                        shared_cache_writer: bool | None = None) -> None:
        if self._services and self._services.sync.running:
            raise ConflictError("Einstellungen können während einer Synchronisation nicht geändert werden.")
        c = self.config
        cache_path = c.shared_cache_path
        if shared_cache_path is not None:
            requested = shared_cache_path.strip()
            cache_path = self._validate_cache_path(requested) if requested else None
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
        if shared_cache_path is not None:
            c.shared_cache_path = cache_path
        if shared_cache_writer is not None:
            c.shared_cache_writer = shared_cache_writer
        self.store.save()
        if self._services:
            sync = self._services.sync
            sync.batch_size, sync.workers = c.batch_size, c.workers

    # ----- Quellen -----
    def _validate_cache_path(self, path: str) -> str:
        protected: list[tuple[Path, str]] = []
        if self.config.storage_path:
            protected.append((Path(self.config.storage_path), "dem lokalen Datenordner"))
        if self._services:
            for source in self._services.repo.list_sources():
                protected.append((Path(source["path"]), "einer Bildquelle"))
        cache = _validated_cache_path(path, protected)
        return str(cache)

    def add_source(self, path: str, source_type: str = "local", source_id: str | None = None) -> int:
        p = os.path.abspath(os.path.expanduser(path))
        if not os.path.isdir(p):
            raise AtlasError(f"Ordner nicht erreichbar oder nicht vorhanden: {p}")
        if not os.access(p, os.R_OK | os.X_OK):
            raise AtlasError(f"Keine Leserechte für: {p}")
        storage_root = Path(self.config.storage_path or "").resolve() if self.config.storage_path else None
        cache_root = None
        if self.config.shared_cache_path:
            cache_root = Path(self._validate_cache_path(self.config.shared_cache_path))
            try:
                source_real = Path(p).resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise AtlasError("Der Bildquellpfad kann nicht sicher geprüft werden.") from exc
            if _paths_overlap(cache_root, source_real):
                raise AtlasError("Der gemeinsame Cache darf sich nicht mit einer Bildquelle überschneiden.")
        for s in self.s.repo.list_sources():
            q = s["path"]
            if p == q:
                raise AtlasError("Dieser Ordner ist bereits eine Bildquelle.")
            if p.startswith(q.rstrip(os.sep) + os.sep) or q.startswith(p.rstrip(os.sep) + os.sep):
                raise AtlasError(f"Der Ordner überschneidet sich mit der vorhandenen Quelle '{q}'.")
        if storage_root and (Path(p).resolve() == storage_root or storage_root in Path(p).resolve().parents):
            raise AtlasError("Der Datenordner der Anwendung kann keine Bildquelle sein.")
        kind = "shared" if source_type in ("shared", "nas") else "local"
        return self.s.repo.add_source(p, kind, source_id)

    def remove_source(self, source_id: int) -> None:
        with self._lock:
            service = self.s
            with service.sync._lock:
                if service.sync.running:
                    raise ConflictError("Während einer Synchronisation können keine Quellen entfernt werden.")
                if not service.repo.get_source(source_id):
                    raise NotFoundError("Quelle nicht gefunden.")
                for sha in service.repo.remove_source(source_id):  # nie Originale
                    service.thumbs.remove(sha)
                    service.previews.remove(sha)

    def model_status(self) -> dict:
        key = resolve_model_key(self.config.model)
        models = [dict(m) for m in self.s.repo.list_models()]
        current = next((m for m in models if m["id"] == key), None)
        return {"configured": self.config.model, "resolved": key, "device": self.config.device,
                "current": current, "models": models,
                "pending": self.s.repo.count_pending_embeddings(key),
                "semantic": key.startswith("open_clip:")}
