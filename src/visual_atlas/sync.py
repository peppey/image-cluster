"""Inkrementelle, idempotente, abbrechbare Synchronisation inkl. Embedding-Phase."""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Callable, Sequence

from PIL import Image

from .db import ImageRow, Repository, image_source_filter
from .embeddings import EmbeddingPipeline, ImageEmbedder
from .errors import ConflictError, FaceImageError
from .imaging import extract_metadata, sha256_file
from .scanner import FoundFile, is_under, scan_source
from .shared_cache import SharedCache
from .thumbnails import ThumbnailStore

log = logging.getLogger(__name__)
CHUNK = 64


@dataclass
class FaceSyncStats:
    status: str = "running"  # running | completed | partial | cancelled | failed
    total: int | None = None
    indexed: int = 0
    already_current: int = 0
    failed: int = 0
    retryable: int = 0
    errors: dict[str, int] = field(default_factory=dict)
    reason: str | None = None


@dataclass
class SyncStats:
    found: int = 0
    new: int = 0
    updated: int = 0
    skipped: int = 0
    failed: int = 0
    moved: int = 0
    duplicates: int = 0
    missing: int = 0
    embedded: int = 0
    unreachable: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    faces: FaceSyncStats | None = None


@dataclass
class SyncJob:
    id: int = 0
    state: str = "idle"  # idle | running | cancelling | completed | cancelled | failed
    phase: str = ""  # scanning | importing | embedding | faces
    done: int = 0
    total: int = 0
    source_index: int = 0
    source_total: int = 0
    sources_completed: int = 0
    message: str = ""
    started_at: float = 0.0
    finished_at: float = 0.0
    stats: SyncStats = field(default_factory=SyncStats)
    cancel: threading.Event = field(default_factory=threading.Event, repr=False)

    def snapshot(self) -> dict:
        d = {k: getattr(self, k) for k in ("id", "state", "phase", "done", "total", "message",
                                           "source_index", "source_total", "sources_completed",
                                           "started_at", "finished_at")}
        d["stats"] = asdict(self.stats)
        d["running"] = self.state in ("running", "cancelling")
        return d


@dataclass
class _Analysis:
    sha256: str | None = None
    meta: dict | None = None
    error: str | None = None


class SyncService:
    def __init__(self, repo: Repository, thumbs: ThumbnailStore,
                 embedder_factory: Callable[[], ImageEmbedder],
                 batch_size: int = 32, workers: int = 4,
                 face_factory: Callable | None = None,
                 shared_cache_factory: Callable[[], SharedCache | None] | None = None):
        self.repo, self.thumbs = repo, thumbs
        self.embedder_factory = embedder_factory
        self.batch_size, self.workers = batch_size, workers
        self.face_factory = face_factory
        self.shared_cache_factory = shared_cache_factory
        self.job = SyncJob()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.active_embedder: ImageEmbedder | None = None

    # ----- Steuerung -----
    @property
    def running(self) -> bool:
        return self.job.state in ("running", "cancelling")

    def start(self, source_ids: Sequence[int] | None = None, embed: bool = True) -> SyncJob:
        with self._lock:
            if self.running:
                raise ConflictError("Es läuft bereits eine Synchronisation.")
            sources = [s for s in self.repo.list_sources()
                       if source_ids is None or s["id"] in source_ids]
            self.job = SyncJob(state="running", phase="scanning", source_total=len(sources),
                               started_at=time.time())
            self._thread = threading.Thread(target=self.run, args=(self.job, source_ids, embed, sources),
                                            name="sync", daemon=True)
            self._thread.start()
            return self.job

    def cancel(self) -> None:
        if self.running:
            self.job.state = "cancelling"
            self.job.cancel.set()

    def wait(self, timeout: float | None = None) -> None:
        if self._thread:
            self._thread.join(timeout)

    # ----- Ablauf -----
    def run(self, job: SyncJob, source_ids: Sequence[int] | None = None, embed: bool = True,
            selected_sources: Sequence | None = None) -> SyncJob:
        run_id = self.repo.start_run()
        state = "completed"
        try:
            sources = (list(selected_sources) if selected_sources is not None else
                       [s for s in self.repo.list_sources()
                        if source_ids is None or s["id"] in source_ids])
            job.source_total = len(sources)
            # [] is the existing embeddings-only rebuild: no scan, process all pending.
            # A nonempty selection scopes all phases to the selected sources.
            scope = tuple(s["id"] for s in sources) if source_ids else None
            for index, s in enumerate(sources, 1):
                if job.cancel.is_set():
                    break
                job.source_index = index
                self._sync_source(job, s["id"], s["path"], scope)
                if not job.cancel.is_set():
                    job.sources_completed = index
            if embed and not job.cancel.is_set():
                self._embed(job, scope)
            if self.face_factory and not job.cancel.is_set():
                self._faces(job, scope)
            if job.cancel.is_set():
                state = "cancelled"
        except FaceIndexError as exc:
            self._face_failure(job, exc.reason)
            state = "failed"
        except Exception as exc:  # noqa: BLE001 – Job darf nie still sterben
            log.exception("Synchronisation fehlgeschlagen")
            state, job.message = "failed", f"Synchronisation fehlgeschlagen: {exc}"
        job.finished_at = time.time()
        job.state = state
        if state == "completed":
            if job.stats.faces is not None and job.stats.faces.failed:
                job.message = "Synchronisation abgeschlossen mit Fehlern bei einzelnen Gesichtsbildern."
            else:
                job.message = "Synchronisation abgeschlossen"
        elif state == "cancelled":
            job.message = "Abgebrochen – beim nächsten Start wird fortgesetzt"
        try:
            self.repo.finish_run(run_id, state, json.dumps(asdict(job.stats)))
        except sqlite3.Error:
            if job.phase != "faces":
                raise
            # Auch ein Fehler beim Speichern der Laufstatistik darf keine
            # vertraulichen Dateipfade oder DB-Details ausgeben.
            self._face_failure(job, "database")
            job.state = "failed"
        return job

    def _sync_source(self, job: SyncJob, source_id: int, root: str,
                     source_ids: Sequence[int] | None = None) -> None:
        st = job.stats
        job.phase, job.done, job.total, job.message = "scanning", 0, 0, f"Durchsuche {root}"
        scan = scan_source(root, job.cancel.is_set)
        if not scan.reachable:
            # Wichtig: unerreichbar ≠ gelöscht → nichts als fehlend markieren
            st.unreachable.append(root)
            st.warnings.append(f"Quelle nicht erreichbar: {root} ({scan.error or 'unbekannter Fehler'})")
            log.warning("Quelle nicht erreichbar: %s (%s)", root, scan.error)
            return
        if job.cancel.is_set():
            return
        known = self.repo.images_of_source(source_id)
        found_paths = {f.path for f in scan.files}
        st.found += len(scan.files)
        if scan.unreadable_dirs:
            st.warnings.append(f"{len(scan.unreadable_dirs)} Ordner/Einträge in {root} nicht lesbar")

        todo: list[tuple[FoundFile, ImageRow | None]] = []
        with self.repo.db.tx() as c:
            for f in scan.files:
                row = known.get(f.path)
                if row and row.size == f.size and row.mtime_ns == f.mtime_ns:
                    if row.status == "error":
                        st.failed += 1
                    else:
                        if row.status == "missing":  # Datei ist zurück, unverändert
                            self.repo.set_status(c, [row.id], "available")
                        st.skipped += 1
                else:
                    todo.append((f, row))

        # Bekannte, aber nicht mehr gefundene Dateien → Kandidaten für Verschiebung/Fehlend
        unseen = [r for p, r in known.items() if p not in found_paths and r.status != "error"]
        unseen_by_sha: dict[str, list[ImageRow]] = {}
        for r in unseen:
            if r.sha256:
                unseen_by_sha.setdefault(r.sha256, []).append(r)

        job.phase, job.done, job.total = "importing", len(scan.files) - len(todo), len(scan.files)
        job.message = f"Importiere {root}"
        with ThreadPoolExecutor(self.workers) as pool:
            for i in range(0, len(todo), CHUNK):
                if job.cancel.is_set():
                    return
                chunk = todo[i:i + CHUNK]
                results = list(pool.map(lambda t: self._analyze(t[0], t[1]), chunk))
                with self.repo.db.tx() as c:
                    for (f, row), res in zip(chunk, results):
                        self._apply(c, source_id, f, row, res, unseen_by_sha, st, source_ids)
                job.done += len(chunk)

        # Erst nach vollständigem, unabgebrochenem Durchlauf als fehlend markieren
        gone = [r for r in unseen_by_sha_flat(unseen, unseen_by_sha)
                if r.status == "available" and not is_under(r.path, scan.unreadable_dirs)]
        if gone:
            with self.repo.db.tx() as c:
                self.repo.set_status(c, [r.id for r in gone], "missing")
            st.missing += len(gone)
        self.repo.touch_source_synced(source_id)

    def _analyze(self, f: FoundFile, row: ImageRow | None) -> _Analysis:
        try:
            sha = sha256_file(f.path)
            with Image.open(f.path) as img:
                meta = extract_metadata(img)
                if not self.thumbs.exists(sha):
                    img.draft("RGB", (self.thumbs.size * 2, self.thumbs.size * 2))
                    self.thumbs.save_from(img, sha)
            return _Analysis(sha, meta)
        except Exception as exc:  # noqa: BLE001
            log.warning("Import fehlgeschlagen: %s (%s)", f.path, exc)
            return _Analysis(error=f"{type(exc).__name__}: {exc}")

    def _apply(self, c, source_id: int, f: FoundFile, row: ImageRow | None, res: _Analysis,
               unseen_by_sha: dict[str, list[ImageRow]], st: SyncStats,
               source_ids: Sequence[int] | None = None) -> None:
        name = os.path.basename(f.path)
        if res.error:
            if row:
                self.repo.update_image(c, row.id, size=f.size, mtime_ns=f.mtime_ns, meta=None,
                                       sha256=None, status="error", error=res.error)
            else:
                self.repo.insert_image(c, source_id, f.path, name, f.size, f.mtime_ns, None, None,
                                       "error", res.error)
            st.failed += 1
            return

        if row:  # bekannter Pfad, Größe/mtime geändert
            if row.sha256 == res.sha256 and row.status != "error":
                self.repo.touch_image(c, row.id, f.size, f.mtime_ns)  # nur Zeitstempel geändert
                st.skipped += 1
            else:
                self.repo.update_image(c, row.id, size=f.size, mtime_ns=f.mtime_ns, meta=res.meta,
                                       sha256=res.sha256)
                self.repo.delete_embeddings_for_image(c, row.id)  # Inhalt neu → neu einbetten
                sibling = self.repo.find_available_by_sha(res.sha256)
                if sibling and sibling != row.id:
                    self.repo.copy_embeddings(c, sibling, row.id)
                st.updated += 1
            return

        # Neuer Pfad: Verschiebung/Umbenennung? (gleicher Hash wie eine verschwundene Datei)
        moved = None
        cands = unseen_by_sha.get(res.sha256 or "")
        if cands:
            moved = cands.pop()
        else:
            moved = self.repo.find_missing_by_sha(res.sha256, source_ids)
        if moved:
            self.repo.update_image(c, moved.id, size=f.size, mtime_ns=f.mtime_ns, meta=res.meta,
                                   sha256=res.sha256, path=f.path, filename=name, source_id=source_id)
            st.moved += 1
            return

        new_id = self.repo.insert_image(c, source_id, f.path, name, f.size, f.mtime_ns, res.meta, res.sha256)
        sibling = self.repo.find_available_by_sha(res.sha256)
        if sibling and sibling != new_id:  # Duplikat: Embedding wiederverwenden statt neu berechnen
            self.repo.copy_embeddings(c, sibling, new_id)
            st.duplicates += 1
        st.new += 1

    def _embed(self, job: SyncJob, source_ids: Sequence[int] | None = None) -> None:
        pipeline = EmbeddingPipeline(self.repo, self.embedder_factory(), self.batch_size, self.workers)
        if self.shared_cache_factory is not None:
            try:
                pipeline.shared_cache = self.shared_cache_factory()
            except Exception:
                # The shared cache is optional. Its unavailability must not
                # prevent local embedding work or synchronization.
                log.warning("Shared cache unavailable; continuing with local embeddings", exc_info=True)
        self.active_embedder = None
        job.phase, job.done, job.total, job.message = "embedding", 0, 0, "Lade Embedding-Modell …"

        def progress(done: int, total: int, failed: int) -> None:
            job.done, job.total = done, total
            job.message = "Erzeuge Embeddings"

        done, failed = pipeline.run(job.cancel.is_set, progress, source_ids)
        self.active_embedder = pipeline.embedder
        job.stats.embedded += done
        job.stats.failed += failed

    def _face_failure(self, job: SyncJob, reason: str) -> None:
        if job.stats.faces is None:
            job.stats.faces = FaceSyncStats()
            job.done, job.total = 0, 0
        job.phase = "faces"
        job.stats.faces.status = "failed"
        job.stats.faces.reason = reason
        job.message = FaceIndexError.MESSAGES[reason]

    def _checked_face_store(self):
        try:
            return self.face_factory()
        except sqlite3.Error:
            raise FaceIndexError("database") from None
        except Exception:
            raise FaceIndexError("configuration") from None

    def _faces(self, job: SyncJob, source_ids: Sequence[int] | None = None) -> None:
        try:
            store = self._checked_face_store()
            if store is None:
                return
            stats = job.stats.faces = FaceSyncStats()
            job.phase, job.done, job.total = "faces", 0, 0
            job.message = "Indexiere Gesichter"
            scope, args = image_source_filter(source_ids)
            rows = self.repo.db.conn().execute(
                """SELECT i.id FROM images i LEFT JOIN face_scans s ON s.image_id=i.id
                   WHERE i.status='available' AND i.sha256 IS NOT NULL
                     AND (s.image_id IS NULL OR s.image_sha<>i.sha256 OR s.model_hash<>?)
                   """ + scope + " ORDER BY i.id", (store.model_hash, *args)).fetchall()
            stats.total = job.total = len(rows)
            for row in rows:
                if job.cancel.is_set():
                    break
                current = self._checked_face_store()
                if current is None:
                    raise FaceIndexError("disabled")
                if current is not store:
                    raise FaceIndexError("configuration")
                try:
                    if store.index_image(row["id"]):
                        stats.indexed += 1
                    else:
                        stats.already_current += 1
                except FaceImageError as exc:
                    # Nur explizit als Bilddateifehler klassifizierte Fehler
                    # überspringen, nie Modell-/DB-/Integritätsfehler.
                    stats.failed += 1
                    stats.retryable += 1
                    stats.errors[exc.reason] = stats.errors.get(exc.reason, 0) + 1
                job.done += 1
            stats.status = ("cancelled" if job.cancel.is_set() else
                            "partial" if stats.failed else "completed")
        except FaceIndexError:
            raise
        except sqlite3.Error:
            raise FaceIndexError("database") from None
        except Exception:
            # Keine Modell-, Bild- oder Pfad-Daten in Logs oder Jobmeldungen.
            raise FaceIndexError("analysis") from None


class FaceIndexError(Exception):
    MESSAGES = {
        "configuration": ("Gesichtsindexierung fehlgeschlagen. Bitte die lokalen Modelle, "
                          "Einstellungen und Dateizugriffsrechte prüfen."),
        "disabled": ("Gesichtsindexierung gestoppt. Die Gesichtserkennung ist ausgeschaltet."),
        "database": ("Gesichtsindexierung fehlgeschlagen. Der lokale Index konnte nicht "
                     "gelesen oder gespeichert werden."),
        "analysis": ("Gesichtsindexierung fehlgeschlagen. Die lokale Analyse konnte nicht "
                     "sicher fortgesetzt werden. Bitte Modell und Einstellungen prüfen."),
    }

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(self.MESSAGES[reason])


def unseen_by_sha_flat(unseen: list[ImageRow], by_sha: dict[str, list[ImageRow]]) -> list[ImageRow]:
    """Verbleibende Kandidaten: unseen ohne Hash plus jene, die nicht als Verschiebung verbraucht wurden."""
    remaining_ids = {r.id for lst in by_sha.values() for r in lst}
    return [r for r in unseen if not r.sha256 or r.id in remaining_ids]
