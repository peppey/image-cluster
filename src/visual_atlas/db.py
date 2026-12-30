"""SQLite-Datenhaltung: Schema, Verbindungen und Repository-Methoden."""
from __future__ import annotations

import sqlite3
import threading
import time
import json
import re
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np

from .errors import AtlasError

SCHEMA_VERSION = 5

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sources (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    path         TEXT NOT NULL UNIQUE,
    added_at     TEXT NOT NULL,
    last_sync_at TEXT,
    source_type  TEXT NOT NULL DEFAULT 'local',
    source_id    TEXT
);
CREATE TABLE IF NOT EXISTS images (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id    INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    path         TEXT NOT NULL UNIQUE,
    filename     TEXT NOT NULL,
    size         INTEGER NOT NULL,
    mtime_ns     INTEGER NOT NULL,
    width        INTEGER,
    height       INTEGER,
    format       TEXT,
    sha256       TEXT,
    taken_at     TEXT,      -- ISO-8601 aus EXIF; NULL = unbekannt (nie aus mtime abgeleitet)
    taken_year   INTEGER,   -- NULL = unbekannt
    imported_at  TEXT NOT NULL,
    updated_at   TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'available',  -- available | missing | error
    error        TEXT
);
CREATE INDEX IF NOT EXISTS idx_images_sha ON images(sha256);
CREATE INDEX IF NOT EXISTS idx_images_year ON images(taken_year);
CREATE INDEX IF NOT EXISTS idx_images_taken ON images(taken_at);
CREATE INDEX IF NOT EXISTS idx_images_source ON images(source_id, status);
CREATE TABLE IF NOT EXISTS models (
    id         TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    version    TEXT NOT NULL,
    backend    TEXT NOT NULL,
    dim        INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    image_id   INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    model_id   TEXT NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    dim        INTEGER NOT NULL,
    vector     BLOB NOT NULL,   -- float32, L2-normalisiert
    created_at TEXT NOT NULL,
    PRIMARY KEY (image_id, model_id)
);
CREATE INDEX IF NOT EXISTS idx_emb_model ON embeddings(model_id);
CREATE TABLE IF NOT EXISTS cluster_layouts (
    model_id       TEXT PRIMARY KEY,
    fingerprint    TEXT NOT NULL,
    clusters_json  TEXT NOT NULL,
    computed_at    TEXT NOT NULL,
    diagnostics_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS cluster_points (
    model_id   TEXT NOT NULL,
    image_id   INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    cluster_id TEXT,
    x          REAL,
    y          REAL,
    assigned   INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (model_id, image_id)
);
CREATE INDEX IF NOT EXISTS idx_cluster_points_group ON cluster_points(model_id, cluster_id);
CREATE TABLE IF NOT EXISTS sync_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    state       TEXT NOT NULL,   -- running | completed | cancelled | failed | interrupted
    stats_json  TEXT
);
"""


def image_source_filter(source_ids: Sequence[int] | None) -> tuple[str, tuple[int, ...]]:
    """SQL predicate for alias i; None means all sources, empty means no sources."""
    if source_ids is None:
        return "", ()
    ids = tuple(source_ids)
    if not ids:
        return " AND 0", ()
    return " AND i.source_id IN (" + ",".join("?" for _ in ids) + ")", ids


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())


def _compare_casefolded(left: str, right: str) -> int:
    a, b = left.casefold(), right.casefold()
    return (a > b) - (a < b)


@dataclass(frozen=True)
class ImageRow:
    id: int
    source_id: int
    path: str
    size: int
    mtime_ns: int
    sha256: str | None
    status: str


class Database:
    """Thread-lokale Verbindungen (WAL). Schreibzugriffe laufen über `tx()`."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._local = threading.local()
        self._conns: list[sqlite3.Connection] = []
        self._lock = threading.Lock()
        self.conn().executescript(SCHEMA)
        columns = {row["name"] for row in self.conn().execute("PRAGMA table_info(cluster_points)")}
        if "assigned" not in columns:
            self.conn().execute(
                "ALTER TABLE cluster_points ADD COLUMN assigned INTEGER NOT NULL DEFAULT 0"
            )
        layout_columns = {row["name"] for row in self.conn().execute(
            "PRAGMA table_info(cluster_layouts)"
        )}
        if "diagnostics_json" not in layout_columns:
            self.conn().execute(
                "ALTER TABLE cluster_layouts ADD COLUMN diagnostics_json "
                "TEXT NOT NULL DEFAULT '{}'"
            )
        source_columns = {row["name"] for row in self.conn().execute("PRAGMA table_info(sources)")}
        if "source_type" not in source_columns:
            self.conn().execute(
                "ALTER TABLE sources ADD COLUMN source_type TEXT NOT NULL DEFAULT 'local'"
            )
        if "source_id" not in source_columns:
            self.conn().execute("ALTER TABLE sources ADD COLUMN source_id TEXT")
        for row in self.conn().execute(
            "SELECT id FROM sources WHERE source_id IS NULL OR source_id=''"
        ):
            self.conn().execute(
                "UPDATE sources SET source_id=? WHERE id=?",
                (str(uuid.uuid5(uuid.NAMESPACE_URL, f"local-source:{row['id']}")), row["id"]),
            )
        self.conn().execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        self.conn().execute(
            "UPDATE meta SET value=? WHERE key='schema_version' AND CAST(value AS INTEGER) < ?",
            (str(SCHEMA_VERSION), SCHEMA_VERSION),
        )

    def conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, isolation_level=None, timeout=30, check_same_thread=False)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA foreign_keys=ON")
            c.execute("PRAGMA synchronous=NORMAL")
            c.create_collation("UNICODE_NOCASE", _compare_casefolded)
            self._local.conn = c
            with self._lock:
                self._conns.append(c)
        return c

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        c = self.conn()
        c.execute("BEGIN IMMEDIATE")
        try:
            yield c
        except BaseException:
            c.execute("ROLLBACK")
            raise
        c.execute("COMMIT")

    def close(self) -> None:
        with self._lock:
            for c in self._conns:
                try:
                    c.close()
                except sqlite3.Error:
                    pass
            self._conns.clear()
        self._local = threading.local()


def read_schema_version(db_path: Path) -> int | None:
    try:
        c = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            row = c.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
            return int(row[0]) if row else None
        finally:
            c.close()
    except (sqlite3.Error, ValueError):
        return None


class Repository:
    def __init__(self, db: Database):
        self.db = db

    # ---------- Quellen ----------
    def add_source(self, path: str, source_type: str = "local", source_id: str | None = None) -> int:
        if source_type not in ("local", "shared", "nas"):
            raise ValueError("Unbekannter Quellentyp")
        stable_id = source_id or str(uuid.uuid4())
        if source_type in ("shared", "nas") and not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", stable_id):
            raise AtlasError("Die gemeinsame Kennung darf nur Buchstaben, Zahlen, - und _ "
                             "enthalten (maximal 64 Zeichen).")
        with self.db.tx() as c:
            if source_type in ("shared", "nas") and c.execute(
                "SELECT 1 FROM sources WHERE source_type IN ('shared', 'nas') AND source_id=?",
                (stable_id,),
            ).fetchone():
                raise AtlasError("Diese gemeinsame Kennung wird bereits für eine andere Quelle verwendet.")
            return c.execute(
                "INSERT INTO sources(path, added_at, source_type, source_id) "
                "VALUES (?, ?, ?, ?)",
                (path, now_iso(), source_type, stable_id)
            ).lastrowid

    def list_sources(self) -> list[sqlite3.Row]:
        return self.db.conn().execute(
            """SELECT s.*,
                 (SELECT COUNT(*) FROM images i WHERE i.source_id=s.id AND i.status='available') AS image_count,
                 (SELECT COUNT(*) FROM images i WHERE i.source_id=s.id AND i.status='missing') AS missing_count,
                 (SELECT COUNT(*) FROM images i WHERE i.source_id=s.id AND i.status='error') AS error_count
               FROM sources s ORDER BY s.path"""
        ).fetchall()

    def get_source(self, source_id: int) -> sqlite3.Row | None:
        return self.db.conn().execute("SELECT * FROM sources WHERE id=?", (source_id,)).fetchone()

    def remove_source(self, source_id: int) -> list[str]:
        """Entfernt nur DB-Einträge (Bilddateien bleiben unberührt). Gibt verwaiste SHA-256 zurück."""
        c = self.db.conn()
        shas = [r[0] for r in c.execute(
            "SELECT DISTINCT sha256 FROM images WHERE source_id=? AND sha256 IS NOT NULL", (source_id,))]
        with self.db.tx() as c:
            c.execute("DELETE FROM sources WHERE id=?", (source_id,))
        orphaned = []
        for sha in shas:
            if not c.execute("SELECT 1 FROM images WHERE sha256=? LIMIT 1", (sha,)).fetchone():
                orphaned.append(sha)
        return orphaned

    def touch_source_synced(self, source_id: int) -> None:
        with self.db.tx() as c:
            c.execute("UPDATE sources SET last_sync_at=? WHERE id=?", (now_iso(), source_id))

    # ---------- Bilder ----------
    def images_of_source(self, source_id: int) -> dict[str, ImageRow]:
        rows = self.db.conn().execute(
            "SELECT id, source_id, path, size, mtime_ns, sha256, status FROM images WHERE source_id=?",
            (source_id,),
        )
        return {r["path"]: ImageRow(**dict(r)) for r in rows}

    def insert_image(self, c: sqlite3.Connection, source_id: int, path: str, filename: str,
                     size: int, mtime_ns: int, meta: dict | None, sha256: str | None,
                     status: str = "available", error: str | None = None) -> int:
        m = meta or {}
        ts = now_iso()
        return c.execute(
            """INSERT INTO images(source_id, path, filename, size, mtime_ns, width, height, format,
                                  sha256, taken_at, taken_year, imported_at, updated_at, status, error)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (source_id, path, filename, size, mtime_ns, m.get("width"), m.get("height"),
             m.get("format"), sha256, m.get("taken_at"), m.get("taken_year"), ts, ts, status, error),
        ).lastrowid

    def update_image(self, c: sqlite3.Connection, image_id: int, *, size: int, mtime_ns: int,
                     meta: dict | None, sha256: str | None, status: str = "available",
                     error: str | None = None, path: str | None = None,
                     filename: str | None = None, source_id: int | None = None) -> None:
        m = meta or {}
        c.execute(
            """UPDATE images SET size=?, mtime_ns=?, width=?, height=?, format=?, sha256=?,
                      taken_at=?, taken_year=?, updated_at=?, status=?, error=?,
                      path=COALESCE(?, path), filename=COALESCE(?, filename),
                      source_id=COALESCE(?, source_id)
               WHERE id=?""",
            (size, mtime_ns, m.get("width"), m.get("height"), m.get("format"), sha256,
             m.get("taken_at"), m.get("taken_year"), now_iso(), status, error,
             path, filename, source_id, image_id),
        )

    def touch_image(self, c: sqlite3.Connection, image_id: int, size: int, mtime_ns: int) -> None:
        c.execute("UPDATE images SET size=?, mtime_ns=?, status='available', error=NULL WHERE id=?",
                  (size, mtime_ns, image_id))

    def set_status(self, c: sqlite3.Connection, image_ids: Iterable[int], status: str,
                   error: str | None = None) -> None:
        c.executemany("UPDATE images SET status=?, error=?, updated_at=? WHERE id=?",
                      [(status, error, now_iso(), i) for i in image_ids])

    def find_missing_by_sha(self, sha: str, source_ids: Sequence[int] | None = None) -> ImageRow | None:
        scope, args = image_source_filter(source_ids)
        r = self.db.conn().execute(
            "SELECT id, source_id, path, size, mtime_ns, sha256, status FROM images i "
            "WHERE sha256=? AND status='missing'" + scope + " LIMIT 1", (sha, *args)).fetchone()
        return ImageRow(**dict(r)) if r else None

    def find_available_by_sha(self, sha: str) -> int | None:
        r = self.db.conn().execute(
            "SELECT id FROM images WHERE sha256=? AND status='available' LIMIT 1", (sha,)).fetchone()
        return r[0] if r else None

    def get_image(self, image_id: int) -> sqlite3.Row | None:
        return self.db.conn().execute("SELECT * FROM images WHERE id=?", (image_id,)).fetchone()

    def query_images(self, *, offset: int = 0, limit: int = 100, year: int | None = None,
                     year_from: int | None = None, year_to: int | None = None,
                     unknown_year: bool | None = None, source_id: int | None = None,
                     q: str | None = None, person_ids: Sequence[str] = (),
                     person_mode: str = "and", face_model_hash: str | None = None,
                     sort: str = "date_desc", use_mtime_fallback: bool = True
                     ) -> tuple[list[sqlite3.Row], int]:
        where, args = ["status='available'"], []
        if year is not None:
            where.append("taken_year=?"); args.append(year)
        if year_from is not None:
            where.append("taken_year>=?"); args.append(year_from)
        if year_to is not None:
            where.append("taken_year<=?"); args.append(year_to)
        if unknown_year is True:
            where.append("taken_year IS NULL")
        elif unknown_year is False:
            where.append("taken_year IS NOT NULL")
        if source_id is not None:
            where.append("source_id=?"); args.append(source_id)
        if q:
            esc = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            where.append("filename LIKE ? ESCAPE '\\'"); args.append(f"%{esc}%")
        if person_ids:
            ids = sorted(set(person_ids))
            placeholders = ",".join("?" for _ in ids)
            where.append(
                f"""id IN (SELECT d.image_id FROM face_detections d
                    JOIN face_scans s ON s.image_id=d.image_id
                    JOIN images i ON i.id=s.image_id
                    WHERE d.state='assigned' AND i.status='available'
                      AND i.sha256=s.image_sha AND s.model_hash=?
                      AND d.person_id IN ({placeholders})
                    GROUP BY d.image_id HAVING COUNT(DISTINCT d.person_id) >= ?)"""
            )
            args.extend([face_model_hash, *ids, len(ids) if person_mode == "and" else 1])
        clause = " AND ".join(where)
        creation_date = (
            "COALESCE(datetime(taken_at), datetime(mtime_ns / 1000000000.0, 'unixepoch'))"
            if use_mtime_fallback else "datetime(taken_at)"
        )
        sort_columns = {
            "date_asc": f"({creation_date}) IS NULL, {creation_date} ASC",
            "date_desc": f"({creation_date}) IS NULL, {creation_date} DESC",
            "added_asc": "imported_at IS NULL, imported_at ASC",
            "added_desc": "imported_at IS NULL, imported_at DESC",
        }
        if sort not in sort_columns:
            raise ValueError(f"Unbekannte Bildsortierung: {sort}")
        c = self.db.conn()
        total = c.execute(f"SELECT COUNT(*) FROM images WHERE {clause}", args).fetchone()[0]
        rows = c.execute(
            f"""SELECT id, filename, path, width, height, format, taken_at, taken_year, size,
                       {creation_date} AS creation_at
                FROM images WHERE {clause}
                ORDER BY {sort_columns[sort]}, filename COLLATE UNICODE_NOCASE ASC, id ASC
                LIMIT ? OFFSET ?""",
            [*args, limit, offset]).fetchall()
        return rows, total

    def confirmed_person_ids(self, model_hash: str) -> dict[int, set[str]]:
        rows = self.db.conn().execute(
            """SELECT DISTINCT d.image_id, d.person_id FROM face_detections d
               JOIN face_scans s ON s.image_id=d.image_id
               JOIN images i ON i.id=s.image_id
               WHERE d.state='assigned' AND i.status='available'
                 AND i.sha256=s.image_sha AND s.model_hash=?""", (model_hash,))
        result: dict[int, set[str]] = {}
        for row in rows:
            result.setdefault(row["image_id"], set()).add(row["person_id"])
        return result

    def year_histogram(self) -> tuple[list[tuple[int, int]], int]:
        c = self.db.conn()
        rows = c.execute("SELECT taken_year, COUNT(*) FROM images WHERE status='available' "
                         "AND taken_year IS NOT NULL GROUP BY taken_year ORDER BY taken_year").fetchall()
        unknown = c.execute("SELECT COUNT(*) FROM images WHERE status='available' "
                            "AND taken_year IS NULL").fetchone()[0]
        return [(r[0], r[1]) for r in rows], unknown

    def counts(self) -> dict:
        c = self.db.conn()
        r = c.execute("""SELECT
              SUM(status='available') AS available, SUM(status='missing') AS missing,
              SUM(status='error') AS error FROM images""").fetchone()
        return {"available": r["available"] or 0, "missing": r["missing"] or 0, "error": r["error"] or 0,
                "sources": c.execute("SELECT COUNT(*) FROM sources").fetchone()[0]}

    # ---------- Modelle & Embeddings ----------
    def upsert_model(self, model_id: str, name: str, version: str, backend: str, dim: int) -> None:
        with self.db.tx() as c:
            existing = c.execute("SELECT version, backend, dim FROM models WHERE id=?",
                                 (model_id,)).fetchone()
            if (existing and (existing["version"], existing["backend"], existing["dim"]) !=
                    (version, backend, dim) and c.execute(
                        "SELECT 1 FROM embeddings WHERE model_id=? LIMIT 1", (model_id,)).fetchone()):
                raise ValueError("Die Modellversion oder Dimension hat sich geändert. "
                                 "Bitte die Embeddings dieses Modells in den Einstellungen neu erstellen.")
            c.execute("""INSERT INTO models(id, name, version, backend, dim, created_at)
                         VALUES (?,?,?,?,?,?)
                         ON CONFLICT(id) DO UPDATE SET name=excluded.name, version=excluded.version,
                                                       backend=excluded.backend, dim=excluded.dim""",
                      (model_id, name, version, backend, dim, now_iso()))

    def list_models(self) -> list[sqlite3.Row]:
        return self.db.conn().execute(
            """SELECT m.*, (SELECT COUNT(*) FROM embeddings e JOIN images i ON i.id=e.image_id
                            WHERE e.model_id=m.id AND i.status='available') AS embedding_count
               FROM models m ORDER BY m.created_at""").fetchall()

    def reuse_embeddings(self, model_id: str, source_ids: Sequence[int] | None = None) -> int:
        """Kopiert vorhandene Embeddings auf inhaltsgleiche Bilder (gleicher SHA-256) ohne Neuberechnung."""
        scope, args = image_source_filter(source_ids)
        with self.db.tx() as c:
            return c.execute(
                """INSERT OR IGNORE INTO embeddings(image_id, model_id, dim, vector, created_at)
                   SELECT i.id, e.model_id, e.dim, e.vector, e.created_at
                   FROM images i
                   JOIN images j ON j.sha256 = i.sha256 AND j.id != i.id
                   JOIN embeddings e ON e.image_id = j.id AND e.model_id = ?
                   WHERE i.status='available' AND i.sha256 IS NOT NULL
                     AND NOT EXISTS (SELECT 1 FROM embeddings x WHERE x.image_id=i.id AND x.model_id=?)
                   """ + scope + " GROUP BY i.id", (model_id, model_id, *args)).rowcount

    def pending_embeddings(self, model_id: str, limit: int | None = None,
                           source_ids: Sequence[int] | None = None) -> list[sqlite3.Row]:
        scope, source_args = image_source_filter(source_ids)
        sql = ("SELECT i.id, i.path, i.sha256 FROM images i WHERE i.status='available' AND NOT EXISTS "
               "(SELECT 1 FROM embeddings e WHERE e.image_id=i.id AND e.model_id=?)"
               + scope + " ORDER BY i.id")
        args: list = [model_id, *source_args]
        if limit:
            sql += " LIMIT ?"; args.append(limit)
        return self.db.conn().execute(sql, args).fetchall()

    def count_pending_embeddings(self, model_id: str, source_ids: Sequence[int] | None = None) -> int:
        scope, args = image_source_filter(source_ids)
        return self.db.conn().execute(
            "SELECT COUNT(*) FROM images i WHERE i.status='available' AND NOT EXISTS "
            "(SELECT 1 FROM embeddings e WHERE e.image_id=i.id AND e.model_id=?)" + scope,
            (model_id, *args)
        ).fetchone()[0]

    def store_embeddings(self, model_id: str, ids: Sequence[int], vectors: np.ndarray) -> None:
        vecs = np.ascontiguousarray(vectors, dtype=np.float32)
        ts = now_iso()
        with self.db.tx() as c:
            c.executemany(
                "INSERT OR REPLACE INTO embeddings(image_id, model_id, dim, vector, created_at) "
                "VALUES (?,?,?,?,?)",
                [(i, model_id, vecs.shape[1], vecs[n].tobytes(), ts) for n, i in enumerate(ids)])

    def copy_embeddings(self, c: sqlite3.Connection, from_image: int, to_image: int) -> None:
        c.execute("""INSERT OR IGNORE INTO embeddings(image_id, model_id, dim, vector, created_at)
                     SELECT ?, model_id, dim, vector, created_at FROM embeddings WHERE image_id=?""",
                  (to_image, from_image))

    def delete_embeddings_for_image(self, c: sqlite3.Connection, image_id: int) -> None:
        c.execute("DELETE FROM embeddings WHERE image_id=?", (image_id,))

    def delete_embeddings_for_model(self, model_id: str) -> int:
        with self.db.tx() as c:
            return c.execute("DELETE FROM embeddings WHERE model_id=?", (model_id,)).rowcount

    def load_matrix(self, model_id: str, *, year_from: int | None = None, year_to: int | None = None,
                    unknown_year: bool | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Lädt (image_ids, Matrix[n, dim]) – Basis für spätere Suche, Clustering und Jahresfilter."""
        where, args = ["e.model_id=?", "i.status='available'"], [model_id]
        if year_from is not None:
            where.append("i.taken_year>=?"); args.append(year_from)
        if year_to is not None:
            where.append("i.taken_year<=?"); args.append(year_to)
        if unknown_year is True:
            where.append("i.taken_year IS NULL")
        rows = self.db.conn().execute(
            "SELECT e.image_id, e.dim, e.vector FROM embeddings e JOIN images i ON i.id=e.image_id "
            f"WHERE {' AND '.join(where)} ORDER BY e.image_id", args).fetchall()
        if not rows:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float32)
        ids = np.array([r[0] for r in rows], dtype=np.int64)
        mat = np.vstack([np.frombuffer(r[2], dtype=np.float32) for r in rows])
        return ids, mat

    def get_cluster_layout(self, model_id: str, fingerprint: str) -> sqlite3.Row | None:
        return self.db.conn().execute(
            "SELECT clusters_json, computed_at, diagnostics_json FROM cluster_layouts "
            "WHERE model_id=? AND fingerprint=?", (model_id, fingerprint)
        ).fetchone()

    def get_latest_cluster_layout(self, model_id: str) -> sqlite3.Row | None:
        return self.db.conn().execute(
            "SELECT fingerprint, clusters_json, computed_at FROM cluster_layouts WHERE model_id=?",
            (model_id,),
        ).fetchone()

    def clear_cluster_layouts(self) -> None:
        with self.db.tx() as c:
            c.execute("DELETE FROM cluster_points")
            c.execute("DELETE FROM cluster_layouts")

    def store_cluster_layout(self, model_id: str, fingerprint: str, clusters: list[dict],
                             points: dict[int, tuple[str | None, float | None, float | None, bool]],
                             diagnostics: dict | None = None) -> None:
        summary = [{k: v for k, v in cluster.items() if k != "member_ids"} for cluster in clusters]
        with self.db.tx() as c:
            c.execute(
                """INSERT INTO cluster_layouts(
                       model_id, fingerprint, clusters_json, computed_at, diagnostics_json)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(model_id) DO UPDATE SET fingerprint=excluded.fingerprint,
                     clusters_json=excluded.clusters_json, computed_at=excluded.computed_at,
                     diagnostics_json=excluded.diagnostics_json""",
                (model_id, fingerprint, json.dumps(summary, separators=(",", ":")), now_iso(),
                 json.dumps(diagnostics or {}, separators=(",", ":"))),
            )
            c.execute("DELETE FROM cluster_points WHERE model_id=?", (model_id,))
            c.executemany(
                "INSERT INTO cluster_points(model_id, image_id, cluster_id, x, y, assigned) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [(model_id, image_id, cluster_id, x, y, int(assigned))
                 for image_id, (cluster_id, x, y, assigned) in points.items()],
            )

    def update_cluster_labels(self, model_id: str, fingerprint: str, clusters: list[dict]) -> None:
        """Refresh only labels for the exact cached layout, preserving geometry and timestamp."""
        summary = [{k: v for k, v in cluster.items() if k != "member_ids"} for cluster in clusters]
        with self.db.tx() as c:
            c.execute("UPDATE cluster_layouts SET clusters_json=? WHERE model_id=? AND fingerprint=?",
                      (json.dumps(summary, separators=(",", ":")), model_id, fingerprint))

    def cluster_members(self, model_id: str) -> list[tuple[str, int]]:
        rows = self.db.conn().execute(
            "SELECT cluster_id, image_id FROM cluster_points WHERE model_id=? "
            "AND cluster_id IS NOT NULL ORDER BY cluster_id, image_id", (model_id,),
        ).fetchall()
        return [(str(row["cluster_id"]), int(row["image_id"])) for row in rows]

    def query_cluster_images(self, model_id: str, cluster_id: str, *, offset: int = 0, limit: int = 100,
                             year_from: int | None = None, year_to: int | None = None,
                             unknown_year: bool | None = None) -> tuple[list[sqlite3.Row], int]:
        where = ["cp.model_id=?", "cp.cluster_id=?", "i.status='available'"]
        args: list = [model_id, cluster_id]
        if year_from is not None:
            where.append("i.taken_year>=?")
            args.append(year_from)
        if year_to is not None:
            where.append("i.taken_year<=?")
            args.append(year_to)
        if unknown_year is True:
            where.append("i.taken_year IS NULL")
        elif unknown_year is False:
            where.append("i.taken_year IS NOT NULL")
        clause = " AND ".join(where)
        c = self.db.conn()
        total = c.execute(
            f"SELECT COUNT(*) FROM cluster_points cp JOIN images i ON i.id=cp.image_id WHERE {clause}",
            args,
        ).fetchone()[0]
        rows = c.execute(
            f"""SELECT i.id, i.filename, i.path, i.width, i.height, i.format, i.taken_at,
                       i.taken_year, i.size, cp.x, cp.y
                FROM cluster_points cp JOIN images i ON i.id=cp.image_id
                WHERE {clause} ORDER BY i.taken_at IS NULL, i.taken_at DESC, i.id
                LIMIT ? OFFSET ?""",
            [*args, limit, offset],
        ).fetchall()
        return rows, total

    def cluster_image_counts(self, model_id: str, *, year_from: int | None = None,
                             year_to: int | None = None,
                             unknown_year: bool | None = None) -> dict[str, int]:
        where, args = ["cp.model_id=?", "cp.cluster_id IS NOT NULL", "i.status='available'"], [model_id]
        if year_from is not None:
            where.append("i.taken_year>=?")
            args.append(year_from)
        if year_to is not None:
            where.append("i.taken_year<=?")
            args.append(year_to)
        if unknown_year is True:
            where.append("i.taken_year IS NULL")
        elif unknown_year is False:
            where.append("i.taken_year IS NOT NULL")
        rows = self.db.conn().execute(
            f"""SELECT cp.cluster_id, COUNT(*) FROM cluster_points cp
                JOIN images i ON i.id=cp.image_id WHERE {' AND '.join(where)}
                GROUP BY cp.cluster_id""",
            args,
        ).fetchall()
        return {row[0]: row[1] for row in rows}

    def cluster_assignment_counts(self, model_id: str, *, year_from: int | None = None,
                                 year_to: int | None = None,
                                 unknown_year: bool | None = None) -> dict[str, int]:
        where = ["cp.model_id=?", "cp.cluster_id IS NOT NULL", "cp.assigned=1",
                 "i.status='available'"]
        args: list = [model_id]
        if year_from is not None:
            where.append("i.taken_year>=?")
            args.append(year_from)
        if year_to is not None:
            where.append("i.taken_year<=?")
            args.append(year_to)
        if unknown_year is True:
            where.append("i.taken_year IS NULL")
        elif unknown_year is False:
            where.append("i.taken_year IS NOT NULL")
        rows = self.db.conn().execute(
            f"""SELECT cp.cluster_id, COUNT(*) FROM cluster_points cp
                JOIN images i ON i.id=cp.image_id WHERE {' AND '.join(where)}
                GROUP BY cp.cluster_id""",
            args,
        ).fetchall()
        return {row[0]: row[1] for row in rows}

    def cluster_core_members(self, model_id: str) -> list[tuple[str, int]]:
        rows = self.db.conn().execute(
            "SELECT cluster_id, image_id FROM cluster_points "
            "WHERE model_id=? AND cluster_id IS NOT NULL AND assigned=0 "
            "ORDER BY cluster_id, image_id", (model_id,)
        ).fetchall()
        return [(str(row["cluster_id"]), int(row["image_id"])) for row in rows]

    def cluster_preview_points(self, model_id: str, cluster_ids: list[str], *, per_cluster: int = 24,
                               year_from: int | None = None, year_to: int | None = None,
                               unknown_year: bool | None = None) -> dict[str, list[tuple[float, float]]]:
        if not cluster_ids:
            return {}
        where = ["cp.model_id=?", "i.status='available'", f"cp.cluster_id IN ({','.join('?' for _ in cluster_ids)})"]
        args: list = [model_id, *cluster_ids]
        if year_from is not None:
            where.append("i.taken_year>=?")
            args.append(year_from)
        if year_to is not None:
            where.append("i.taken_year<=?")
            args.append(year_to)
        if unknown_year is True:
            where.append("i.taken_year IS NULL")
        elif unknown_year is False:
            where.append("i.taken_year IS NOT NULL")
        rows = self.db.conn().execute(
            f"""SELECT cluster_id, x, y FROM (
                   SELECT cp.cluster_id, cp.x, cp.y,
                          ROW_NUMBER() OVER (PARTITION BY cp.cluster_id ORDER BY cp.image_id) AS rank
                   FROM cluster_points cp JOIN images i ON i.id=cp.image_id
                   WHERE {' AND '.join(where)}
               ) WHERE rank<=? ORDER BY cluster_id, rank""",
            [*args, per_cluster],
        ).fetchall()
        grouped: dict[str, list[tuple[float, float]]] = {}
        for row in rows:
            grouped.setdefault(row["cluster_id"], []).append((row["x"], row["y"]))
        return grouped

    def cluster_outliers(self, model_id: str, limit: int = 100, *, year_from: int | None = None,
                         year_to: int | None = None,
                         unknown_year: bool | None = None) -> list[sqlite3.Row]:
        where, args = ["cp.model_id=?", "cp.cluster_id IS NULL", "i.status='available'"], [model_id]
        if year_from is not None:
            where.append("i.taken_year>=?")
            args.append(year_from)
        if year_to is not None:
            where.append("i.taken_year<=?")
            args.append(year_to)
        if unknown_year is True:
            where.append("i.taken_year IS NULL")
        elif unknown_year is False:
            where.append("i.taken_year IS NOT NULL")
        args.append(limit)
        return self.db.conn().execute(
            f"""SELECT cp.image_id AS id, cp.x, cp.y FROM cluster_points cp
                JOIN images i ON i.id=cp.image_id
                WHERE {' AND '.join(where)} ORDER BY cp.image_id LIMIT ?""",
            args,
        ).fetchall()

    def count_cluster_outliers(self, model_id: str, *, year_from: int | None = None,
                               year_to: int | None = None,
                               unknown_year: bool | None = None) -> int:
        where, args = ["cp.model_id=?", "cp.cluster_id IS NULL", "i.status='available'"], [model_id]
        if year_from is not None:
            where.append("i.taken_year>=?")
            args.append(year_from)
        if year_to is not None:
            where.append("i.taken_year<=?")
            args.append(year_to)
        if unknown_year is True:
            where.append("i.taken_year IS NULL")
        elif unknown_year is False:
            where.append("i.taken_year IS NOT NULL")
        return self.db.conn().execute(
            f"SELECT COUNT(*) FROM cluster_points cp JOIN images i ON i.id=cp.image_id "
            f"WHERE {' AND '.join(where)}", args
        ).fetchone()[0]

    # ---------- Sync-Läufe ----------
    def start_run(self) -> int:
        with self.db.tx() as c:
            return c.execute("INSERT INTO sync_runs(started_at, state) VALUES (?, 'running')",
                             (now_iso(),)).lastrowid

    def finish_run(self, run_id: int, state: str, stats_json: str) -> None:
        with self.db.tx() as c:
            c.execute("UPDATE sync_runs SET finished_at=?, state=?, stats_json=? WHERE id=?",
                      (now_iso(), state, stats_json, run_id))

    def mark_interrupted_runs(self) -> int:
        with self.db.tx() as c:
            return c.execute("UPDATE sync_runs SET state='interrupted', finished_at=? "
                             "WHERE state='running'", (now_iso(),)).rowcount

    def last_run(self) -> sqlite3.Row | None:
        return self.db.conn().execute(
            "SELECT * FROM sync_runs ORDER BY id DESC LIMIT 1").fetchone()
