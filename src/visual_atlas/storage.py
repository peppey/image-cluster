"""Speicherort: Validierung, sichere Migration und Neuverknüpfung. Originalbilder werden nie angefasst."""
from __future__ import annotations

import logging
import os
import shutil
import sqlite3
import uuid
from pathlib import Path

from .db import SCHEMA_VERSION, read_schema_version
from .errors import StorageError

log = logging.getLogger(__name__)

DB_NAME = "visual_atlas.db"
SUBDIRS = ("thumbnails", "previews", "models", "logs")
MB = 1024 * 1024


def fmt_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return str(n)


def dir_size(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def db_files(path: Path) -> list[Path]:
    return [p for p in (path / DB_NAME, path / f"{DB_NAME}-wal", path / f"{DB_NAME}-shm") if p.exists()]


def has_atlas_data(path: Path) -> bool:
    return (path / DB_NAME).is_file()


def check_location(path: str | Path, required_bytes: int = 0, min_free_mb: int = 500,
                   create: bool = False) -> dict:
    """Prüft Erreichbarkeit, Schreibrechte und Speicherplatz. Wirft StorageError mit klarer Meldung."""
    p = Path(path).expanduser()
    if not str(path).strip():
        raise StorageError("Bitte einen Speicherort angeben.")
    if not p.is_absolute():
        raise StorageError("Bitte einen absoluten Pfad angeben.")
    if not p.exists():
        parent = p
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        if not parent.exists() or not os.access(parent, os.W_OK):
            raise StorageError(f"Der Ordner '{p}' existiert nicht und kann nicht angelegt werden "
                               "(Laufwerk nicht erreichbar oder keine Schreibrechte).")
        if create:
            try:
                p.mkdir(parents=True)
            except OSError as exc:
                raise StorageError(f"Ordner konnte nicht angelegt werden: {exc.strerror or exc}") from exc
        probe_dir = parent
    elif not p.is_dir():
        raise StorageError(f"'{p}' ist kein Ordner.")
    else:
        probe_dir = p
    try:
        probe = probe_dir / f".atlas_write_test_{uuid.uuid4().hex}"
        probe.write_bytes(b"x")
        probe.unlink()
    except PermissionError as exc:
        raise StorageError(f"Keine Schreibrechte für '{probe_dir}'.") from exc
    except OSError as exc:
        raise StorageError(f"Speicherort nicht beschreibbar: {exc.strerror or exc}") from exc
    try:
        free = shutil.disk_usage(probe_dir).free
    except OSError as exc:
        raise StorageError(f"Speicherplatz nicht ermittelbar: {exc.strerror or exc}") from exc
    needed = required_bytes + min_free_mb * MB
    if free < needed:
        raise StorageError(f"Nicht genug freier Speicherplatz: {fmt_bytes(free)} frei, "
                           f"mindestens {fmt_bytes(needed)} erforderlich.")
    existing = p.exists() and has_atlas_data(p)
    return {"path": str(p), "free_bytes": free, "has_data": existing,
            "schema_version": read_schema_version(p / DB_NAME) if existing else None}


def init_location(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for d in SUBDIRS:
        (path / d).mkdir(exist_ok=True)


def usage(path: Path) -> dict:
    try:
        du = shutil.disk_usage(path)
        free, total = du.free, du.total
    except OSError:
        free = total = None
    sizes = {"database": sum(f.stat().st_size for f in db_files(path)),
             "thumbnails": dir_size(path / "thumbnails"),
             "previews": dir_size(path / "previews"),
             "models": dir_size(path / "models")}
    return {"path": str(path), "free_bytes": free, "total_bytes": total, "used_bytes": sum(sizes.values()),
            "sizes": sizes, "reachable": path.is_dir()}


def _same_or_nested(a: Path, b: Path) -> bool:
    a, b = a.resolve(), b.resolve()
    return a == b or a in b.parents or b in a.parents


def migrate(src: Path, dst: Path, min_free_mb: int = 500) -> None:
    """Kopiert Daten konsistent und verifiziert sie. Das Quellverzeichnis bleibt unverändert bestehen;
    bei jedem Fehler wird nur Neu-Angelegtes im Ziel entfernt. Aufrufer stoppt zuvor alle Jobs."""
    if not has_atlas_data(src):
        raise StorageError("Im bisherigen Speicherort wurden keine Daten gefunden.")
    if _same_or_nested(src, dst):
        raise StorageError("Der neue Speicherort darf nicht identisch mit dem alten oder darin verschachtelt sein.")
    if has_atlas_data(dst):
        raise StorageError("Im neuen Ordner liegen bereits Visual-Atlas-Daten. Wähle 'Vorhandene Daten verknüpfen' "
                           "oder einen leeren Ordner.")
    required = sum(f.stat().st_size for f in db_files(src)) + sum(
        dir_size(src / d) for d in SUBDIRS if d != "logs")
    check_location(dst, required_bytes=int(required * 1.1), min_free_mb=min_free_mb, create=True)
    created: list[Path] = []
    try:
        init_location(dst)
        # Konsistente DB-Kopie über die SQLite-Backup-API (berücksichtigt WAL)
        tmp = dst / f"{DB_NAME}.migrating"
        created.append(tmp)
        s = sqlite3.connect(f"file:{src / DB_NAME}?mode=ro", uri=True)
        d = sqlite3.connect(tmp)
        try:
            s.backup(d)
            src_images = s.execute("SELECT COUNT(*) FROM images").fetchone()[0]
            src_emb = s.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
            if d.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise StorageError("Integritätsprüfung der kopierten Datenbank fehlgeschlagen.")
            if (d.execute("SELECT COUNT(*) FROM images").fetchone()[0] != src_images or
                    d.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] != src_emb):
                raise StorageError("Verifikation fehlgeschlagen: Datensatzanzahl weicht ab.")
        finally:
            s.close(); d.close()
        for sub in SUBDIRS:
            if sub == "logs" or not (src / sub).is_dir():
                continue
            for root, _, files in os.walk(src / sub):
                rel = Path(root).relative_to(src)
                (dst / rel).mkdir(parents=True, exist_ok=True)
                for fn in files:
                    target = dst / rel / fn
                    if not target.exists():
                        created.append(target)
                        shutil.copy2(Path(root) / fn, target)
        os.replace(tmp, dst / DB_NAME)  # erst zuletzt "scharf schalten"
        created.remove(tmp)
        created.append(dst / DB_NAME)
    except BaseException as exc:
        for p in reversed(created):
            try:
                p.unlink()
            except OSError:
                pass
        if isinstance(exc, (StorageError, KeyboardInterrupt)):
            raise
        raise StorageError(f"Migration fehlgeschlagen, bisherige Daten sind unverändert: {exc}") from exc


def link_existing(dst: Path) -> None:
    """Kontrollierte Neuverknüpfung auf bereits vorhandene Daten (z. B. nach manuellem Verschieben)."""
    if not has_atlas_data(dst):
        raise StorageError("In diesem Ordner wurden keine Visual-Atlas-Daten gefunden.")
    ver = read_schema_version(dst / DB_NAME)
    if ver is None:
        raise StorageError("Die vorhandene Datenbank ist beschädigt oder keine Visual-Atlas-Datenbank.")
    if ver > SCHEMA_VERSION:
        raise StorageError("Die Datenbank stammt aus einer neueren Programmversion.")
    init_location(dst)
