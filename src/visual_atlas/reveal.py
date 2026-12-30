"""Reveal indexed images in the local desktop file manager, never open the image."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
import subprocess
import sys

from .errors import AtlasError

_STALE = "Das Bild ist am gespeicherten Ort nicht mehr verfügbar oder wurde verändert. Bitte synchronisieren."


def _validate(root: Path, path: Path) -> Path:
    if not root.is_absolute() or not path.is_absolute():
        raise AtlasError(_STALE)
    relative = path.relative_to(root)
    if not relative.parts or ".." in relative.parts or root.is_symlink():
        raise AtlasError(_STALE)
    canonical_root = root.resolve(strict=True)
    if not canonical_root.is_dir():
        raise AtlasError(_STALE)
    current = canonical_root
    for part in relative.parts:
        current = current / part
        # Reject symlinks/junctions beneath the authorized root instead of following them.
        if current.is_symlink() or current.resolve(strict=True) != current:
            raise AtlasError(_STALE)
    return current


def _fingerprint(info: os.stat_result) -> tuple:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _launch(path: Path) -> None:
    if sys.platform == "darwin":
        subprocess.run(["/usr/bin/open", "-R", str(path)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
    elif sys.platform == "win32":
        explorer = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "explorer.exe"
        if not explorer.is_absolute():
            raise AtlasError("Der Datei-Explorer ist nicht verfügbar.")
        subprocess.Popen([str(explorer), "/select,", str(path)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        raise AtlasError("Speicherort öffnen wird derzeit auf macOS und Windows unterstützt.")


def reveal_indexed_image(repo, image_id: int) -> None:
    """Verify source membership and indexed content before the native action."""
    row = repo.get_image(image_id)
    if not row or row["status"] != "available" or not row["sha256"]:
        raise AtlasError(_STALE)
    source = repo.get_source(row["source_id"])
    if not source:
        raise AtlasError(_STALE)
    root, raw = Path(source["path"]), Path(row["path"])
    try:
        path = _validate(root, raw)
        initial = path.stat()
        if (not stat.S_ISREG(initial.st_mode) or initial.st_size != row["size"]
                or initial.st_mtime_ns != row["mtime_ns"]):
            raise AtlasError(_STALE)
        digest = hashlib.sha256()
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
                     | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as stream:
            if _fingerprint(os.fstat(stream.fileno())) != _fingerprint(initial):
                raise AtlasError(_STALE)
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
            if _fingerprint(os.fstat(stream.fileno())) != _fingerprint(initial):
                raise AtlasError(_STALE)
        if digest.hexdigest() != row["sha256"]:
            raise AtlasError(_STALE)
        # Recheck source and record just before the path-only OS handoff.
        current = repo.get_image(image_id)
        active_source = repo.get_source(row["source_id"])
        if (not current or dict(current) != dict(row) or not active_source
                or active_source["path"] != source["path"]
                or _validate(root, raw) != path
                or _fingerprint(path.stat()) != _fingerprint(initial)):
            raise AtlasError(_STALE)
    except (OSError, ValueError, RuntimeError):
        raise AtlasError(_STALE) from None
    try:
        _launch(path)
    except (OSError, subprocess.SubprocessError):
        raise AtlasError("Der Speicherort konnte nicht im Dateimanager geöffnet werden.") from None
