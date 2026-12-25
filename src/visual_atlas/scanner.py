"""Rekursives Scannen von Bildquellen (nur lesend)."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Callable

from .imaging import is_supported

log = logging.getLogger(__name__)


@dataclass
class FoundFile:
    path: str
    size: int
    mtime_ns: int


@dataclass
class ScanResult:
    reachable: bool = True
    files: list[FoundFile] = field(default_factory=list)
    unreadable_dirs: list[str] = field(default_factory=list)  # Dateien darunter dürfen nicht als fehlend gelten
    error: str | None = None


def scan_source(root: str, should_stop: Callable[[], bool] = lambda: False) -> ScanResult:
    res = ScanResult()
    try:
        if not os.path.isdir(root):
            res.reachable, res.error = False, "Ordner nicht erreichbar oder nicht vorhanden"
            return res
        with os.scandir(root):
            pass
    except OSError as exc:
        res.reachable, res.error = False, f"Ordner nicht lesbar: {exc.strerror or exc}"
        return res

    stack = [root]
    while stack:
        if should_stop():
            break
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif is_supported(entry.name) and entry.is_file():
                            st = entry.stat()
                            res.files.append(FoundFile(entry.path, st.st_size, st.st_mtime_ns))
                    except OSError as exc:
                        log.warning("Eintrag nicht lesbar: %s (%s)", entry.path, exc)
                        res.unreadable_dirs.append(entry.path)
        except OSError as exc:
            log.warning("Ordner nicht lesbar: %s (%s)", current, exc)
            if current == root:  # Wurzel plötzlich weg (z. B. Netzlaufwerk getrennt)
                res.reachable, res.error = False, f"Ordner nicht lesbar: {exc.strerror or exc}"
                return res
            res.unreadable_dirs.append(current)
    return res


def is_under(path: str, dirs: list[str]) -> bool:
    return any(path == d or path.startswith(d.rstrip(os.sep) + os.sep) for d in dirs)
