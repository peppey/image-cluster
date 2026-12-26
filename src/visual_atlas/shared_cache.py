"""Interoperabler, optional beschreibbarer NAS-Cache.

Das Format enthält nur gemeinsam sichtbare Embeddings/Thumbnails und relative
Quellpfade. Persönliche Daten (Gesichter, Namen, Clusterlayouts, absolute Pfade)
gehören nie in dieses Verzeichnis.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Iterable


CACHE_FORMAT = "fotoatlas.shared-cache"
CACHE_VERSION = 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_relative_path(path: str, source_root: str) -> str:
    rel = Path(path).resolve().relative_to(Path(source_root).resolve()).as_posix()
    if rel == "." or rel.startswith("../") or rel.startswith("/"):
        raise ValueError("Pfad liegt außerhalb der gemeinsamen Quelle")
    return rel


class SharedCache:
    def __init__(self, root: Path, *, writer: bool = False):
        self.root = root.expanduser().absolute()
        if self.root.is_symlink():
            raise ValueError("Der gemeinsame Cache darf kein symbolischer Link sein")
        self.writer = writer

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    def read_manifest(self) -> dict:
        try:
            if self.manifest_path.is_symlink():
                raise ValueError("Symlinks im gemeinsamen Cache sind nicht erlaubt")
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return {"format": CACHE_FORMAT, "version": CACHE_VERSION, "entries": {}}
        if (not isinstance(raw, dict) or raw.get("format") != CACHE_FORMAT
                or raw.get("version") != CACHE_VERSION
                or not isinstance(raw.get("entries"), dict)):
            raise ValueError("Ungültiges oder nicht unterstütztes Shared-Cache-Manifest")
        return raw

    def write_manifest(self, manifest: dict) -> None:
        if not self.writer:
            raise PermissionError("Dieser Geräte-Cache ist schreibgeschützt")
        if self.root.is_symlink():
            raise ValueError("Der gemeinsame Cache darf kein symbolischer Link sein")
        self.root.mkdir(parents=True, exist_ok=True)
        manifest = dict(manifest)
        manifest["format"] = CACHE_FORMAT
        manifest["version"] = CACHE_VERSION
        fd, temp = tempfile.mkstemp(prefix=".manifest-", dir=self.root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(manifest, file, ensure_ascii=False, sort_keys=True, indent=2)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp, self.manifest_path)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)

    def store_object(self, content: bytes, *, suffix: str = "") -> str:
        if not self.writer:
            raise PermissionError("Dieser Geräte-Cache ist schreibgeschützt")
        if self.root.is_symlink():
            raise ValueError("Der gemeinsame Cache darf kein symbolischer Link sein")
        digest = hashlib.sha256(content).hexdigest()
        target = self.root / "objects" / digest[:2] / f"{digest}{suffix}"
        if (target.is_symlink() or target.parent.is_symlink()
                or (target.parent.parent.exists() and target.parent.parent.is_symlink())):
            raise ValueError("Symlinks im gemeinsamen Cache sind nicht erlaubt")
        if target.is_file():
            if sha256_file(target) != digest:
                target.unlink()
            else:
                return digest
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(prefix=".object-", dir=target.parent)
        try:
            with os.fdopen(fd, "wb") as file:
                file.write(content)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp, target)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
        if sha256_file(target) != digest:
            target.unlink()
            raise ValueError("Geschriebenes Cache-Objekt ist beschädigt")
        return digest

    def put_embedding(self, model_id: str, model_hash: str, preprocessing: str,
                      dimensions: int, source_id: str, relative_path: str,
                      file_sha256: str, vector: bytes) -> dict:
        if not self.writer:
            raise PermissionError("Dieser Geräte-Cache ist schreibgeschützt")
        digest = self.store_object(vector, suffix=".f32")
        key = f"{source_id}:{relative_path}:{file_sha256}:{model_id}:{model_hash}"
        manifest = self.read_manifest()
        manifest["entries"][key] = {
            "source_id": source_id,
            "relative_path": relative_path,
            "file_sha256": file_sha256,
            "model_id": model_id,
            "model_hash": model_hash,
            "preprocessing": preprocessing,
            "dimensions": dimensions,
            "object": digest,
            "object_sha256": digest,
        }
        self.write_manifest(manifest)
        return manifest["entries"][key]

    def get_embedding(self, model_id: str, model_hash: str, source_id: str,
                      relative_path: str, file_sha256: str, dimensions: int) -> bytes | None:
        try:
            manifest = self.read_manifest()
        except ValueError:
            return None
        key = f"{source_id}:{relative_path}:{file_sha256}:{model_id}:{model_hash}"
        entry = manifest["entries"].get(key)
        if not entry or entry.get("dimensions") != dimensions:
            return None
        obj = self.root / "objects" / entry["object"][:2] / f"{entry['object']}.f32"
        try:
            if obj.is_symlink() or obj.parent.is_symlink():
                return None
            content = obj.read_bytes()
        except OSError:
            return None
        if hashlib.sha256(content).hexdigest() != entry["object_sha256"]:
            return None
        if len(content) != dimensions * 4:
            return None
        return content
