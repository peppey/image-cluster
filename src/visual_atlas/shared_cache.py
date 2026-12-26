"""Optional, fail-closed cache for embeddings of explicitly shared sources."""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import stat
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

CACHE_FORMAT = "fotoatlas.shared-cache"
CACHE_VERSION = 1
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_SOURCE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_MAX_MANIFEST = 4 * 1024 * 1024
_MAX_ENTRIES = 100_000
_MAX_RELATIVE_PATH = 4096
_MAX_DIMENSIONS = 65_536
_MAX_SOURCE_BYTES = 512 * 1024 * 1024


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and _HASH_RE.fullmatch(value) is not None


def sha256_source_file(source_root: str, relative_path: str) -> str:
    """Hash a bounded regular source file through no-follow directory descriptors."""
    if (not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY")
            or not hasattr(os, "O_NONBLOCK") or os.open not in os.supports_dir_fd):
        raise OSError("Sicheres descriptor-relatives Öffnen nicht verfügbar")
    root = Path(source_root)
    if (not root.is_absolute() or ".." in root.parts or not _valid_relative(relative_path)
            or len(str(root)) > _MAX_RELATIVE_PATH):
        raise ValueError("Ungültiger gemeinsamer Quellpfad")
    relative = PurePosixPath(relative_path)
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory_fd = os.open(root.anchor, directory_flags)
    try:
        for part in (*root.parts[1:], *relative.parts[:-1]):
            child_fd = os.open(part, directory_flags, dir_fd=directory_fd)
            os.close(directory_fd)
            directory_fd = child_fd
        fd = os.open(relative.parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                     dir_fd=directory_fd)
        try:
            before = os.fstat(fd)
            if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                    or not 0 <= before.st_size <= _MAX_SOURCE_BYTES):
                raise ValueError("Cache-Eingabe ist keine zulässige reguläre Datei")
            digest = hashlib.sha256()
            total = 0
            with os.fdopen(fd, "rb", closefd=False) as file:
                while chunk := file.read(min(1024 * 1024, _MAX_SOURCE_BYTES - total + 1)):
                    total += len(chunk)
                    if total > _MAX_SOURCE_BYTES:
                        raise ValueError("Cache-Eingabe ist zu groß")
                    digest.update(chunk)
            after = os.fstat(fd)
            if (total != before.st_size or after.st_size != before.st_size
                    or after.st_mtime_ns != before.st_mtime_ns
                    or after.st_ctime_ns != before.st_ctime_ns or after.st_nlink != 1):
                raise ValueError("Cache-Eingabe wurde während des Lesens geändert")
            return digest.hexdigest()
        finally:
            os.close(fd)
    finally:
        os.close(directory_fd)


def normalized_relative_path(path: str, source_root: str) -> str:
    lexical_root = Path(os.path.abspath(source_root))
    root = Path(source_root).resolve(strict=True)
    cursor = Path(lexical_root.anchor)
    for part in lexical_root.parts[1:]:
        cursor /= part
        if cursor.is_symlink():
            raise ValueError("Symlinks in gemeinsamen Quellpfaden sind nicht erlaubt")
    candidate = Path(path)
    # Do not allow a symlinked file or directory to turn a shared-root path into
    # an alias for a private location.
    lexical = Path(os.path.abspath(path))
    try:
        relative = lexical.relative_to(Path(os.path.abspath(source_root)))
    except ValueError as exc:
        raise ValueError("Pfad liegt außerhalb der gemeinsamen Quelle") from exc
    cursor = lexical_root
    for part in relative.parts:
        cursor /= part
        if cursor.is_symlink():
            raise ValueError("Symlinks in gemeinsamen Quellpfaden sind nicht erlaubt")
    resolved = candidate.resolve(strict=True)
    try:
        rel = resolved.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError("Pfad liegt außerhalb der gemeinsamen Quelle") from exc
    if not rel or rel == "." or len(rel) > _MAX_RELATIVE_PATH:
        raise ValueError("Ungültiger relativer Quellpfad")
    return rel


def _valid_relative(value: Any) -> bool:
    if not isinstance(value, str) or not value or len(value) > _MAX_RELATIVE_PATH:
        return False
    path = PurePosixPath(value)
    return (not path.is_absolute() and path.as_posix() == value
            and all(part not in ("", ".", "..") for part in path.parts)
            and "\\" not in value and "\x00" not in value and not value.endswith("/"))


def _entry_key(entry: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(
        [entry["source_id"], entry["relative_path"], entry["file_sha256"],
         entry["model_id"], entry["model_hash"], entry["preprocessing"],
         entry["model_version"], entry["dimensions"]],
        ensure_ascii=True, separators=(",", ":"),
    ).encode("ascii")).hexdigest()


class SharedCache:
    """Small immutable-object cache; reads are default and writes are opt-in.

    Manifest replacement is serialized with an exclusive lock file. A lock left
    by a crashed writer is deliberately not stolen: callers compute locally.
    Digests detect accidental corruption, not a malicious NAS writer: enabling
    reads trusts the cache administrators and filesystem ACLs.
    """

    def __init__(self, root: Path, *, writer: bool = False):
        self.root = Path(os.path.abspath(Path(root).expanduser()))
        self.writer = writer

    @staticmethod
    def _directory_flags() -> int:
        if (not hasattr(os, "O_NOFOLLOW") or os.open not in os.supports_dir_fd
                or os.mkdir not in os.supports_dir_fd or os.unlink not in os.supports_dir_fd
                or os.rename not in os.supports_dir_fd or os.link not in os.supports_dir_fd
                or os.stat not in os.supports_dir_fd):
            raise OSError("Sichere descriptor-relative Cache-I/O nicht verfügbar")
        return os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

    def _open_root(self, *, create: bool = False) -> int:
        flags = self._directory_flags()
        fd = os.open(self.root.anchor, flags)
        try:
            for part in self.root.parts[1:]:
                try:
                    child = os.open(part, flags, dir_fd=fd)
                except FileNotFoundError:
                    if not create:
                        raise
                    try:
                        os.mkdir(part, 0o700, dir_fd=fd)
                    except FileExistsError:
                        pass
                    child = os.open(part, flags, dir_fd=fd)
                os.close(fd)
                fd = child
            return fd
        except BaseException:
            os.close(fd)
            raise

    @classmethod
    def _open_child_dir(cls, parent_fd: int, name: str, *, create: bool = False) -> int:
        if not name or name in (".", "..") or "/" in name or "\\" in name:
            raise ValueError("Ungültiger Cache-Ordnername")
        flags = cls._directory_flags()
        try:
            return os.open(name, flags, dir_fd=parent_fd)
        except FileNotFoundError:
            if not create:
                raise
            try:
                os.mkdir(name, 0o700, dir_fd=parent_fd)
            except FileExistsError:
                pass
            return os.open(name, flags, dir_fd=parent_fd)

    def _check_tree(self, *, create: bool = False) -> None:
        root_fd = self._open_root(create=create)
        try:
            try:
                info = os.stat("manifest.json", dir_fd=root_fd, follow_symlinks=False)
                if stat.S_ISLNK(info.st_mode):
                    raise ValueError("Symlinks im gemeinsamen Cache sind nicht erlaubt")
            except FileNotFoundError:
                pass
            try:
                objects_fd = self._open_child_dir(root_fd, "objects")
            except FileNotFoundError:
                pass
            else:
                os.close(objects_fd)
        finally:
            os.close(root_fd)

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    def read_manifest(self) -> dict[str, Any]:
        root_fd = self._open_root()
        try:
            return self._read_manifest_at(root_fd)
        finally:
            os.close(root_fd)

    def _read_manifest_at(self, root_fd: int) -> dict[str, Any]:
        try:
            fd = os.open("manifest.json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=root_fd)
        except FileNotFoundError:
            return {"format": CACHE_FORMAT, "version": CACHE_VERSION, "entries": {}}
        try:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or info.st_size > _MAX_MANIFEST):
                raise ValueError("Ungültige Manifest-Datei")
            with os.fdopen(fd, "rb", closefd=False) as file:
                content = file.read(_MAX_MANIFEST + 1)
            if len(content) > _MAX_MANIFEST:
                raise ValueError("Manifest zu groß")
            raw = json.loads(content.decode("utf-8"), object_pairs_hook=self._unique_object)
        except (UnicodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
            raise ValueError("Ungültiges Shared-Cache-Manifest") from exc
        finally:
            os.close(fd)
        if (not isinstance(raw, dict) or raw.get("format") != CACHE_FORMAT
                or type(raw.get("version")) is not int or raw["version"] != CACHE_VERSION
                or not isinstance(raw.get("entries"), dict)
                or len(raw["entries"]) > _MAX_ENTRIES):
            raise ValueError("Ungültiges oder nicht unterstütztes Shared-Cache-Manifest")
        for key, entry in raw["entries"].items():
            if not isinstance(key, str) or not _HASH_RE.fullmatch(key) or not isinstance(entry, dict):
                raise ValueError("Ungültiger Manifest-Eintrag")
            if set(entry) != {"source_id", "relative_path", "file_sha256", "model_id",
                              "model_hash", "preprocessing", "model_version", "dimensions",
                              "object", "object_sha256"}:
                raise ValueError("Ungültiger Manifest-Eintrag")
            if (not isinstance(entry.get("source_id"), str)
                    or not _SOURCE_ID_RE.fullmatch(entry["source_id"])
                    or not _valid_relative(entry.get("relative_path"))
                    or not _is_sha256(entry.get("file_sha256"))
                    or not isinstance(entry.get("model_id"), str)
                    or not entry["model_id"] or len(entry["model_id"]) > 512
                    or not _is_sha256(entry.get("model_hash"))
                    or not _is_sha256(entry.get("preprocessing"))
                    or not isinstance(entry.get("model_version"), str)
                    or not entry["model_version"] or len(entry["model_version"]) > 256
                    or type(entry.get("dimensions")) is not int
                    or not 1 <= entry["dimensions"] <= _MAX_DIMENSIONS
                    or not _is_sha256(entry.get("object"))
                    or entry.get("object_sha256") != entry.get("object")
                    or _entry_key(entry) != key):
                raise ValueError("Ungültiger Manifest-Eintrag")
        return raw

    @staticmethod
    def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Doppelter JSON-Schlüssel")
            result[key] = value
        return result

    def _write_manifest_locked(self, root_fd: int, manifest: dict[str, Any]) -> None:
        value = {"format": CACHE_FORMAT, "version": CACHE_VERSION,
                 "entries": manifest["entries"]}
        content = json.dumps(value, ensure_ascii=True, sort_keys=True,
                             separators=(",", ":")).encode("utf-8")
        if len(content) > _MAX_MANIFEST:
            raise ValueError("Manifest zu groß")
        temp = f".manifest-{secrets.token_hex(16)}"
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o600, dir_fd=root_fd)
        opened = os.fstat(fd)
        try:
            with os.fdopen(fd, "wb") as file:
                file.write(content)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp, "manifest.json", src_dir_fd=root_fd, dst_dir_fd=root_fd)
        finally:
            try:
                info = os.stat(temp, dir_fd=root_fd, follow_symlinks=False)
                if (stat.S_ISREG(info.st_mode) and info.st_dev == opened.st_dev
                        and info.st_ino == opened.st_ino):
                    os.unlink(temp, dir_fd=root_fd)
            except FileNotFoundError:
                pass

    @staticmethod
    def _lock(root_fd: int) -> int:
        fd = os.open(".writer.lock", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o600, dir_fd=root_fd)
        os.write(fd, str(os.getpid()).encode("ascii"))
        os.fsync(fd)
        return fd

    @staticmethod
    def _unlock(root_fd: int, fd: int) -> None:
        opened = os.fstat(fd)
        os.close(fd)
        # Delete only the regular lock inode created by this writer.
        try:
            info = os.stat(".writer.lock", dir_fd=root_fd, follow_symlinks=False)
            if (stat.S_ISREG(info.st_mode) and info.st_dev == opened.st_dev
                    and info.st_ino == opened.st_ino):
                os.unlink(".writer.lock", dir_fd=root_fd)
        except FileNotFoundError:
            pass

    def store_object(self, content: bytes, *, suffix: str = ".f32") -> str:
        if not self.writer:
            raise PermissionError("Dieser Geräte-Cache ist schreibgeschützt")
        if suffix != ".f32" or len(content) > _MAX_DIMENSIONS * 4:
            raise ValueError("Ungültiges Cache-Objekt")
        root_fd = self._open_root(create=True)
        try:
            lock_fd = self._lock(root_fd)
            try:
                return self._store_object_at(root_fd, content, suffix)
            finally:
                self._unlock(root_fd, lock_fd)
        finally:
            os.close(root_fd)

    def _store_object_at(self, root_fd: int, content: bytes, suffix: str) -> str:
        if len(content) == 0 or len(content) % 4:
            raise ValueError("Ungültiges Cache-Vektorformat")
        vector = np.frombuffer(content, dtype="<f4")
        if (not np.isfinite(vector).all()
                or not np.isclose(np.linalg.norm(vector), 1.0, rtol=1e-3, atol=1e-3)):
            raise ValueError("Ungültiger Cache-Vektor")
        digest = hashlib.sha256(content).hexdigest()
        objects_fd = self._open_child_dir(root_fd, "objects", create=True)
        try:
            directory_fd = self._open_child_dir(objects_fd, digest[:2], create=True)
        finally:
            os.close(objects_fd)
        target = f"{digest}{suffix}"
        try:
            existing = self._read_object_at(directory_fd, target, digest, len(content))
            if existing == content:
                os.close(directory_fd)
                return digest
            raise ValueError("Cache-Objekt existiert mit falschem Inhalt")
        except FileNotFoundError:
            pass
        except BaseException:
            os.close(directory_fd)
            raise
        try:
            temp = f".object-{secrets.token_hex(16)}"
            fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=directory_fd)
            opened = os.fstat(fd)
            try:
                with os.fdopen(fd, "wb") as file:
                    file.write(content)
                    file.flush()
                    os.fsync(file.fileno())
                temp_info = os.stat(temp, dir_fd=directory_fd, follow_symlinks=False)
                if (not stat.S_ISREG(temp_info.st_mode) or temp_info.st_dev != opened.st_dev
                        or temp_info.st_ino != opened.st_ino):
                    raise ValueError("Temporäres Cache-Objekt wurde ersetzt")
                try:
                    os.link(temp, target, src_dir_fd=directory_fd, dst_dir_fd=directory_fd,
                            follow_symlinks=False)
                    target_info = os.stat(target, dir_fd=directory_fd, follow_symlinks=False)
                    if target_info.st_dev != opened.st_dev or target_info.st_ino != opened.st_ino:
                        raise ValueError("Cache-Objekt wurde ersetzt")
                except FileExistsError:
                    if self._read_object_at(directory_fd, target, digest, len(content)) != content:
                        raise ValueError("Cache-Objekt existiert mit falschem Inhalt")
            finally:
                try:
                    temp_info = os.stat(temp, dir_fd=directory_fd, follow_symlinks=False)
                    if (stat.S_ISREG(temp_info.st_mode) and temp_info.st_dev == opened.st_dev
                            and temp_info.st_ino == opened.st_ino):
                        os.unlink(temp, dir_fd=directory_fd)
                except FileNotFoundError:
                    pass
        finally:
            os.close(directory_fd)
        return digest

    @staticmethod
    def _read_object_at(directory_fd: int, name: str, digest: str, expected_size: int) -> bytes:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory_fd)
        try:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or info.st_size != expected_size):
                raise ValueError("Ungültiges Cache-Objekt")
            with os.fdopen(fd, "rb", closefd=False) as file:
                content = file.read(expected_size + 1)
        finally:
            os.close(fd)
        if len(content) != expected_size or hashlib.sha256(content).hexdigest() != digest:
            raise ValueError("Cache-Objekt beschädigt")
        vector = np.frombuffer(content, dtype="<f4")
        if (not np.isfinite(vector).all()
                or not np.isclose(np.linalg.norm(vector), 1.0, rtol=1e-3, atol=1e-3)):
            raise ValueError("Cache-Vektor ungültig")
        return content

    def put_embedding(self, model_id: str, model_hash: str, preprocessing: str,
                      model_version: str, dimensions: int, source_id: str,
                      relative_path: str, file_sha256: str, vector: bytes) -> dict[str, Any]:
        if not self.writer:
            raise PermissionError("Dieser Geräte-Cache ist schreibgeschützt")
        entry: dict[str, Any] = {
            "source_id": source_id, "relative_path": relative_path,
            "file_sha256": file_sha256, "model_id": model_id,
            "model_hash": model_hash, "preprocessing": preprocessing,
            "model_version": model_version, "dimensions": dimensions,
        }
        if (not _SOURCE_ID_RE.fullmatch(source_id) or not _valid_relative(relative_path)
                or not _is_sha256(file_sha256) or not _is_sha256(model_hash)
                or not _is_sha256(preprocessing) or type(dimensions) is not int
                or not 1 <= dimensions <= _MAX_DIMENSIONS or len(vector) != dimensions * 4
                or not isinstance(model_id, str) or not model_id or len(model_id) > 512
                or not isinstance(model_version, str) or not model_version
                or len(model_version) > 256):
            raise ValueError("Ungültige Cache-Einbettungsdaten")
        root_fd = self._open_root(create=True)
        lock_fd = None
        try:
            lock_fd = self._lock(root_fd)
            manifest = self._read_manifest_at(root_fd)
            digest = self._store_object_at(root_fd, vector, ".f32")
            entry["object"] = digest
            entry["object_sha256"] = digest
            manifest["entries"][_entry_key(entry)] = entry
            self._write_manifest_locked(root_fd, manifest)
        finally:
            try:
                if lock_fd is not None:
                    self._unlock(root_fd, lock_fd)
            finally:
                os.close(root_fd)
        return entry

    def get_embedding(self, model_id: str, model_hash: str, preprocessing: str,
                      model_version: str, source_id: str, relative_path: str,
                      file_sha256: str, dimensions: int) -> bytes | None:
        try:
            if (not _SOURCE_ID_RE.fullmatch(source_id) or not _valid_relative(relative_path)
                    or not _is_sha256(file_sha256) or not _is_sha256(model_hash)
                    or not _is_sha256(preprocessing) or type(dimensions) is not int
                    or not 1 <= dimensions <= _MAX_DIMENSIONS):
                return None
            expected = {
                "source_id": source_id, "relative_path": relative_path,
                "file_sha256": file_sha256, "model_id": model_id,
                "model_hash": model_hash, "preprocessing": preprocessing,
                "model_version": model_version, "dimensions": dimensions,
            }
            key = _entry_key(expected)
            root_fd = self._open_root()
            try:
                entry = self._read_manifest_at(root_fd)["entries"].get(key)
                if entry is None:
                    return None
                objects_fd = self._open_child_dir(root_fd, "objects")
                try:
                    directory_fd = self._open_child_dir(objects_fd, entry["object"][:2])
                finally:
                    os.close(objects_fd)
                try:
                    return self._read_object_at(
                        directory_fd, f'{entry["object"]}.f32', entry["object"], dimensions * 4)
                finally:
                    os.close(directory_fd)
            finally:
                os.close(root_fd)
        except (OSError, ValueError, TypeError, KeyError):
            return None
