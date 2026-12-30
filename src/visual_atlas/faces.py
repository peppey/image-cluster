"""Opt-in, lokales Gesichtsbackend; keine Anbindung an Sync oder Gesichtsdaten-HTTP.

Integration: Nach ausdrücklicher Einwilligung ``FaceStore(repo, backend)`` anlegen,
mit ``index_image(image_id)`` registrierte Bilder einzeln indexieren und die
Ergebnisse mit ``faces_for_image`` bzw. ``suggest`` lokal zur Prüfung anzeigen.
Nur ein ausdrückliches ``assign`` bestätigt eine Identität. ``mark_unknown``
unterdrückt Vorschläge für ein geprüftes unbekanntes Gesicht. ``people`` und
``confirmed_faces(person_id)`` liefern Personen und ihre bestätigten Gesichter
mit Bild-IDs; Vorschläge sind darin nie enthalten. ``create_person``,
``rename_person``, ``merge_people`` und ``delete_person`` verwalten Personen.
Bei Modellwechsel
werden beim erneuten Indexieren alte Gesichter und deren Zuordnungen verworfen.
``invalidate`` erlaubt gezieltes Neuindexieren; Änderungen am Bildhash und
Quellenlöschung invalidieren vorhandene Daten auch ohne Sync-Anpassung.
Der aufrufende Sync muss Änderungen zuerst erkennen und den Bildhash aktualisieren;
Änderungen direkt auf der Festplatte bleiben bis dahin unsichtbar.

Die Datenbank enthält sensible biometrische Vektoren und Namen im Klartext.
Zugriff auf DB, WAL, Backups und Speicherverzeichnis muss der Betreiber auf den
lokalen Benutzer beschränken; Löschung ist keine sichere physische Löschung.
Auf POSIX prüft der Store ein privates, dem Prozess gehörendes DB-Verzeichnis
(keine Gruppen-/Fremdrechte) und verweigert Symlinks/Hardlinks auf DB/WAL/SHM.
Diese Prüfung ersetzt weder Schutz von Backups noch Prüfung von Dateisystem-ACLs,
Netzlaufwerken und späteren Rechteänderungen. Windows-ACLs kann dieses Modul
nicht zuverlässig prüfen und verweigert dort deshalb die Initialisierung.
Keine Rohvektoren, Pfade oder Gesichtsausschnitte über eine API bereitstellen;
insbesondere keine LAN-Freigabe ohne eigenes Berechtigungs- und Schutzkonzept.
Dieses Modul protokolliert oder überträgt keine Bilder. Auch die aufrufende
Schicht darf keine Exceptions, Pfade oder biometrische Daten protokollieren
oder an Clients ausgeben. Die optionalen, explizit gestarteten Modell-Downloads
rufen ausschließlich fest gepinnte OpenCV-Zoo-Gewichte ab.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import queue
import re
import socket
import sqlite3
import stat
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.client import HTTPSConnection
from pathlib import Path
from typing import Callable, Protocol
from urllib.request import (HTTPRedirectHandler, HTTPSHandler, ProxyHandler,
                            Request, build_opener)

import numpy as np
import PIL
from PIL import Image

from .db import Repository
from .errors import ConflictError, FaceImageError
from .imaging import to_rgb

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS face_people (
        id TEXT PRIMARY KEY, name TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS face_scans (
        image_id INTEGER PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
        image_sha TEXT NOT NULL, model_hash TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS face_revisions (
        image_id INTEGER PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
        revision INTEGER NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS face_detections (
        id TEXT PRIMARY KEY,
        image_id INTEGER NOT NULL REFERENCES face_scans(image_id) ON DELETE CASCADE,
        x REAL NOT NULL, y REAL NOT NULL, w REAL NOT NULL, h REAL NOT NULL,
        confidence REAL NOT NULL, quality REAL NOT NULL,
        dim INTEGER NOT NULL, vector BLOB NOT NULL,
        state TEXT NOT NULL CHECK(state IN ('unreviewed', 'unknown', 'assigned')),
        person_id TEXT REFERENCES face_people(id),
        CHECK ((state = 'assigned') = (person_id IS NOT NULL))
    )""",
    """CREATE TABLE IF NOT EXISTS face_suggestion_rejections (
        face_id TEXT NOT NULL REFERENCES face_detections(id) ON DELETE CASCADE,
        person_id TEXT NOT NULL REFERENCES face_people(id) ON DELETE CASCADE,
        PRIMARY KEY(face_id, person_id)
    )""",
    "CREATE INDEX IF NOT EXISTS face_detections_image ON face_detections(image_id)",
    "CREATE INDEX IF NOT EXISTS face_detections_person ON face_detections(person_id)",
    """CREATE TRIGGER IF NOT EXISTS face_image_changed AFTER UPDATE OF sha256 ON images
       WHEN OLD.sha256 IS NOT NEW.sha256 BEGIN
           DELETE FROM face_scans WHERE image_id=NEW.id;
           INSERT INTO face_revisions(image_id, revision) VALUES (NEW.id, 1)
           ON CONFLICT(image_id) DO UPDATE SET revision=revision+1;
       END""",
)
_MAX_UNNAMED_FACES = 4000
_MAX_UNNAMED_DOT_WORK = 2_500_000_000  # approximate scalar multiply-add budget
_MAX_FILE_BYTES = 128 * 1024 * 1024
_MAX_PIXELS = 40_000_000
_MAX_TRUST_RECORDS = 256
_MAX_DIRECTORY_ENTRIES = 2048
_MAX_TRUST_BYTES = 1024
_MAX_CHECKSUM_BYTES = 4096
_MODEL_FILENAME = re.compile(r"(yunet|sface)-([0-9a-f]{64})-([0-9a-f]{32})\.onnx")
_PINNED_MODEL_SHA256 = {
    "yunet": {
        "face_detection_yunet_2023mar.onnx":
            "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    },
    "sface": {
        "face_recognition_sface_2021dec.onnx":
            "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    },
}
_OPENCV_ZOO_COMMIT = "48b10fa505aeb51fbd127fc60a5c660040e823b7"
_PINNED_FACE_DOWNLOADS = {
    "yunet": {
        "filename": "face_detection_yunet_2023mar.onnx",
        "version": "2023mar",
        "size": 232_589,
        "license": "MIT",
        "attribution": "YuNet, Copyright 2020 Shiqi Yu",
        "commit": _OPENCV_ZOO_COMMIT,
        "url": (f"https://media.githubusercontent.com/media/opencv/opencv_zoo/"
                f"{_OPENCV_ZOO_COMMIT}/models/face_detection_yunet/"
                "face_detection_yunet_2023mar.onnx"),
    },
    "sface": {
        "filename": "face_recognition_sface_2021dec.onnx",
        "version": "2021dec",
        "size": 38_696_353,
        "license": "Apache-2.0",
        "attribution": "SFace, contributed by Yaoyao Zhong",
        "commit": _OPENCV_ZOO_COMMIT,
        "url": (f"https://media.githubusercontent.com/media/opencv/opencv_zoo/"
                f"{_OPENCV_ZOO_COMMIT}/models/face_recognition_sface/"
                "face_recognition_sface_2021dec.onnx"),
    },
}
_FACE_DOWNLOAD_TIMEOUT = 120
_FACE_DOWNLOAD_CHUNK = 64 * 1024
_FACE_DNS_RESOLVER_SLOT = threading.BoundedSemaphore(4)


class FaceModelDownloadCancelled(Exception):
    """Raised when an explicitly requested model download is cancelled."""


def face_model_download_info() -> dict[str, dict[str, object]]:
    return {
        kind: {key: value for key, value in model.items() if key != "url"}
        for kind, model in _PINNED_FACE_DOWNLOADS.items()
    }


class _RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _DownloadConnection:
    def __init__(self):
        self.connection = None
        self.response = None

    def socket(self):
        response = self.response
        if response is not None:
            try:
                return response.fp.raw._sock
            except AttributeError:
                return None
        connection = self.connection
        return getattr(connection, "sock", None)


class _DeadlineHTTPSConnection(HTTPSConnection):
    def __init__(self, host, *, cancelled: threading.Event, deadline: float,
                 **kwargs):
        super().__init__(host, **kwargs)
        self._download_cancelled = cancelled
        self._download_deadline = deadline

    def connect(self):
        _check_download_interrupt(self._download_cancelled, self._download_deadline)
        resolved = queue.Queue(maxsize=1)
        if not _FACE_DNS_RESOLVER_SLOT.acquire(blocking=False):
            raise OSError("Vorherige DNS-Auflösung läuft noch")

        def resolve():
            try:
                resolved.put((socket.getaddrinfo(
                    self.host, self.port, 0, socket.SOCK_STREAM), None))
            except OSError as exc:
                resolved.put((None, exc))
            finally:
                _FACE_DNS_RESOLVER_SLOT.release()

        resolver = threading.Thread(target=resolve, daemon=True)
        try:
            resolver.start()
        except BaseException:
            _FACE_DNS_RESOLVER_SLOT.release()
            raise
        while True:
            _check_download_interrupt(self._download_cancelled, self._download_deadline)
            try:
                addresses, error = resolved.get(timeout=min(
                    0.01, max(0.001, self._download_deadline - time.monotonic())))
                break
            except queue.Empty:
                continue
        if error is not None:
            raise error
        if not addresses:
            raise OSError("OpenCV-Zoo-Host konnte nicht aufgelöst werden")

        last_error = None
        for family, socktype, proto, _canonname, sockaddr in addresses:
            _check_download_interrupt(self._download_cancelled, self._download_deadline)
            connection_socket = socket.socket(family, socktype, proto)
            self.sock = connection_socket
            connected = False
            try:
                remaining = self._download_deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Modell-Download-Zeitlimit erreicht")
                connection_socket.settimeout(min(10, remaining))
                if self.source_address:
                    connection_socket.bind(self.source_address)
                connection_socket.connect(sockaddr)
                connection_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.sock = self._context.wrap_socket(
                    connection_socket, server_hostname=self.host,
                    do_handshake_on_connect=False)
                self.sock.do_handshake()
                _check_download_interrupt(self._download_cancelled, self._download_deadline)
                connected = True
                return
            except OSError as exc:
                last_error = exc
                _check_download_interrupt(self._download_cancelled, self._download_deadline)
            finally:
                if not connected and self.sock is not None:
                    self.sock.close()
                    self.sock = None
        if last_error is not None:
            raise last_error
        raise OSError("Verbindung zu OpenCV Zoo fehlgeschlagen")


class _DeadlineHTTPSHandler(HTTPSHandler):
    def __init__(self, download_connection: _DownloadConnection,
                 cancelled: threading.Event, deadline: float):
        super().__init__()
        self.download_connection = download_connection
        self.cancelled = cancelled
        self.deadline = deadline

    def https_open(self, req):
        def connection_factory(host, **kwargs):
            connection = _DeadlineHTTPSConnection(
                host, cancelled=self.cancelled, deadline=self.deadline, **kwargs)
            self.download_connection.connection = connection
            return connection

        response = self.do_open(connection_factory, req, context=self._context)
        self.download_connection.response = response
        return response


def _download_response_socket(response):
    try:
        return response.fp.raw._sock
    except AttributeError:
        raise OSError("Downloadverbindung unterstützt keine begrenzten Reads") from None


def _download_response_finished(response, response_socket) -> bool:
    if getattr(response, "isclosed", lambda: False)():
        return True
    if getattr(response, "length", None) == 0:
        return True
    if getattr(response, "fp", None) is None:
        return True
    try:
        fileno = getattr(response_socket, "fileno", None)
        if fileno is not None and fileno() < 0:
            return True
    except OSError:
        return True
    return False


def _watch_download(download_connection: _DownloadConnection,
                    cancelled: threading.Event,
                    stopped: threading.Event, expired: threading.Event,
                    deadline: float) -> None:
    while not stopped.is_set():
        remaining = deadline - time.monotonic()
        interrupt = cancelled.is_set() or remaining <= 0
        if remaining <= 0:
            expired.set()
        if interrupt:
            response_socket = download_connection.socket()
            if response_socket is not None:
                try:
                    response_socket.shutdown(socket.SHUT_RDWR)
                except OSError:
                    stopped.wait(0.001)
                    continue
                return
        stopped.wait(max(0.001, min(remaining, 0.01)))


def _check_download_interrupt(cancelled: threading.Event, deadline: float,
                              expired: threading.Event | None = None) -> None:
    if cancelled.is_set():
        raise FaceModelDownloadCancelled
    if (expired is not None and expired.is_set()) or time.monotonic() >= deadline:
        raise TimeoutError("Modell-Download-Zeitlimit erreicht")


def download_face_model(root: Path, kind: str, *,
                        cancelled: threading.Event,
                        progress: Callable[[int, int], None],
                        deadline: float | None = None) -> Path:
    """Fetches one pinned OpenCV Zoo artifact into the private model registry."""
    model_info = _PINNED_FACE_DOWNLOADS.get(kind)
    if model_info is None:
        raise ValueError("Unbekannter Modelltyp")
    digest = _PINNED_MODEL_SHA256[kind][model_info["filename"]]
    directory = _open_faces_directory(root, create=True)
    temporary = f".face-download-{uuid.uuid4().hex}.onnx"
    target = root / "models" / "faces" / temporary
    fd = None
    created_info = None
    imported_target = None
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o600, dir_fd=directory)
        created_info = os.fstat(fd)
        if cancelled.is_set():
            raise FaceModelDownloadCancelled
        request = Request(model_info["url"], headers={"Accept-Encoding": "identity"})
        download_connection = _DownloadConnection()
        deadline = deadline if deadline is not None else time.monotonic() + _FACE_DOWNLOAD_TIMEOUT
        count = 0
        hasher = hashlib.sha256()
        progress(0, model_info["size"])
        _check_download_interrupt(cancelled, deadline)
        open_timeout = min(10, deadline - time.monotonic())
        if open_timeout <= 0:
            raise TimeoutError("Modell-Download-Zeitlimit erreicht")
        stopped, expired = threading.Event(), threading.Event()
        opener = build_opener(ProxyHandler({}), _RejectRedirects(),
                              _DeadlineHTTPSHandler(download_connection, cancelled, deadline))
        watcher = threading.Thread(
            target=_watch_download,
            args=(download_connection, cancelled, stopped, expired, deadline),
            daemon=True)
        watcher.start()
        try:
            with opener.open(request, timeout=open_timeout) as response:
                download_connection.response = response
                _check_download_interrupt(cancelled, deadline, expired)
                if (getattr(response, "status", 200) != 200
                        or response.geturl() != model_info["url"]):
                    raise ValueError("Unerwartete Download-URL")
                content_length = response.headers.get("Content-Length")
                if content_length is not None and (
                        not content_length.isdecimal()
                        or int(content_length) != model_info["size"]):
                    raise ValueError("Ungültige Downloadgröße")
                response_socket = _download_response_socket(response)
                while True:
                    _check_download_interrupt(cancelled, deadline, expired)
                    if _download_response_finished(response, response_socket):
                        break
                    response_socket.settimeout(min(10, max(0.001, deadline - time.monotonic())))
                    chunk = response.read1(_FACE_DOWNLOAD_CHUNK)
                    _check_download_interrupt(cancelled, deadline, expired)
                    if not chunk:
                        break
                    count += len(chunk)
                    if count > model_info["size"]:
                        raise ValueError("Download überschreitet die erwartete Größe")
                    hasher.update(chunk)
                    view = memoryview(chunk)
                    while view:
                        written = os.write(fd, view)
                        if written <= 0:
                            raise OSError("Modell konnte nicht gespeichert werden")
                        view = view[written:]
                    progress(count, model_info["size"])
        except OSError:
            _check_download_interrupt(cancelled, deadline, expired)
            raise
        finally:
            stopped.set()
            watcher.join()
        _check_download_interrupt(cancelled, deadline, expired)
        if count != model_info["size"] or hasher.hexdigest() != digest:
            raise ValueError("Modellintegrität fehlgeschlagen")
        os.fsync(fd)
        os.close(fd)
        fd = None
        _check_download_interrupt(cancelled, deadline, expired)
        imported_target = import_face_model(target, root, kind, digest)
        return imported_target
    finally:
        if fd is not None:
            os.close(fd)
        if created_info is not None:
            try:
                current = os.stat(temporary, dir_fd=directory, follow_symlinks=False)
                if (current.st_dev, current.st_ino) == (created_info.st_dev, created_info.st_ino):
                    os.unlink(temporary, dir_fd=directory)
            except FileNotFoundError:
                pass
            except BaseException:
                if imported_target is not None:
                    try:
                        discard_imported_face_model(root, imported_target)
                    except BaseException:
                        pass
                raise
        os.close(directory)


def _matches_model_filename(name: str, kind: str, digest: str) -> bool:
    match = _MODEL_FILENAME.fullmatch(name)
    return bool(match and match.group(1) == kind and match.group(2) == digest)


def pinned_face_model_sha256(kind: str, filename: str) -> str | None:
    """Returns only independently pinned OpenCV Zoo model digests."""
    return _PINNED_MODEL_SHA256.get(kind, {}).get(filename)


def selected_checksum_sha256(path: Path, model: Path) -> str:
    """Reads a separately selected sha256sum file without following links."""
    if (not path.is_absolute() or not model.is_absolute() or path.parent == model.parent
            or not model.name or "\n" in model.name or "\r" in model.name):
        raise ValueError("Ungültige Prüfsummendatei")
    directory = _open_directory(path.parent)
    try:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                     dir_fd=directory)
        try:
            before = os.fstat(fd)
            if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                    or not 0 < before.st_size <= _MAX_CHECKSUM_BYTES):
                raise ValueError("Ungültige Prüfsummendatei")
            contents = bytearray()
            while len(contents) <= _MAX_CHECKSUM_BYTES:
                chunk = os.read(fd, _MAX_CHECKSUM_BYTES + 1 - len(contents))
                if not chunk:
                    break
                contents.extend(chunk)
            after = os.fstat(fd)
            current = os.stat(path.name, dir_fd=directory, follow_symlinks=False)
            if (len(contents) != before.st_size or len(contents) > _MAX_CHECKSUM_BYTES
                    or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns,
                        before.st_ctime_ns)
                    != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns,
                        after.st_ctime_ns)
                    or (current.st_dev, current.st_ino, current.st_nlink)
                    != (before.st_dev, before.st_ino, 1)):
                raise ValueError("Prüfsummendatei wurde geändert")
        finally:
            os.close(fd)
    finally:
        os.close(directory)
    try:
        text = contents.decode("ascii")
    except UnicodeError:
        raise ValueError("Ungültige Prüfsummendatei") from None
    match = re.fullmatch(r"([a-fA-F0-9]{64}) ([ *])([^\r\n]+)(?:\r?\n)?", text)
    if not match or match.group(3) != model.name:
        raise ValueError("Prüfsumme muss genau zur ausgewählten Modelldatei passen")
    return match.group(1).lower()


def discover_face_models(root: Path) -> dict[str, str | None]:
    """Findet nur registrierte, erneut geprüfte Modelle im privaten Datenordner."""
    result: dict[str, str | None] = {"yunet": None, "sface": None}
    try:
        directory = _open_faces_directory(root)
    except (OSError, ValueError):
        return result
    try:
        try:
            records = _trust_record_names(directory)
        except (OSError, ValueError):
            return result
        for record in records:
            try:
                data = _read_trust_record(directory, record)
                kind, name, digest = data["kind"], data["file"], data["sha256"]
                if result[kind] is None:
                    _verify_registered_model(directory, name, kind, digest)
                    result[kind] = str(root / "models" / "faces" / name)
            except Exception:
                # Auch OpenCV-Fehler dürfen weder Pfade ausgeben noch Modelle freigeben.
                continue
        return result
    finally:
        os.close(directory)


def _open_directory(path: Path, *, protected: bool = False) -> int:
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("Absoluter Pfad ohne Traversierung erforderlich")
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for component in path.parts[1:]:
            next_fd = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                              dir_fd=fd)
            os.close(fd)
            fd = next_fd
            info = os.fstat(fd)
            if protected and (info.st_uid not in (0, os.geteuid())
                              or (info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX)):
                raise ValueError("Verzeichnisweg ist nicht geschützt")
        return fd
    except BaseException:
        os.close(fd)
        raise


def _open_faces_directory(root: Path, *, create: bool = False) -> int:
    if (os.name != "posix" or not hasattr(os, "O_NOFOLLOW")
            or not hasattr(os, "O_DIRECTORY")):
        raise ValueError("Sicherer Modellzugriff ist auf dieser Plattform nicht verfügbar")
    root_fd = _open_directory(root, protected=True)
    try:
        root_info = os.fstat(root_fd)
        if root_info.st_uid != os.geteuid() or root_info.st_mode & 0o077:
            raise ValueError("Datenordner ist nicht privat")
        models_fd = os.open("models", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                            dir_fd=root_fd)
        try:
            models_info = os.fstat(models_fd)
            if models_info.st_uid != os.geteuid() or models_info.st_mode & 0o022:
                raise ValueError("Modellordner ist nicht geschützt")
            if create:
                try:
                    os.mkdir("faces", 0o700, dir_fd=models_fd)
                except FileExistsError:
                    pass
            faces_fd = os.open("faces", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                               dir_fd=models_fd)
        finally:
            os.close(models_fd)
    finally:
        os.close(root_fd)
    faces_info = os.fstat(faces_fd)
    if faces_info.st_uid != os.geteuid() or faces_info.st_mode & 0o077:
        os.close(faces_fd)
        raise ValueError("Gesichtsmodellordner ist nicht privat")
    return faces_fd


def _private_file_info(fd: int, maximum: int) -> os.stat_result:
    info = os.fstat(fd)
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or info.st_uid != os.geteuid() or info.st_mode & 0o077
            or not 0 < info.st_size <= maximum):
        raise ValueError("Unsichere Datei")
    return info


def _trust_record_names(directory: int) -> list[str]:
    records: list[str] = []
    with os.scandir(directory) as entries:
        for count, entry in enumerate(entries, 1):
            if count > _MAX_DIRECTORY_ENTRIES:
                raise ValueError("Zu viele Dateien im Modellordner")
            if re.fullmatch(r"\.trust-(?:yunet|sface)-[0-9a-f]{32}\.json", entry.name):
                records.append(entry.name)
                if len(records) > _MAX_TRUST_RECORDS:
                    raise ValueError("Zu viele Vertrauenseinträge")
    return sorted(records)


def _read_private_at(directory: int, name: str, maximum: int, *, hash_only: bool = False) -> bytes:
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    try:
        before = _private_file_info(fd, maximum)
        data = bytearray()
        digest = hashlib.sha256()
        count = 0
        while count <= maximum:
            chunk = os.read(fd, min(1024 * 1024, maximum + 1 - count))
            if not chunk:
                break
            count += len(chunk)
            if hash_only:
                digest.update(chunk)
            else:
                data.extend(chunk)
        after = _private_file_info(fd, maximum)
        current = os.stat(name, dir_fd=directory, follow_symlinks=False)
        if (count != before.st_size or count > maximum
                or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
                or (current.st_dev, current.st_ino, current.st_nlink)
                != (before.st_dev, before.st_ino, 1)):
            raise ValueError("Datei wurde geändert")
        return digest.digest() if hash_only else bytes(data)
    finally:
        os.close(fd)


def _read_trust_record(directory: int, name: str) -> dict[str, str]:
    def unique_pairs(pairs: list[tuple[str, str]]) -> dict[str, str]:
        data: dict[str, str] = {}
        for key, value in pairs:
            if key in data:
                raise ValueError("Doppelter Registereintrag")
            data[key] = value
        return data

    data = json.loads(_read_private_at(directory, name, _MAX_TRUST_BYTES),
                      object_pairs_hook=unique_pairs)
    if (not isinstance(data, dict) or set(data) != {"kind", "file", "sha256"}
            or not all(isinstance(value, str) for value in data.values())):
        raise ValueError("Ungültiges Vertrauensregister")
    kind, filename, digest = data["kind"], data["file"], data["sha256"]
    if (kind not in ("yunet", "sface") or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or not _matches_model_filename(filename, kind, digest)
            or not name.startswith(f".trust-{kind}-")):
        raise ValueError("Ungültiges Vertrauensregister")
    return data


def _verify_registered_model(directory: int, name: str, kind: str, digest: str) -> bytes:
    model = _read_private_at(directory, name, _MAX_FILE_BYTES)
    if hashlib.sha256(model).hexdigest() != digest:
        raise ValueError("Modellintegrität fehlgeschlagen")
    _check_model_type(model, kind)
    if _read_private_at(directory, name, _MAX_FILE_BYTES, hash_only=True).hex() != digest:
        raise ValueError("Modellintegrität fehlgeschlagen")
    return model


def _verify_model_set(root: Path, requested: dict[str, Path], *,
                      check_type: bool) -> dict[str, bytes]:
    directory_path = root / "models" / "faces"
    if any(path.parent != directory_path for path in requested.values()):
        raise ValueError("Modell nicht im privaten Register")
    directory = _open_faces_directory(root)
    try:
        found: dict[str, tuple[str, dict[str, str]]] = {}
        for record in _trust_record_names(directory):
            try:
                data = _read_trust_record(directory, record)
            except (OSError, ValueError, UnicodeError, RecursionError):
                continue
            kind = data["kind"]
            if kind in requested and kind not in found and data["file"] == requested[kind].name:
                found[kind] = (record, data)
        if set(found) != set(requested):
            raise ValueError("Modell ist nicht vertrauenswürdig registriert")
        models: dict[str, bytes] = {}
        for kind, (record, data) in found.items():
            model = _read_private_at(directory, data["file"], _MAX_FILE_BYTES)
            if hashlib.sha256(model).hexdigest() != data["sha256"]:
                raise ValueError("Modellintegrität fehlgeschlagen")
            if check_type:
                _check_model_type(model, kind)
            models[kind] = model
        for record, data in found.values():
            if (_read_private_at(directory, data["file"], _MAX_FILE_BYTES, hash_only=True).hex()
                    != data["sha256"] or _read_trust_record(directory, record) != data):
                raise ValueError("Modellintegrität fehlgeschlagen")
        return models
    finally:
        os.close(directory)


def verify_face_models(root: Path, yunet: Path, sface: Path) -> None:
    """Prüft für beide konkreten Pfade Register, Rechte, Hash und Modelltyp."""
    _verify_model_set(root, {"yunet": yunet, "sface": sface}, check_type=True)


def verify_face_model(root: Path, kind: str, model: Path) -> None:
    """Prüft einen konkret ausgewählten Registereintrag."""
    if kind not in ("yunet", "sface"):
        raise ValueError("Unbekannter Modelltyp")
    _verify_model_set(root, {kind: model}, check_type=True)


def face_model_snapshot(root: Path, yunet: Path, sface: Path) -> tuple[object, ...]:
    """Erkennt Änderungen an bereits verifizierten Modellen ohne erneutes Laden."""
    requested = {"yunet": yunet, "sface": sface}
    if any(path.parent != root / "models" / "faces" for path in requested.values()):
        raise ValueError("Modell nicht im privaten Register")
    directory = _open_faces_directory(root)
    try:
        info = os.fstat(directory)
        snapshot: list[object] = [info.st_dev, info.st_ino]
        found: dict[str, tuple[object, ...]] = {}
        for record in _trust_record_names(directory):
            try:
                data = _read_trust_record(directory, record)
            except (OSError, ValueError, UnicodeError, RecursionError):
                continue
            kind = data["kind"]
            if kind not in found and data["file"] == requested[kind].name:
                fd = os.open(data["file"], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                             dir_fd=directory)
                try:
                    model = _private_file_info(fd, _MAX_FILE_BYTES)
                    current = os.stat(data["file"], dir_fd=directory, follow_symlinks=False)
                    if (current.st_dev, current.st_ino, current.st_nlink) != (
                            model.st_dev, model.st_ino, 1):
                        raise ValueError("Modell wurde ersetzt")
                    found[kind] = (record, data["file"], data["sha256"], model.st_dev,
                                   model.st_ino, model.st_size, model.st_mode,
                                   model.st_uid, model.st_mtime_ns, model.st_ctime_ns)
                finally:
                    os.close(fd)
        if set(found) != set(requested):
            raise ValueError("Modell ist nicht vertrauenswürdig registriert")
        snapshot.extend(found[kind] for kind in ("yunet", "sface"))
        return tuple(snapshot)
    finally:
        os.close(directory)


def register_face_model(root: Path, model: Path, kind: str, expected_sha256: str) -> str:
    """Registriert ein zuvor ausdrücklich bestätigtes Importmodell atomar."""
    digest = expected_sha256.lower()
    if (kind not in ("yunet", "sface") or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or model.parent != root / "models" / "faces"
            or not _matches_model_filename(model.name, kind, digest)):
        raise ValueError("Ungültiger Registereintrag")
    directory = _open_faces_directory(root)
    try:
        if len(_trust_record_names(directory)) >= _MAX_TRUST_RECORDS:
            raise ValueError("Zu viele Vertrauenseinträge")
        _verify_registered_model(directory, model.name, kind, digest)
        name = f".trust-{kind}-{uuid.uuid4().hex}.json"
        temporary = f".pending-{uuid.uuid4().hex}"
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                     0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump({"kind": kind, "file": model.name, "sha256": digest}, file)
                file.flush()
                os.fsync(file.fileno())
            os.link(temporary, name, src_dir_fd=directory, dst_dir_fd=directory,
                    follow_symlinks=False)
        finally:
            os.unlink(temporary, dir_fd=directory)
        try:
            os.fsync(directory)
        except OSError:
            try:
                os.unlink(name, dir_fd=directory)
            except OSError:
                pass
            raise
        return name
    finally:
        os.close(directory)


def discard_face_registration(root: Path, name: str) -> None:
    """Entfernt einen neu angelegten Eintrag nach fehlgeschlagenem Speichern."""
    if not re.fullmatch(r"\.trust-(?:yunet|sface)-[0-9a-f]{32}\.json", name):
        raise ValueError("Ungültiger Registereintrag")
    directory = _open_faces_directory(root)
    try:
        os.unlink(name, dir_fd=directory)
        os.fsync(directory)
    finally:
        os.close(directory)


def discard_imported_face_model(root: Path, model: Path) -> None:
    """Removes only an unneeded, generated model file from the private registry."""
    if (model.parent != root / "models" / "faces"
            or not _MODEL_FILENAME.fullmatch(model.name)):
        raise ValueError("Ungültiger Modellpfad")
    directory = _open_faces_directory(root)
    try:
        match = _MODEL_FILENAME.fullmatch(model.name)
        assert match is not None
        if any(_read_trust_record(directory, name)["file"] == model.name
               for name in _trust_record_names(directory)):
            raise ValueError("Registriertes Modell bleibt erhalten")
        fd = os.open(model.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                     dir_fd=directory)
        try:
            info = _private_file_info(fd, _MAX_FILE_BYTES)
            if _read_private_at(directory, model.name, _MAX_FILE_BYTES,
                                hash_only=True).hex() != match.group(2):
                raise ValueError("Modellintegrität fehlgeschlagen")
            current = os.stat(model.name, dir_fd=directory, follow_symlinks=False)
            if (current.st_dev, current.st_ino, current.st_nlink) != (
                    info.st_dev, info.st_ino, 1):
                raise ValueError("Modell wurde ersetzt")
            os.unlink(model.name, dir_fd=directory)
            os.fsync(directory)
        finally:
            os.close(fd)
    finally:
        os.close(directory)


def _check_model_type(model_bytes: bytes, kind: str) -> None:
    """Prüft die für den jeweiligen OpenCV-Zoo-Modelltyp benötigte Schnittstelle."""
    import cv2

    if kind == "yunet":
        model = cv2.FaceDetectorYN.create("onnx", model_bytes, b"", (320, 320))
        if model is None:
            raise ValueError("Kein Detektor")
        _, rows = model.detect(np.zeros((320, 320, 3), dtype=np.uint8))
        if rows is not None and (len(rows.shape) != 2 or rows.shape[1] != 15
                                 or not np.isfinite(rows).all()):
            raise ValueError("Ungültige Detektorausgabe")
    elif kind == "sface":
        model = cv2.FaceRecognizerSF.create("onnx", model_bytes, b"")
        if model is None:
            raise ValueError("Kein Erkenner")
        vector = np.asarray(model.feature(np.zeros((112, 112, 3), dtype=np.uint8)))
        if vector.size != 128 or not np.isfinite(vector).all():
            raise ValueError("Ungültige Erkennerausgabe")
    else:
        raise ValueError("Unbekannter Modelltyp")


def import_face_model(source: Path, root: Path, kind: str, expected_sha256: str) -> Path:
    """Kopiert nur ein ausdrücklich vertrauenswürdig identifiziertes Modell."""
    if (os.name != "posix" or not hasattr(os, "O_NOFOLLOW")
            or not hasattr(os, "O_DIRECTORY")):
        raise ValueError("Sicherer Import ist auf dieser Plattform nicht verfügbar")
    if kind == "yunet":
        model_kind = "yunet"
    elif kind == "sface":
        model_kind = "sface"
    else:
        raise ValueError("Ungültiger Modelltyp oder SHA-256")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise ValueError("Ungültiger Modelltyp oder SHA-256")
    expected_digest = bytes.fromhex(expected_sha256)
    if not source.is_absolute() or source.suffix.casefold() != ".onnx":
        raise ValueError("Ungültige Modelldatei")

    source_dir = _open_directory(source.parent)
    try:
        source_fd = os.open(source.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                            dir_fd=source_dir)
    finally:
        os.close(source_dir)
    try:
        info = os.fstat(source_fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or not 0 < info.st_size <= _MAX_FILE_BYTES):
            raise ValueError("Ungültige Modelldatei")
        model = bytearray()
        digest = hashlib.sha256()
        while len(model) <= _MAX_FILE_BYTES:
            chunk = os.read(source_fd, min(1024 * 1024, _MAX_FILE_BYTES + 1 - len(model)))
            if not chunk:
                break
            model.extend(chunk)
            digest.update(chunk)
        after = os.fstat(source_fd)
        if (len(model) != info.st_size or len(model) > _MAX_FILE_BYTES
                or (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
                != (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                or after.st_nlink != 1 or digest.digest() != expected_digest):
            raise ValueError("Modelldatei geändert oder Prüfsumme falsch")
        model_bytes = bytes(model)
        _check_model_type(model_bytes, model_kind)
        faces_fd = _open_faces_directory(root, create=True)
        try:
            temp_name = f".face-model-{uuid.uuid4().hex}.onnx"
            out_fd = os.open(temp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=faces_fd)
            linked = False
            try:
                with os.fdopen(out_fd, "wb") as out:
                    out.write(model_bytes)
                    out.flush()
                    os.fsync(out.fileno())
                name = f"{model_kind}-{digest.hexdigest()}-{uuid.uuid4().hex}.onnx"
                os.link(temp_name, name, src_dir_fd=faces_fd, dst_dir_fd=faces_fd,
                        follow_symlinks=False)
                linked = True
                os.fsync(faces_fd)
                return root / "models" / "faces" / name
            except BaseException:
                if linked:
                    try:
                        os.unlink(name, dir_fd=faces_fd)
                    except OSError:
                        pass
                raise
            finally:
                os.unlink(temp_name, dir_fd=faces_fd)
        finally:
            os.close(faces_fd)
    finally:
        os.close(source_fd)


@dataclass(frozen=True)
class Detection:
    """Bounding-Box in Pixeln des EXIF-orientierten Bildes; Vektor bleibt intern."""

    box: tuple[float, float, float, float]
    confidence: float
    quality: float
    vector: np.ndarray = field(repr=False, compare=False)


@dataclass(frozen=True)
class Face:
    id: str
    image_id: int
    box: tuple[float, float, float, float]
    confidence: float
    quality: float
    uncertainty: float
    state: str
    person_id: str | None


@dataclass(frozen=True)
class Suggestion:
    person_id: str
    similarity: float
    margin: float | None
    tier: str = "strong"
    reference_count: int = 1


# These are conservative local review heuristics, not calibrated face-match
# probabilities. Keep the existing high-confidence band unchanged. The wider
# band requires multiple explicitly confirmed reference images and separation
# from competing people; it never creates an assignment.
_MAX_RANKED_SEARCH_FACES = 4000
_MAX_RANKED_SEARCH_COMPARISONS = 250_000
_REFERENCE_QUALITY = 0.80
_MIN_SUGGESTION_QUALITY = 0.75
_STRONG_SIMILARITY = 0.85
_STRONG_MARGIN = 0.10
_TENTATIVE_SIMILARITY = 0.78
_TENTATIVE_LOWER_QUALITY_SIMILARITY = 0.82
_TENTATIVE_MARGIN = 0.15
# Explicit expanded-review mode only; not a new identity threshold.
_BROADER_SIMILARITY = 0.72
_BROADER_LOWER_QUALITY_SIMILARITY = 0.82
_BROADER_MARGIN = 0.18



def _stored_face_vector(row: sqlite3.Row) -> np.ndarray | None:
    raw = row["vector"]
    if not raw or len(raw) % 4 or len(raw) > 16384:
        return None
    vector = np.frombuffer(raw, dtype="<f4")
    if vector.size != row["dim"] or not np.isfinite(vector).all():
        return None
    norm = float(np.linalg.norm(vector.astype(np.float64)))
    if not 0.99 <= norm <= 1.01:
        return None
    return np.asarray(vector / norm, dtype=np.float32)


class FaceBackend(Protocol):
    """Der Hash muss Gewichte, Laufzeit und alle indexrelevanten Parameter abdecken."""

    @property
    def model_hash(self) -> str: ...

    def analyze(self, image: Image.Image) -> list[Detection]: ...


class YuNetSFace:
    """CPU-Backend mit expliziten lokalen ONNX-Dateien und optionalem OpenCV.

    OpenCV mit FaceDetectorYN und FaceRecognizerSF muss separat installiert sein.
    Nur zuvor bestätigte und registrierte Importmodelle werden geladen.
    Eine Instanz serialisiert ihre OpenCV-Aufrufe.
    """

    def __init__(self, yunet: Path, sface: Path, *, score_threshold: float = 0.9):
        if not math.isfinite(score_threshold) or not 0.9 <= score_threshold <= 1:
            raise ValueError("score_threshold muss zwischen 0,9 und 1 liegen")
        paths = (Path(yunet), Path(sface))
        try:
            root = paths[0].parents[2]
        except IndexError:
            raise ValueError("Modell ist nicht vertrauenswürdig registriert") from None
        models = _verify_model_set(root, {"yunet": paths[0], "sface": paths[1]},
                                   check_type=True)
        # Kein impliziter Import, Modellaufruf oder Download beim Modulimport.
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("OpenCV mit YuNet/SFace ist erforderlich") from exc
        hashes = tuple(hashlib.sha256(models[kind]).hexdigest()
                       for kind in ("yunet", "sface"))
        try:
            self._detector = cv2.FaceDetectorYN.create(
                "onnx", models["yunet"], b"", (320, 320), score_threshold, 0.3, 5000
            )
            self._recognizer = cv2.FaceRecognizerSF.create("onnx", models["sface"], b"")
        except (AttributeError, cv2.error) as exc:
            raise RuntimeError("Lokale YuNet/SFace-Modelle konnten nicht geladen werden") from exc
        config = (f"faces-v1|{cv2.__version__}|{PIL.__version__}|{score_threshold!r}|"
                  f"0.3|5000|{hashes[0]}|{hashes[1]}")
        self._model_hash = hashlib.sha256(config.encode("ascii")).hexdigest()
        self._cv2 = cv2
        self._lock = threading.Lock()

    @property
    def model_hash(self) -> str:
        return self._model_hash

    def analyze(self, image: Image.Image) -> list[Detection]:
        rgb = np.asarray(image.convert("RGB"))
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        height, width = bgr.shape[:2]
        with self._lock:
            self._detector.setInputSize((width, height))
            _, rows = self._detector.detect(bgr)
            result = []
            if rows is not None:
                for row in rows:
                    x, y, w, h = (float(v) for v in row[:4])
                    confidence = float(row[14])
                    if not all(math.isfinite(v) for v in (x, y, w, h, confidence)):
                        raise ValueError("Ungültige Gesichtserkennung")
                    left, top = max(0.0, x), max(0.0, y)
                    right, bottom = min(float(width), x + w), min(float(height), y + h)
                    if right <= left or bottom <= top:
                        continue
                    crop = self._recognizer.alignCrop(bgr, row)
                    vector = self._recognizer.feature(crop).reshape(-1)
                    # Größe und Detektorkonfidenz sind nur Heuristiken, keine
                    # kalibrierten Wahrscheinlichkeiten für Identität oder Qualität.
                    quality = min(confidence, max(0.0, min(w, h) / 80.0))
                    result.append(Detection((left, top, right - left, bottom - top),
                                            confidence, quality, vector))
            return result


def _vector(value: np.ndarray) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float32)
    if vector.ndim != 1 or not 1 <= vector.size <= 4096 or not np.isfinite(vector).all():
        raise ValueError("Ungültiger Gesichtsvektor")
    norm = float(np.linalg.norm(vector.astype(np.float64)))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError("Ungültiger Gesichtsvektor")
    return np.asarray(vector / norm, dtype="<f4")


def _validate(detection: Detection, width: int, height: int) -> np.ndarray:
    x, y, w, h = detection.box
    if (not all(math.isfinite(v) for v in (x, y, w, h, detection.confidence, detection.quality))
            or w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > width or y + h > height
            or not 0 <= detection.confidence <= 1 or not 0 <= detection.quality <= 1):
        raise ValueError("Ungültige Gesichtserkennung")
    return _vector(detection.vector)


class FaceStore:
    """Lokaler Index auf der bestehenden Repository-Datenbank, ohne Netzwerkzugriff."""

    def __init__(self, repo: Repository, backend: FaceBackend):
        if not backend.model_hash:
            raise ValueError("Modellhash fehlt")
        _check_private_storage(repo.db.path)
        if not repo.db.conn().execute("PRAGMA foreign_keys").fetchone()[0]:
            raise RuntimeError("SQLite-Fremdschlüssel müssen aktiviert sein")
        self.repo = repo
        self.backend = backend
        self.model_hash = backend.model_hash
        with repo.db.tx() as c:
            for statement in _SCHEMA:
                c.execute(statement)

    def _check_model(self) -> None:
        if self.backend.model_hash != self.model_hash:
            raise RuntimeError("Modell wurde geändert; FaceStore neu erstellen")

    def index_image(self, image_id: int) -> bool:
        """Indexiert atomar; False bedeutet bereits aktuell. Keine Crops speichern.

        Der Sync muss einen SHA-256 eingetragen haben. Ändert sich der DB-Eintrag
        während der Analyse, wird nichts gespeichert. Fehlgeschlagene Analysen
        werden nie als erfolgreicher Scan (auch nicht als leeres Ergebnis) markiert.
        """
        c = self.repo.db.conn()
        self._check_model()
        row = c.execute("SELECT path, sha256, status FROM images WHERE id=?", (image_id,)).fetchone()
        if row is None or row["status"] != "available" or not row["sha256"]:
            raise FaceImageError("unavailable")
        revision = _revision(c, image_id)
        scan = c.execute("SELECT image_sha, model_hash FROM face_scans WHERE image_id=?",
                         (image_id,)).fetchone()
        if scan and (scan["image_sha"], scan["model_hash"]) == (row["sha256"], self.model_hash):
            return False
        try:
            with open(row["path"], "rb") as file:
                data = file.read(_MAX_FILE_BYTES + 1)
        except FileNotFoundError:
            raise FaceImageError("unavailable") from None
        except OSError:
            raise FaceImageError("unreadable") from None
        if len(data) > _MAX_FILE_BYTES:
            raise FaceImageError("too_large")
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise FaceImageError("changed")
        try:
            with Image.open(io.BytesIO(data)) as original:
                if original.width * original.height > _MAX_PIXELS:
                    raise FaceImageError("too_large")
                image = to_rgb(original)
                image.load()
        except FaceImageError:
            raise
        except (Image.DecompressionBombError, Image.DecompressionBombWarning):
            raise FaceImageError("too_large") from None
        except (OSError, ValueError, SyntaxError):
            raise FaceImageError("invalid_image") from None
        detections = self.backend.analyze(image)
        vectors = [_validate(d, image.width, image.height) for d in detections]
        with self.repo.db.tx() as c:
            current = c.execute("SELECT sha256, status FROM images WHERE id=?", (image_id,)).fetchone()
            if current is None or current["status"] != "available" or current["sha256"] != row["sha256"]:
                raise RuntimeError("Bild wurde während der Analyse geändert")
            if _revision(c, image_id) != revision:
                raise RuntimeError("Index wurde während der Analyse invalidiert")
            if self.backend.model_hash != self.model_hash:
                raise RuntimeError("Modell wurde während der Analyse geändert")
            # Gleichzeitige Läufe dürfen eine inzwischen bestätigte Zuordnung
            # nicht mit einem zweiten identischen Scan überschreiben.
            scan = c.execute("SELECT image_sha, model_hash FROM face_scans WHERE image_id=?",
                             (image_id,)).fetchone()
            if scan and (scan["image_sha"], scan["model_hash"]) == (row["sha256"], self.model_hash):
                return False
            c.execute("DELETE FROM face_scans WHERE image_id=?", (image_id,))
            c.execute("INSERT INTO face_scans VALUES (?, ?, ?)", (image_id, row["sha256"], self.model_hash))
            for detection, vector in zip(detections, vectors):
                c.execute(
                    """INSERT INTO face_detections
                       (id,image_id,x,y,w,h,confidence,quality,dim,vector,state)
                       VALUES (?,?,?,?,?,?,?,?,?,?,'unreviewed')""",
                    (uuid.uuid4().hex, image_id, *detection.box, detection.confidence,
                     detection.quality, vector.size, vector.tobytes()),
                )
        return True

    def invalidate(self, image_id: int) -> None:
        """Entfernt Index und Zuordnungen dieses Bildes, nicht das Original."""
        with self.repo.db.tx() as c:
            c.execute("DELETE FROM face_scans WHERE image_id=?", (image_id,))
            c.execute("""INSERT INTO face_revisions(image_id, revision) VALUES (?, 1)
                         ON CONFLICT(image_id) DO UPDATE SET revision=revision+1""", (image_id,))

    def faces_for_image(self, image_id: int) -> list[Face]:
        self._check_model()
        rows = self.repo.db.conn().execute(
            """SELECT d.* FROM face_detections d JOIN face_scans s ON s.image_id=d.image_id
               JOIN images i ON i.id=s.image_id
               WHERE i.id=? AND i.status='available' AND i.sha256=s.image_sha AND s.model_hash=?
               ORDER BY d.y, d.x, d.id""", (image_id, self.model_hash),
        )
        return [_face(row) for row in rows]

    def create_person(self, name: str) -> str:
        name = _name(name)
        person_id = uuid.uuid4().hex
        with self.repo.db.tx() as c:
            c.execute("INSERT INTO face_people VALUES (?, ?)", (person_id, name))
        return person_id

    def people(self) -> list[tuple[str, str]]:
        return [(r["id"], r["name"]) for r in self.repo.db.conn().execute(
            "SELECT id, name FROM face_people ORDER BY name, id")]

    def confirmed_faces(self, person_id: str) -> list[Face]:
        """Aktuell bestätigte Gesichter und Bild-IDs, niemals Vorschläge."""
        self._check_model()
        c = self.repo.db.conn()
        if not c.execute("SELECT 1 FROM face_people WHERE id=?", (person_id,)).fetchone():
            raise ValueError("Person nicht gefunden")
        rows = c.execute(
            """SELECT d.* FROM face_detections d JOIN face_scans s ON s.image_id=d.image_id
               JOIN images i ON i.id=s.image_id
               WHERE d.person_id=? AND d.state='assigned' AND i.status='available'
                 AND i.sha256=s.image_sha AND s.model_hash=?
               ORDER BY d.image_id, d.y, d.x, d.id""", (person_id, self.model_hash),
        )
        return [_face(row) for row in rows]

    def rename_person(self, person_id: str, name: str) -> None:
        with self.repo.db.tx() as c:
            _require_change(c.execute("UPDATE face_people SET name=? WHERE id=?", (_name(name), person_id)))

    def merge_people(self, source_id: str, target_id: str) -> None:
        if source_id == target_id:
            raise ValueError("Personen müssen verschieden sein")
        with self.repo.db.tx() as c:
            if c.execute("SELECT COUNT(*) FROM face_people WHERE id IN (?, ?)",
                         (source_id, target_id)).fetchone()[0] != 2:
                raise ValueError("Person nicht gefunden")
            c.execute("UPDATE face_detections SET person_id=? WHERE person_id=?", (target_id, source_id))
            c.execute("""INSERT OR IGNORE INTO face_suggestion_rejections(face_id, person_id)
                         SELECT face_id, ? FROM face_suggestion_rejections WHERE person_id=?""",
                      (target_id, source_id))
            c.execute("DELETE FROM face_people WHERE id=?", (source_id,))

    def delete_person(self, person_id: str) -> None:
        """Löscht Person und zugeordnete Detektionen samt Vektoren atomar.

        Andere Detektionen und der Scan-Status bleiben erhalten. Nach
        Invalidierung oder Änderung eines Bildes oder Modells kann erneute
        Indexierung neue, unbestätigte Detektionen erzeugen. Nicht zugeordnete
        Gesichter lassen sich keiner Person sicher zuordnen und werden durch
        diese Operation nicht gelöscht. SQLite-WAL, freie Datenbankseiten und
        Backups können gelöschte Daten noch enthalten.
        """
        with self.repo.db.tx() as c:
            c.execute("DELETE FROM face_detections WHERE person_id=?", (person_id,))
            _require_change(c.execute("DELETE FROM face_people WHERE id=?", (person_id,)))

    def assign(self, face_id: str, person_id: str) -> None:
        with self.repo.db.tx() as c:
            self._require_current(c, face_id)
            if not c.execute("SELECT 1 FROM face_people WHERE id=?", (person_id,)).fetchone():
                raise ValueError("Person nicht gefunden")
            c.execute("UPDATE face_detections SET person_id=?, state='assigned' WHERE id=?",
                      (person_id, face_id))
            c.execute("DELETE FROM face_suggestion_rejections WHERE face_id=? AND person_id=?",
                      (face_id, person_id))

    def mark_unknown(self, face_id: str) -> None:
        with self.repo.db.tx() as c:
            self._require_current(c, face_id)
            c.execute("UPDATE face_detections SET person_id=NULL, state='unknown' WHERE id=?", (face_id,))

    def _require_current(self, c: sqlite3.Connection, face_id: str) -> sqlite3.Row:
        self._check_model()
        row = c.execute(
            """SELECT d.* FROM face_detections d JOIN face_scans s ON s.image_id=d.image_id
               JOIN images i ON i.id=s.image_id
               WHERE d.id=? AND i.status='available' AND i.sha256=s.image_sha AND s.model_hash=?""",
            (face_id, self.model_hash),
        ).fetchone()
        if row is None:
            raise ValueError("Aktuelles Gesicht nicht gefunden")
        return row

    def suggest(self, face_id: str, *, broader: bool = False) -> Suggestion | None:
        """Local review proposals from the best confirmed example, never an identity inference.

        The original strong band remains unchanged. Two distinct, current,
        good-quality reference photos unlock a more cautious tentative review
        band. Matching either reference suffices; averaging appearances would
        erase variation in pose or lighting.
        """
        c = self.repo.db.conn()
        candidate = self._require_current(c, face_id)
        if candidate["state"] != "unreviewed" or candidate["quality"] < _MIN_SUGGESTION_QUALITY:
            return None
        vector = _stored_face_vector(candidate)
        if vector is None:
            return None
        scores: dict[str, float] = {}
        reference_hashes: dict[str, set[str]] = {}
        rows = c.execute(
            """SELECT d.person_id,d.dim,d.vector,s.image_sha FROM face_detections d
               JOIN face_scans s ON s.image_id=d.image_id JOIN images i ON i.id=s.image_id
               WHERE d.state='assigned' AND d.quality>=? AND d.image_id<>?
                 AND i.status='available' AND i.sha256=s.image_sha AND s.model_hash=?""",
            (_REFERENCE_QUALITY, candidate["image_id"], self.model_hash),
        )
        for row in rows:
            reference = _stored_face_vector(row)
            if reference is None or reference.size != vector.size:
                continue
            person = row["person_id"]
            score = float(np.clip(np.dot(vector, reference), -1.0, 1.0))
            scores[person] = max(scores.get(person, -1.0), score)
            # Duplicate copies of a photo do not provide independent evidence.
            reference_hashes.setdefault(person, set()).add(row["image_sha"])
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        if not ranked:
            return None
        person, similarity = ranked[0]
        margin = similarity - ranked[1][1] if len(ranked) > 1 else None
        references = len(reference_hashes[person])
        strong = (candidate["quality"] >= _REFERENCE_QUALITY
                  and similarity >= _STRONG_SIMILARITY
                  and (margin is None or margin >= _STRONG_MARGIN))
        tentative_threshold = (_TENTATIVE_SIMILARITY if candidate["quality"] >= _REFERENCE_QUALITY
                               else _TENTATIVE_LOWER_QUALITY_SIMILARITY)
        tentative = (references >= 2 and similarity >= tentative_threshold
                     and (margin is None or margin >= _TENTATIVE_MARGIN))
        broader_threshold = (_BROADER_SIMILARITY if candidate["quality"] >= _REFERENCE_QUALITY
                             else _BROADER_LOWER_QUALITY_SIMILARITY)
        expanded = (broader and similarity >= broader_threshold
                    and (margin is None or margin >= _BROADER_MARGIN))
        if not strong and not tentative and not expanded:
            return None
        # A rejected winner must not promote a weaker, ambiguous runner-up.
        if c.execute("SELECT 1 FROM face_suggestion_rejections WHERE face_id=? AND person_id=?",
                     (face_id, person)).fetchone():
            return None
        # A face of the winning person was already explicitly assigned in
        # this same photo: do not propose that person for a second face.
        if c.execute("""SELECT 1 FROM face_detections
                     WHERE image_id=? AND person_id=? AND state='assigned'""",
                     (candidate["image_id"], person)).fetchone():
            return None
        return Suggestion(person, similarity, margin,
                          "strong" if strong else "tentative" if tentative else "broader", references)

    def person_suggestions(self, person_id: str, *, after: str = "", limit: int = 50,
                           broader: bool = False) -> dict:
        """Review a bounded window of current, unreviewed candidates (not a complete ranking)."""
        self._check_model()
        if not 1 <= limit <= 50 or len(after) > 64:
            raise ValueError("Ungültiger Seitenbereich")
        c = self.repo.db.conn()
        if not c.execute("SELECT 1 FROM face_people WHERE id=?", (person_id,)).fetchone():
            raise ValueError("Person nicht gefunden")
        counts = c.execute("""SELECT COUNT(*) AS confirmed, COUNT(DISTINCT CASE WHEN d.quality>=? THEN s.image_sha END) AS references_count FROM face_detections d
            JOIN face_scans s ON s.image_id=d.image_id JOIN images i ON i.id=s.image_id
            WHERE d.person_id=? AND d.state='assigned'
              AND i.status='available' AND i.sha256=s.image_sha AND s.model_hash=?""",
            (_REFERENCE_QUALITY, person_id, self.model_hash)).fetchone()
        references = counts["references_count"] or 0
        confirmed = counts["confirmed"]
        if not references:
            return {"items": [], "references": 0, "confirmed": confirmed, "examined": 0, "next_after": None}
        rows = c.execute("""SELECT d.*, i.width, i.height FROM face_detections d
            JOIN face_scans s ON s.image_id=d.image_id JOIN images i ON i.id=s.image_id
            WHERE d.id>? AND d.state='unreviewed' AND d.quality>=?
              AND i.status='available' AND i.sha256=s.image_sha AND s.model_hash=?
              AND NOT EXISTS (SELECT 1 FROM face_suggestion_rejections r
                              WHERE r.face_id=d.id AND r.person_id=?)
            ORDER BY d.id LIMIT ?""", (after, _MIN_SUGGESTION_QUALITY, self.model_hash, person_id, limit + 1)).fetchall()
        items = []
        for row in rows[:limit]:
            suggestion = self.suggest(row["id"], broader=broader)
            if suggestion is not None and suggestion.person_id == person_id:
                items.append({"face": _face(row), "image": {"id": row["image_id"],
                              "width": row["width"], "height": row["height"]},
                              "similarity": suggestion.similarity, "tier": suggestion.tier,
                              "reference_count": suggestion.reference_count})
        # Rank the bounded page without changing its cursor or skipping candidates.
        items.sort(key=lambda item: ({"strong": 0, "tentative": 1, "broader": 2}[item["tier"]],
                                    -item["similarity"], item["face"].id))
        return {"items": items, "references": references, "confirmed": confirmed, "examined": min(len(rows), limit),
                "next_after": rows[limit - 1]["id"] if len(rows) > limit else None}

    def named_stacks(self, *, offset: int = 0, limit: int = 30) -> dict:
        """Photo stacks contain only current, explicitly confirmed assignments."""
        self._check_model()
        if offset < 0 or not 1 <= limit <= 30:
            raise ValueError("Ungültiger Seitenbereich")
        c = self.repo.db.conn()
        people = c.execute("SELECT id, name FROM face_people ORDER BY name, id LIMIT ? OFFSET ?",
                           (limit + 1, offset)).fetchall()
        items = []
        for p in people[:limit]:
            clause = """FROM face_detections d JOIN face_scans s ON s.image_id=d.image_id
                JOIN images i ON i.id=s.image_id WHERE d.person_id=? AND d.state='assigned'
                AND i.status='available' AND i.sha256=s.image_sha AND s.model_hash=?"""
            args = (p["id"], self.model_hash)
            count = c.execute("SELECT COUNT(DISTINCT d.image_id) " + clause, args).fetchone()[0]
            sample = c.execute("SELECT DISTINCT d.image_id " + clause + " ORDER BY d.image_id LIMIT 3", args)
            items.append({"person_id": p["id"], "name": p["name"], "image_count": count,
                          "image_ids": [r["image_id"] for r in sample]})
        return {"items": items, "next_offset": offset + limit if len(people) > limit else None}

    def _global_unnamed_groups(self, *, broader: bool = False) -> dict:
        """Group the complete current index, within explicit resource limits.

        Membership is temporary, conservative complete-link similarity, not
        a person identity. Page boundaries apply only to finished groups.
        """
        self._check_model()
        c = self.repo.db.conn()
        clause = """FROM face_detections d JOIN face_scans s ON s.image_id=d.image_id
            JOIN images i ON i.id=s.image_id WHERE d.state IN ('unreviewed', 'unknown')
            AND i.status='available' AND i.sha256=s.image_sha AND s.model_hash=?"""
        total = c.execute("SELECT COUNT(*) " + clause, (self.model_hash,)).fetchone()[0]
        if total > _MAX_UNNAMED_FACES:
            self._unnamed_groups_cache = None
            return {"status": "limit", "total_faces": total, "groups": [],
                    "message": f"{total} Gesichter übersteigen die Grenze von {_MAX_UNNAMED_FACES} für eine vollständige lokale Gruppierung. Bitte die einzelnen Bilder zur Prüfung öffnen."}
        rows = c.execute("""SELECT d.id,d.image_id,d.x,d.y,d.w,d.h,d.confidence,d.quality,d.dim,
            d.state,d.person_id,i.width,i.height,
            CASE WHEN length(d.vector) BETWEEN 4 AND 16384 THEN d.vector ELSE NULL END AS vector """
            + clause + " ORDER BY d.id LIMIT ?", (self.model_hash, _MAX_UNNAMED_FACES + 1)).fetchall()
        if len(rows) != total:
            self._unnamed_groups_cache = None
            return {"status": "changed", "total_faces": total, "groups": [],
                    "message": "Der Gesichtsindex hat sich geändert. Bitte erneut laden."}
        # Fingerprint includes vector bytes and current metadata. No grouping,
        # vector or inferred identity is persisted; cache is process-local.
        digest = hashlib.sha256()
        digest.update(b"broader" if broader else b"standard")
        for row in rows:
            digest.update(repr(tuple(row)[:-1]).encode("utf-8"))
            digest.update(row["vector"] or b"")
        key = digest.digest()
        cached = getattr(self, "_unnamed_groups_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        self._unnamed_groups_cache = None
        by_dim: dict[int, list[tuple[sqlite3.Row, np.ndarray]]] = {}
        groups: list[tuple[list[sqlite3.Row], str]] = []
        for row in rows:
            minimum_quality = _MIN_SUGGESTION_QUALITY if broader else _REFERENCE_QUALITY
            vector = (_stored_face_vector(row) if row["state"] == "unreviewed"
                      and row["quality"] >= minimum_quality else None)
            if vector is None:
                groups.append(([row], "standard"))
            else:
                by_dim.setdefault(vector.size, []).append((row, vector))
        work = sum(len(entries) ** 2 * dim for dim, entries in by_dim.items())
        if work > _MAX_UNNAMED_DOT_WORK:
            return {"status": "limit", "total_faces": total, "groups": [],
                    "message": "Der vollständige Vergleich aller Gesichtsvektoren überschreitet das lokale Rechenlimit. Es werden keine unvollständigen Stapel als vollständige Personen angezeigt. Bitte die einzelnen Bilder zur Prüfung öffnen."}
        for entries in by_dim.values():
            vectors = np.stack([v for _, v in entries])
            similarity = vectors @ vectors.T
            image_ids = np.array([row["image_id"] for row, _ in entries], dtype=np.int64)
            good = np.array([row["quality"] >= _REFERENCE_QUALITY for row, _ in entries])
            n = len(entries)

            def add_standard(indices: np.ndarray) -> None:
                remaining = np.zeros(n, dtype=bool)
                remaining[indices] = True
                while remaining.any():
                    seed = int(np.flatnonzero(remaining)[0])
                    remaining[seed] = False
                    members = [seed]
                    eligible = (remaining & good & good[seed] &
                                (similarity[seed] >= _STRONG_SIMILARITY) &
                                (image_ids != image_ids[seed]))
                    while eligible.any():
                        idx = int(np.flatnonzero(eligible)[0])
                        remaining[idx] = False
                        members.append(idx)
                        eligible &= (remaining & (similarity[idx] >= _STRONG_SIMILARITY)
                                     & (image_ids != image_ids[idx]))
                    groups.append(([entries[idx][0] for idx in members], "standard"))

            if not broader:
                add_standard(np.arange(n))
            else:
                def compatible(index: int) -> np.ndarray:
                    thresholds = np.where(good[index] & good, _BROADER_SIMILARITY,
                                          _BROADER_LOWER_QUALITY_SIMILARITY)
                    return (similarity[index] >= thresholds) & (image_ids != image_ids[index])

                # A broad connected component is accepted only if it is a
                # complete clique with at most one face from every image.
                # A chain or a face linking incompatible alternatives is
                # ambiguous: retain only the original strict grouping there.
                remaining = np.ones(n, dtype=bool)
                while remaining.any():
                    seed = int(np.flatnonzero(remaining)[0])
                    remaining[seed] = False
                    component = [seed]
                    for index in component:
                        neighbors = np.flatnonzero(remaining & compatible(index))
                        remaining[neighbors] = False
                        component.extend(int(i) for i in neighbors)
                    indices = np.array(sorted(component), dtype=np.int64)
                    complete = (len(set(image_ids[indices])) == len(indices)
                                and all(np.count_nonzero(compatible(int(i))[indices]) == len(indices) - 1
                                        for i in indices))
                    if not complete:
                        add_standard(indices)
                        continue
                    strict = (bool(good[indices].all())
                              and bool(np.all(similarity[np.ix_(indices, indices)] >= _STRONG_SIMILARITY)))
                    tier = "broader" if len(indices) > 1 and not strict else "standard"
                    groups.append(([entries[int(i)][0] for i in indices], tier))
            del similarity
        groups.sort(key=lambda group: group[0][0]["id"])
        items = []
        ordinal = 0
        for members, tier in groups:
            unknown = members[0]["state"] == "unknown"
            if not unknown:
                ordinal += 1
            items.append({"group_id": members[0]["id"], "kind": "unknown" if unknown else "tentative",
                          "tier": tier, "ordinal": None if unknown else ordinal,
                          "faces": [{"face": _face(r), "image": {"id": r["image_id"],
                                     "width": r["width"], "height": r["height"]}} for r in members]})
        result = {"status": "ok", "total_faces": total, "groups": items, "message": None}
        self._unnamed_groups_cache = (key, result)
        return result

    def unnamed_stacks(self, *, after: str = "", limit: int = 100, broader: bool = False) -> dict:
        """Page groups after the full collection has been grouped; preview at most three faces."""
        if len(after) > 64 or not 1 <= limit <= 100:
            raise ValueError("Ungültiger Seitenbereich")
        result = self._global_unnamed_groups(broader=broader)
        groups = [g for g in result["groups"] if g["group_id"] > after]
        page = [{**g, "face_count": len(g["faces"]), "faces": g["faces"][:3]} for g in groups[:limit]]
        return {"items": page, "status": result["status"], "message": result["message"],
                "examined": result["total_faces"], "total_groups": len(result["groups"]),
                "next_after": page[-1]["group_id"] if len(groups) > limit else None}

    def unnamed_stack_members(self, group_id: str, *, offset: int = 0, limit: int = 30,
                              broader: bool = False) -> dict:
        if not group_id or len(group_id) > 64 or offset < 0 or not 1 <= limit <= 50:
            raise ValueError("Ungültiger Seitenbereich")
        result = self._global_unnamed_groups(broader=broader)
        group = next((g for g in result["groups"] if g["group_id"] == group_id), None)
        if group is None:
            return {"status": "changed", "items": [], "total": 0, "next_offset": None,
                    "message": result["message"] or "Der Stapel hat sich geändert. Bitte erneut laden."}
        members = group["faces"]
        return {"status": "ok", "items": members[offset:offset+limit], "total": len(members),
                "next_offset": offset + limit if offset + limit < len(members) else None, "message": None}

    def possible_search_ids(self, person_ids: list[str], *, person_mode: str,
                            after: int = 0, limit: int = 50) -> dict:
        """One bounded window of images with unreviewed faces; suggestions never assign."""
        self._check_model()
        selected = set(person_ids)
        if not selected or len(selected) > 50 or not 1 <= limit <= 50 or after < 0:
            raise ValueError("Ungültiger Personenfilter")
        c = self.repo.db.conn()
        if not selected <= {p[0] for p in self.people()}:
            raise ValueError("Person nicht gefunden")
        images = c.execute("""SELECT DISTINCT d.image_id FROM face_detections d
            JOIN face_scans s ON s.image_id=d.image_id JOIN images i ON i.id=s.image_id
            WHERE d.image_id>? AND d.state='unreviewed' AND d.quality>=?
              AND i.status='available' AND i.sha256=s.image_sha AND s.model_hash=?
            ORDER BY d.image_id LIMIT ?""", (after, _MIN_SUGGESTION_QUALITY, self.model_hash, limit + 1)).fetchall()
        possible = set()
        matches = {}
        for row in images[:limit]:
            image_id = row["image_id"]
            faces = self.faces_for_image(image_id)
            confirmed = {f.person_id for f in faces if f.state == "assigned"} & selected
            # Confirmed hits stay exclusively in the confirmed search results.
            if (selected <= confirmed if person_mode == "and" else bool(confirmed)):
                continue
            tentative = {}
            for f in faces:
                if f.state == "unreviewed" and f.quality >= _MIN_SUGGESTION_QUALITY:
                    suggestion = self.suggest(f.id)
                    if suggestion and suggestion.person_id in selected:
                        prior = tentative.get(suggestion.person_id)
                        if prior is None or (suggestion.similarity, suggestion.tier == "strong") > (prior.similarity, prior.tier == "strong"):
                            tentative[suggestion.person_id] = suggestion
            if tentative and (selected <= confirmed | set(tentative) if person_mode == "and" else True):
                possible.add(image_id)
                if person_mode == "and":
                    # All unconfirmed requested people must match; the weakest
                    # required positive reference determines the group rank.
                    required = [tentative[p] for p in selected - confirmed]
                    similarity = min(s.similarity for s in required)
                    tier = "strong" if all(s.tier == "strong" for s in required) else "tentative"
                else:
                    best = max(tentative.values(), key=lambda s: (s.similarity, s.tier == "strong"))
                    similarity, tier = best.similarity, best.tier
                matches[image_id] = {"face_similarity": similarity, "face_match_tier": tier}
        return {"ids": possible, "matches": matches, "examined": min(len(images), limit),
                "next_after": images[limit - 1]["image_id"] if len(images) > limit else None}

    def ranked_possible_search_ids(self, person_ids: list[str], *, person_mode: str) -> dict:
        """Globally rank eligible local suggestions, within an explicit work ceiling.

        Only existing conservative suggest() results participate. No model
        inference, identity assignment, percentage probability or relaxed gate.
        A bounded scan determines all scores before any ranked result page.
        """
        self._check_model()
        selected = set(person_ids)
        if not selected or len(selected) > 50 or not selected <= {p[0] for p in self.people()}:
            raise ValueError("Ungültiger Personenfilter")
        c = self.repo.db.conn()
        current = """FROM face_detections d JOIN face_scans s ON s.image_id=d.image_id
            JOIN images i ON i.id=s.image_id WHERE i.status='available'
            AND i.sha256=s.image_sha AND s.model_hash=?"""
        candidates = c.execute("SELECT COUNT(*) " + current + " AND d.state='unreviewed' AND d.quality>=?",
                               (self.model_hash, _MIN_SUGGESTION_QUALITY)).fetchone()[0]
        references = c.execute("SELECT COUNT(*) " + current + " AND d.state='assigned' AND d.quality>=?",
                               (self.model_hash, _REFERENCE_QUALITY)).fetchone()[0]
        # Never silently return an incomplete list as a global ranking.
        if not references or not candidates:
            return {"status": "ok", "message": None, "ids": set(), "matches": {}, "examined": 0}
        if candidates > _MAX_RANKED_SEARCH_FACES or candidates * references > _MAX_RANKED_SEARCH_COMPARISONS:
            return {"status": "limit", "message": "Die vollständige Sortierung nach Gesichtsähnlichkeit überschreitet das lokale Rechenlimit. Bitte weitere mögliche Gesichter unter Personen prüfen.",
                    "ids": set(), "matches": {}, "examined": 0}
        matches = {}; examined = 0; after = 0
        while True:
            page = self.possible_search_ids(person_ids, person_mode=person_mode, after=after, limit=50)
            matches.update(page["matches"]); examined += page["examined"]
            if page["next_after"] is None:
                break
            after = page["next_after"]
        return {"status": "ok", "message": None, "ids": set(matches), "matches": matches, "examined": examined}

    def name_unnamed_face(self, face_id: str, name: str) -> str:
        """Explicitly name exactly one current unassigned face, atomically."""
        name = _name(name)
        with self.repo.db.tx() as c:
            try:
                face = self._require_current(c, face_id)
            except ValueError:
                raise ConflictError("Das Gesicht ist nicht mehr aktuell. Bitte die Übersicht neu laden.") from None
            if face["state"] not in ("unreviewed", "unknown"):
                raise ConflictError("Dieses Gesicht wurde bereits zugeordnet. Bitte im Bild überprüfen.")
            matches = [r["id"] for r in c.execute("SELECT id,name FROM face_people")
                       if r["name"].strip().casefold() == name.casefold()]
            if len(matches) > 1:
                raise ConflictError("Mehrere Personen haben diesen Namen. Bitte das Bild öffnen und die richtige Person auswählen.")
            person_id = matches[0] if matches else uuid.uuid4().hex
            if not matches:
                c.execute("INSERT INTO face_people VALUES (?, ?)", (person_id, name))
            c.execute("UPDATE face_detections SET person_id=?, state='assigned' WHERE id=?",
                      (person_id, face_id))
            c.execute("DELETE FROM face_suggestion_rejections WHERE face_id=? AND person_id=?",
                      (face_id, person_id))
        return person_id

    def decide_suggestion(self, face_id: str, person_id: str, *, accept: bool, broader: bool = False) -> None:
        """Explicit decision on a still-current suggestion; never overwrite another assignment."""
        with self.repo.db.tx() as c:
            suggestion = self.suggest(face_id, broader=broader)
            if suggestion is None or suggestion.person_id != person_id:
                raise ValueError("Vorschlag nicht mehr aktuell")
            if accept:
                c.execute("UPDATE face_detections SET person_id=?, state='assigned' WHERE id=?",
                          (person_id, face_id))
            else:
                c.execute("INSERT INTO face_suggestion_rejections VALUES (?, ?)",
                          (face_id, person_id))


def _name(name: str) -> str:
    name = name.strip()
    if not name or len(name) > 200:
        raise ValueError("Ungültiger Personenname")
    return name


def _face(row: sqlite3.Row) -> Face:
    return Face(row["id"], row["image_id"], (row["x"], row["y"], row["w"], row["h"]),
                row["confidence"], row["quality"], 1 - row["quality"], row["state"], row["person_id"])


def _revision(c: sqlite3.Connection, image_id: int) -> int:
    row = c.execute("SELECT revision FROM face_revisions WHERE image_id=?", (image_id,)).fetchone()
    return row[0] if row else 0


def _check_private_storage(path: Path) -> None:
    if os.name != "posix":
        raise RuntimeError("Schutz der Datenbank über Plattform-ACLs nicht überprüfbar")
    directory = path.parent.stat()
    if directory.st_uid != os.geteuid() or stat.S_IMODE(directory.st_mode) & 0o077:
        raise PermissionError("Datenbankverzeichnis muss dem Benutzer gehören und privat sein")
    for candidate in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
        try:
            info = candidate.lstat()
        except FileNotFoundError:
            if candidate == path:
                raise
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid():
            raise PermissionError("Datenbankdateien müssen private reguläre Dateien sein")


def _require_change(cursor: sqlite3.Cursor) -> None:
    if cursor.rowcount != 1:
        raise ValueError("Person nicht gefunden")
