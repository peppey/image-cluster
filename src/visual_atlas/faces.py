"""Opt-in, lokales Gesichtsbackend; keine Anbindung an Sync oder HTTP.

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
Dieses Modul protokolliert oder überträgt keine Bilder und lädt keine Gewichte.
Auch die aufrufende Schicht darf keine Exceptions, Pfade oder biometrische Daten
protokollieren oder an Clients ausgeben.
"""
from __future__ import annotations

import hashlib
import io
import math
import os
import sqlite3
import stat
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import PIL
from PIL import Image

from .db import Repository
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
    "CREATE INDEX IF NOT EXISTS face_detections_image ON face_detections(image_id)",
    "CREATE INDEX IF NOT EXISTS face_detections_person ON face_detections(person_id)",
    """CREATE TRIGGER IF NOT EXISTS face_image_changed AFTER UPDATE OF sha256 ON images
       WHEN OLD.sha256 IS NOT NEW.sha256 BEGIN
           DELETE FROM face_scans WHERE image_id=NEW.id;
           INSERT INTO face_revisions(image_id, revision) VALUES (NEW.id, 1)
           ON CONFLICT(image_id) DO UPDATE SET revision=revision+1;
       END""",
)
_MAX_FILE_BYTES = 128 * 1024 * 1024
_MAX_PIXELS = 40_000_000


def discover_face_models(root: Path) -> dict[str, str | None]:
    """Findet ohne Download gültig benannte lokale ONNX-Dateien im App-Datenordner."""
    result: dict[str, str | None] = {"yunet": None, "sface": None}
    for directory in (root / "models" / "faces", root / "models"):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.onnx")):
            try:
                if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
                    continue
                name = path.name.casefold()
                if result["yunet"] is None and ("yunet" in name or "face_detection" in name):
                    result["yunet"] = str(path.resolve())
                if result["sface"] is None and ("sface" in name or "face_recognition" in name):
                    result["sface"] = str(path.resolve())
            except OSError:
                continue
    return result


def import_face_model(source: Path, destination: Path) -> Path:
    """Importiert eine ONNX-Datei atomar in den app-privaten Modellordner."""
    source = source.expanduser().resolve()
    if source.is_symlink() or not source.is_file() or source.stat().st_nlink != 1:
        raise ValueError("Nur eine reguläre lokale Datei ohne Symlink kann importiert werden.")
    if source.suffix.casefold() != ".onnx":
        raise ValueError("Bitte eine ONNX-Modell-Datei wählen.")
    if source.stat().st_size <= 0 or source.stat().st_size > _MAX_FILE_BYTES:
        raise ValueError("Die Modelldatei ist leer oder zu groß.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    target = destination.parent / destination.name
    fd, temp_name = tempfile.mkstemp(prefix=".face-model-", dir=destination.parent)
    try:
        with source.open("rb") as src, os.fdopen(fd, "wb") as dst:
            while chunk := src.read(1024 * 1024):
                dst.write(chunk)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(temp_name, target)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return target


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


class FaceBackend(Protocol):
    """Der Hash muss Gewichte, Laufzeit und alle indexrelevanten Parameter abdecken."""

    @property
    def model_hash(self) -> str: ...

    def analyze(self, image: Image.Image) -> list[Detection]: ...


class YuNetSFace:
    """CPU-Backend mit expliziten lokalen ONNX-Dateien und optionalem OpenCV.

    OpenCV mit FaceDetectorYN und FaceRecognizerSF muss separat installiert sein.
    Modellherkunft und -integrität sind vor dem Aufruf vom Betreiber zu prüfen;
    der berechnete Hash identifiziert die verwendete Konfiguration, nicht deren
    Vertrauenswürdigkeit. Eine Instanz serialisiert ihre OpenCV-Aufrufe.
    """

    def __init__(self, yunet: Path, sface: Path, *, score_threshold: float = 0.9):
        if not math.isfinite(score_threshold) or not 0.9 <= score_threshold <= 1:
            raise ValueError("score_threshold muss zwischen 0,9 und 1 liegen")
        # Kein impliziter Import, Modellaufruf oder Download beim Modulimport.
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("OpenCV mit YuNet/SFace ist erforderlich") from exc
        paths = (Path(yunet), Path(sface))
        hashes = tuple(_file_hash(p) for p in paths)
        try:
            self._detector = cv2.FaceDetectorYN.create(
                str(paths[0]), "", (320, 320), score_threshold, 0.3, 5000
            )
            self._recognizer = cv2.FaceRecognizerSF.create(str(paths[1]), "")
        except (AttributeError, cv2.error) as exc:
            raise RuntimeError("Lokale YuNet/SFace-Modelle konnten nicht geladen werden") from exc
        if hashes != tuple(_file_hash(p) for p in paths):
            raise RuntimeError("Modellgewichte wurden während des Ladens geändert")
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


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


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
            raise ValueError("Bild nicht verfügbar oder ohne Inhalts-Hash")
        revision = _revision(c, image_id)
        scan = c.execute("SELECT image_sha, model_hash FROM face_scans WHERE image_id=?",
                         (image_id,)).fetchone()
        if scan and (scan["image_sha"], scan["model_hash"]) == (row["sha256"], self.model_hash):
            return False
        with open(row["path"], "rb") as file:
            data = file.read(_MAX_FILE_BYTES + 1)
        if len(data) > _MAX_FILE_BYTES:
            raise ValueError("Bilddatei überschreitet die Größenbegrenzung")
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("Bildinhalt stimmt nicht mit dem Sync-Hash überein")
        with Image.open(io.BytesIO(data)) as original:
            if original.width * original.height > _MAX_PIXELS:
                raise ValueError("Bild überschreitet die Pixelbegrenzung")
            image = to_rgb(original)
            image.load()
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

    def suggest(self, face_id: str) -> Suggestion | None:
        """Konservative Heuristik, keine Identitätsfeststellung oder Wahrscheinlichkeit.

        Nur explizit bestätigte, qualitativ ausreichende Referenzen im selben
        Modellraum; Mindestähnlichkeit 0,85, Abstand 0,10. Nicht kalibriert:
        Auch ein Vorschlag muss immer von Menschen geprüft werden.
        """
        c = self.repo.db.conn()
        candidate = self._require_current(c, face_id)
        if candidate["state"] != "unreviewed" or candidate["quality"] < 0.8:
            return None
        vector = np.frombuffer(candidate["vector"], dtype="<f4")
        scores: dict[str, float] = {}
        rows = c.execute(
            """SELECT d.person_id,d.dim,d.vector FROM face_detections d
               JOIN face_scans s ON s.image_id=d.image_id JOIN images i ON i.id=s.image_id
               WHERE d.state='assigned' AND d.quality>=0.8 AND d.image_id<>?
                 AND i.status='available' AND i.sha256=s.image_sha AND s.model_hash=?""",
            (candidate["image_id"], self.model_hash),
        )
        for row in rows:
            if row["dim"] != vector.size:
                continue
            reference = np.frombuffer(row["vector"], dtype="<f4")
            if reference.size != vector.size:
                continue
            score = float(np.dot(vector, reference))
            scores[row["person_id"]] = max(scores.get(row["person_id"], -1.0), score)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        if not ranked:
            return None
        margin = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else None
        if ranked[0][1] < 0.85 or (margin is not None and margin < 0.10):
            return None
        return Suggestion(ranked[0][0], ranked[0][1], margin)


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
