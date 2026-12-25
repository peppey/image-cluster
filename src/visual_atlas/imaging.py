"""Bildverarbeitung: Hashing, Metadaten (EXIF) und Laden für Embeddings. Öffnet Dateien nur lesend."""
from __future__ import annotations

import hashlib
import re
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

SUPPORTED_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"})

_EXIF_IFD = 0x8769
_TAG_DATETIME_ORIGINAL = 0x9003
_TAG_DATETIME_DIGITIZED = 0x9004
_DATE_RE = re.compile(r"^\s*(\d{4})[:\-/](\d{2})[:\-/](\d{2})(?:[ T](\d{2}):(\d{2}):(\d{2}))?")


def is_supported(name: str) -> bool:
    return Path(name).suffix.lower() in SUPPORTED_EXTENSIONS


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def parse_exif_date(value) -> datetime | None:
    """Parst 'YYYY:MM:DD HH:MM:SS'. Ungültige/Nullwerte ('0000:00:00') ergeben None."""
    if isinstance(value, bytes):
        value = value.decode("ascii", "ignore")
    if not isinstance(value, str):
        return None
    m = _DATE_RE.match(value.replace("\x00", ""))
    if not m:
        return None
    y, mo, d, hh, mi, ss = (int(g) if g else 0 for g in m.groups())
    try:
        dt = datetime(y, mo, d, hh, mi, ss)
    except ValueError:
        return None
    if dt.year < 1826 or dt.year > datetime.now().year + 1:  # vor Erfindung der Fotografie / Zukunft
        return None
    return dt


def exif_capture_date(img: Image.Image) -> datetime | None:
    """EXIF-Aufnahmedatum; bewusst KEIN Fallback auf das Dateisystemdatum."""
    try:
        exif = img.getexif()
    except Exception:
        return None
    candidates = []
    try:
        ifd = exif.get_ifd(_EXIF_IFD)
        candidates += [ifd.get(_TAG_DATETIME_ORIGINAL), ifd.get(_TAG_DATETIME_DIGITIZED)]
    except Exception:
        pass
    candidates.append(exif.get(0x0132))  # DateTime (Änderung durch Kamera/Software, letzte Wahl)
    for c in candidates:
        dt = parse_exif_date(c)
        if dt:
            return dt
    return None


def extract_metadata(img: Image.Image) -> dict:
    dt = exif_capture_date(img)
    return {
        "width": img.width,
        "height": img.height,
        "format": (img.format or "").upper() or None,
        "taken_at": dt.isoformat(timespec="seconds") if dt else None,
        "taken_year": dt.year if dt else None,
    }


def to_rgb(img: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    return img.convert("RGB")


def load_for_embedding(path: str, max_side: int = 512) -> Image.Image:
    """Lädt ein verkleinertes RGB-Bild (JPEG-Draft-Modus spart Speicher/Zeit)."""
    with Image.open(path) as img:
        img.draft("RGB", (max_side * 2, max_side * 2))
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        out = to_rgb(img)
        out.load()
        return out
