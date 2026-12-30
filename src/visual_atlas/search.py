"""Lokale Suche über vorhandene Bildvektoren und optionale Personenintegration."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from .db import Repository
from .embeddings.base import ImageEmbedder


@dataclass(frozen=True)
class Person:
    id: str
    name: str


class PersonAdapter(Protocol):
    """Namensauflösung und zugeordnete Bilder; keine Gesichtserkennung."""

    def resolve_name(self, name: str) -> Sequence[Person]: ...

    def image_ids_for_person(self, person_id: str) -> set[int]: ...


class ConfirmedPersonAdapter:
    """Adapts the opt-in face store; only explicitly assigned faces are searchable."""

    def __init__(self, store):
        self.store = store

    def resolve_name(self, name: str) -> Sequence[Person]:
        key = name.strip().casefold()
        return [Person(person_id, person_name)
                for person_id, person_name in self.store.people()
                if person_name.strip().casefold() == key]

    def image_ids_for_person(self, person_id: str) -> set[int]:
        return {face.image_id for face in self.store.confirmed_faces(person_id)}


def _empty(status: str, message: str, **extra: object) -> dict:
    return {"items": [], "total": 0, "next_offset": None,
            "status": status, "message": message, **extra}


def search_images(
    repo: Repository, *, q: str, mode: str, year: int | None,
    unknown_year: bool | None, offset: int, limit: int, sort: str,
    person_ids: Sequence[str], person_names: Sequence[str],
    person_adapter: PersonAdapter | None, model_id: str,
    embedder: ImageEmbedder | None, local: bool, person_mode: str = "and",
    use_mtime_fallback: bool = True, candidate_ids: set[int] | None = None,
) -> dict:
    """Durchsuche ausschließlich verfügbare Bilder; nie Bilder neu einbetten."""
    selected = list(dict.fromkeys(person_ids))
    if selected or person_names:
        if person_adapter is None:
            return _empty("unavailable", "Die Personenintegration ist nicht verfügbar.")
        choices = []
        try:
            for name in dict.fromkeys(person_names):
                matches = list(person_adapter.resolve_name(name))
                unique = {str(person.id): person for person in matches}
                if not unique:
                    return _empty("unavailable", "Die angegebene Person wurde nicht gefunden.")
                if len(unique) > 1:
                    choices.append({"name": name, "candidates": [
                        {"id": str(person.id), "name": person.name}
                        for person in unique.values()]})
                else:
                    selected.append(next(iter(unique)))
            if choices:
                return _empty("ambiguous", "Bitte Personen eindeutig auswählen.", people=choices)
            person_sets = []
            for person_id in dict.fromkeys(selected):
                ids = set(person_adapter.image_ids_for_person(person_id))
                person_sets.append(ids)
            if person_sets:
                if person_mode == "or":
                    allowed = set().union(*person_sets)
                else:
                    allowed = set.intersection(*person_sets)
            else:
                allowed = None
        except Exception:
            return _empty("unavailable", "Die Personenintegration ist nicht verfügbar.")
    else:
        allowed = None

    if candidate_ids is not None:
        if not candidate_ids:
            return _empty("ok", "")
        allowed = set(candidate_ids) if allowed is None else allowed & candidate_ids

    text = q.strip()
    semantic = mode == "semantic" and bool(text)
    model = None
    if semantic:
        model = repo.db.conn().execute(
            "SELECT id, version, backend, dim FROM models WHERE id=?", (model_id,)
        ).fetchone()
        if (not model or model["backend"] != "open_clip" or not embedder
                or not embedder.info.semantic or embedder.info.id != model_id
                or embedder.info.version != model["version"]
                or (embedder.info.dim is not None and embedder.info.dim != model["dim"])):
            return _empty("unavailable", "Das aktive Textmodell ist lokal nicht verfügbar. "
                          "Bitte synchronisieren oder Dateinamensuche verwenden.")
        try:
            encoded = np.asarray(embedder.embed_texts([text]), dtype=np.float64)
            info = embedder.info
            if (info.id != model_id or info.version != model["version"]
                    or not info.semantic or info.dim != model["dim"]
                    or encoded.ndim != 2 or encoded.shape != (1, model["dim"])
                    or not np.isfinite(encoded).all()):
                raise ValueError("Ungültiger Textvektor")
            text_vector = encoded[0]
            norm = np.linalg.norm(text_vector)
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError("Ungültiger Textvektor")
            text_vector = text_vector / norm
        except Exception:
            return _empty("unavailable", "Die Suchanfrage konnte lokal nicht eingebettet werden.")

    where = ["i.status='available'"]
    args: list[object] = []
    if candidate_ids is not None:
        where.append("i.id IN (" + ",".join("?" for _ in candidate_ids) + ")")
        args.extend(sorted(candidate_ids))
    if year is not None:
        where.append("i.taken_year=?")
        args.append(year)
    if unknown_year is True:
        where.append("i.taken_year IS NULL")
    elif unknown_year is False:
        where.append("i.taken_year IS NOT NULL")
    creation_date = (
        "COALESCE(datetime(i.taken_at), "
        "datetime(i.mtime_ns / 1000000000.0, 'unixepoch'))"
        if use_mtime_fallback else "datetime(i.taken_at)"
    )
    columns = ("i.id, i.filename, i.path, i.width, i.height, i.format, "
               "i.taken_at, i.taken_year, i.size, i.imported_at, "
               f"{creation_date} AS creation_at")
    join = ""
    if semantic:
        join = " JOIN embeddings e ON e.image_id=i.id AND e.model_id=?"
        args.insert(0, model_id)
        columns += ", e.dim AS vector_dim, e.vector"
    rows = repo.db.conn().execute(
        f"SELECT {columns} FROM images i{join} WHERE {' AND '.join(where)}", args)

    items = []
    invalid_vectors = 0
    for row in rows:
        item = dict(row)
        if allowed is not None and item["id"] not in allowed:
            continue
        if mode == "filename" and text and text.casefold() not in item["filename"].casefold():
            continue
        if semantic:
            dim, blob = item.pop("vector_dim"), item.pop("vector")
            try:
                if dim != model["dim"] or len(blob) != dim * 4:
                    raise ValueError("Ungültige Vektordimension")
                vector = np.frombuffer(blob, dtype=np.float32).astype(np.float64)
                norm = np.linalg.norm(vector)
                if not np.isfinite(vector).all() or not np.isfinite(norm) or norm <= 0:
                    raise ValueError("Ungültiger Bildvektor")
                item["score"] = float(np.dot(vector / norm, text_vector))
            except (TypeError, ValueError):
                invalid_vectors += 1
                continue
        if not local:
            item.pop("path", None)
            if item["taken_at"] is None:
                item.pop("creation_at", None)
        items.append(item)

    if semantic and invalid_vectors and not items:
        return _empty("unavailable", "Die vorhandenen Bildvektoren sind mit dem Modell nicht kompatibel.")
    filename_key = lambda item: (item["filename"].casefold(), item["id"])
    if sort == "relevance" and semantic:
        items.sort(key=lambda item: (-item["score"], *filename_key(item)))
    elif sort in ("date_asc", "date_desc"):
        items.sort(key=filename_key)
        items.sort(key=lambda item: item["creation_at"] or "", reverse=sort == "date_desc")
        items.sort(key=lambda item: item["creation_at"] is None)
    elif sort in ("added_asc", "added_desc"):
        items.sort(key=filename_key)
        items.sort(key=lambda item: item["imported_at"] or "", reverse=sort == "added_desc")
        items.sort(key=lambda item: item["imported_at"] is None)
    else:
        items.sort(key=filename_key)
    total = len(items)
    for item in items:
        item.pop("imported_at", None)
    return {"items": items[offset:offset + limit], "total": total,
            "next_offset": offset + limit if offset + limit < total else None,
            "status": "ok", "message": None}
