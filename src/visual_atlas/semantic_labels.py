"""Lokale Zero-Shot-Bezeichnungen für Bildcluster."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np

from .embeddings.base import ImageEmbedder, l2_normalize

LABEL_VERSION = "1"
VOCABULARY_VERSION = "1"
PROMPT_TEMPLATES = (
    "a photo of {topic}",
    "a photograph showing {topic}",
    "an image of {topic}",
)

# Namen sind bewusst allgemein gehalten; Modellprompts bleiben auf Englisch.
CANDIDATES = (
    ("Familienfeiern", "a family celebration, birthday party, or wedding reception", "celebrations"),
    ("Essen", "a meal, food being served, or people dining", "food"),
    ("Kuchen und Backen", "cakes, pastries, or baking food", "food"),
    ("Wandern", "hiking on a trail or walking outdoors", "outdoors"),
    ("Natur und Landschaften", "nature, mountains, forests, or landscapes", "outdoors"),
    ("Dokumente", "paper documents, printed pages, or paperwork", "documents"),
    ("Haustiere", "pet cats or dogs", "animals"),
    ("Pflanzen und Blumen", "plants, flowers, or gardening", "plants"),
    ("Innenräume", "rooms, furniture, or indoor home interiors", "home"),
    ("Gebäude", "buildings, architecture, or house exteriors", "buildings"),
    ("Strand und Meer", "the sea, beaches, or coastal scenery", "water"),
    ("Sport", "sports, exercise, or athletic activities", "activities"),
    ("Fahrzeuge", "cars, bicycles, trains, or other vehicles", "transport"),
    ("Reisen", "travel luggage, transport, or holiday activities", "transport"),
    ("Kunst und Basteln", "artwork, crafts, or handmade objects", "creative"),
    ("Bildschirmfotos", "a screenshot of a computer or phone screen", "screens"),
    ("Winter und Schnee", "snow, winter weather, or winter activities", "seasons"),
    ("Wasser und Boote", "boats, lakes, rivers, or water activities", "water"),
    ("Musik", "musical instruments, concerts, or music performances", "activities"),
    ("Alltagsgegenstände", "household objects and everyday items", "objects"),
)

COMPATIBLE_PAIRS = {
    frozenset(("Wandern", "Natur und Landschaften")): "Wanderungen und Natur",
    frozenset(("Essen", "Kuchen und Backen")): "Essen und Kuchen",
}


def _label_version() -> str:
    return f"{LABEL_VERSION}:{VOCABULARY_VERSION}"


def _text_embeddings(embedder: ImageEmbedder, model_id: str, model_version: str,
                     cache_dir: Path | None) -> np.ndarray:
    prompts = [template.format(topic=topic) for _, topic, _ in CANDIDATES
               for template in PROMPT_TEMPLATES]
    cache_key = hashlib.sha256(json.dumps(
        [model_id, model_version, VOCABULARY_VERSION, PROMPT_TEMPLATES, prompts],
        ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
    cache_path = cache_dir / f"cluster-text-{cache_key}.npz" if cache_dir else None
    if cache_path and cache_path.is_file():
        try:
            with np.load(cache_path, allow_pickle=False) as saved:
                vectors = np.asarray(saved["vectors"], dtype=np.float32)
            if (vectors.ndim == 2 and vectors.shape[0] == len(prompts)
                    and np.isfinite(vectors).all()):
                return vectors
        except Exception:
            pass

    vectors = l2_normalize(embedder.embed_texts(prompts))
    if vectors.ndim != 2 or len(vectors) != len(prompts) or not np.isfinite(vectors).all():
        raise ValueError("Text-Embeddings haben eine ungültige Form.")
    if cache_path:
        temporary = cache_path.with_suffix(".tmp")
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, vectors=vectors)
            os.replace(temporary, cache_path)
        except OSError:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
    return vectors


def _candidate_vectors(text_vectors: np.ndarray) -> np.ndarray:
    grouped = text_vectors.reshape(len(CANDIDATES), len(PROMPT_TEMPLATES), -1).mean(axis=1)
    return l2_normalize(grouped)


def _assign_name(image_vectors: np.ndarray, text_vectors: np.ndarray,
                 ordinal: int) -> str:
    candidates = _candidate_vectors(text_vectors)
    images = l2_normalize(np.asarray(image_vectors, dtype=np.float32))
    similarities = images @ candidates.T
    scores = similarities.mean(axis=0)
    winners = np.argmax(similarities, axis=1)
    winner_counts = np.bincount(winners, minlength=len(CANDIDATES))
    order = np.argsort(-scores, kind="stable")
    best_index, second_index = int(order[0]), int(order[1])
    best_name = CANDIDATES[best_index][0]
    best_share = float(winner_counts[best_index]) / max(len(images), 1)
    if scores[best_index] < 0.20 or best_share < 0.45:
        return f"Cluster {ordinal}"
    if scores[second_index] >= 0.20 and scores[best_index] - scores[second_index] < 0.025:
        second_name = CANDIDATES[second_index][0]
        combined = COMPATIBLE_PAIRS.get(frozenset((best_name, second_name)))
        second_share = float(winner_counts[second_index]) / max(len(images), 1)
        if combined and min(best_share, second_share) >= 0.25:
            return combined
        if best_share < 0.65:
            return "Verschiedene Motive"
    return best_name


def label_clusters(clusters: list[dict], image_ids: np.ndarray, matrix: np.ndarray,
                   model_id: str, model_version: str, embedder: ImageEmbedder,
                   cache_dir: Path | None = None) -> bool:
    """Setze deterministische Namen aus allen Cluster-Mitgliedern; False ohne Text-Encoder."""
    if not clusters:
        return True
    try:
        texts = _text_embeddings(embedder, model_id, model_version, cache_dir)
    except Exception:
        for ordinal, cluster in enumerate(clusters, 1):
            cluster.update(name=f"Cluster {ordinal}", label_version=_label_version(),
                           label_status="unavailable")
        return False

    positions = {int(image_id): index for index, image_id in enumerate(image_ids)}
    for ordinal, cluster in enumerate(clusters, 1):
        members = [positions[member] for member in cluster.get("member_ids", [])
                   if member in positions]
        name = _assign_name(matrix[members], texts, ordinal) if members else f"Cluster {ordinal}"
        cluster.update(name=name, label_version=_label_version(), label_status="automatic")
    return True


def cached_labels_are_current(clusters: Sequence[dict], text_encoder_available: bool) -> bool:
    return all(cluster.get("label_version") == _label_version() and
               (cluster.get("label_status") == "automatic" or
                (cluster.get("label_status") == "unavailable" and not text_encoder_available))
               for cluster in clusters)
