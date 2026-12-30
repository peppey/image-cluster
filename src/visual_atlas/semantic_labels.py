"""Lokale Zero-Shot-Bezeichnungen für Bildcluster."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .embeddings.base import ImageEmbedder, l2_normalize

LABEL_VERSION = "5"
VOCABULARY_VERSION = "3"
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
    ("Wildtiere", "wild animals in their natural habitat", "animals"),
    ("Vögel", "birds perched or flying", "animals"),
    ("Spielzeug", "toys, building blocks, or stuffed animals", "objects"),
    ("Gärten und Parks", "gardens, public parks, or garden paths", "outdoors"),
    ("Sonnenuntergänge", "a sunset or sunrise on the horizon", "outdoors"),
    ("Spielplätze", "a playground with swings and slides", "activities"),
    ("Camping", "tents, campsites, or camping equipment", "outdoors"),
    ("Schilder", "signs, signposts, or street signs", "objects"),
    ("Märkte", "outdoor market stalls with goods for sale", "activities"),
    ("Feuerwerk", "fireworks lighting up the night sky", "celebrations"),
    ("Porträts", "a portrait photo of a person", "people"),
    ("Gruppenfotos", "a group of people posing together for a photo", "people"),
    ("Menschen im Alltag", "people going about daily life", "people"),
    ("Wald", "a forest, woodland, or trees in a forest", "outdoors"),
    ("Berge", "mountain peaks or mountain scenery", "outdoors"),
    ("Städte und Straßen", "city streets, cityscapes, or urban scenes", "buildings"),
    ("Sehenswürdigkeiten", "landmarks, monuments, or historical sights", "buildings"),
    ("Wohnräume", "living rooms, bedrooms, or furnished domestic rooms", "home"),
    ("Seen und Flüsse", "a lake, river, or freshwater landscape", "water"),
    ("Kleidung und Accessoires", "clothes, shoes, bags, or fashion accessories", "objects"),
)

FAMILY_NAMES = {
    "celebrations": "Feiern",
    "food": "Essen und Trinken",
    "outdoors": "Draußen und Natur",
    "documents": "Dokumente",
    "animals": "Tiere",
    "plants": "Pflanzen",
    "home": "Wohnen",
    "buildings": "Gebäude",
    "water": "Wasser",
    "activities": "Aktivitäten",
    "transport": "Verkehr und Reisen",
    "creative": "Kreatives",
    "screens": "Bildschirme",
    "seasons": "Jahreszeiten",
    "objects": "Gegenstände",
    "people": "Menschen",
}

COMPATIBLE_PAIRS = {
    frozenset(("Wandern", "Natur und Landschaften")): "Wanderungen und Natur",
    frozenset(("Essen", "Kuchen und Backen")): "Essen und Kuchen",
}


def _label_version() -> str:
    return f"{LABEL_VERSION}:{VOCABULARY_VERSION}"


def _text_embeddings(embedder: ImageEmbedder | None, model_id: str, model_version: str,
                     cache_dir: Path | None,
                     embedder_loader: Callable[[], ImageEmbedder | None] | None = None) -> np.ndarray:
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
                    and vectors.shape[1] > 0 and np.isfinite(vectors).all()
                    and np.all(np.linalg.norm(vectors.astype(np.float64), axis=1) > 1e-12)):
                return vectors
        except Exception:
            pass

    if embedder is None and embedder_loader is not None:
        embedder = embedder_loader()
    if embedder is None:
        raise ValueError("Textmodell lokal nicht verfügbar.")
    vectors = np.asarray(embedder.embed_texts(prompts), dtype=np.float32)
    if (vectors.ndim != 2 or len(vectors) != len(prompts) or vectors.shape[1] == 0
            or not np.isfinite(vectors).all()
            or np.any(np.linalg.norm(vectors.astype(np.float64), axis=1) <= 1e-12)):
        raise ValueError("Text-Embeddings haben eine ungültige Form.")
    vectors = (vectors / np.linalg.norm(vectors.astype(np.float64), axis=1)[:, None]).astype(np.float32)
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
                 ordinal: int) -> tuple[str, str]:
    fallback = f"Cluster {ordinal}"
    images = np.asarray(image_vectors, dtype=np.float64)
    if (images.ndim != 2 or not len(images) or images.shape[1] != text_vectors.shape[1]):
        return fallback, "invalid_or_missing_vectors"
    norms = np.linalg.norm(images, axis=1)
    valid = np.isfinite(images).all(axis=1) & np.isfinite(norms) & (norms > 1e-12)
    if not valid.any():
        return fallback, "invalid_or_missing_vectors"
    candidates = _candidate_vectors(text_vectors)
    images = images[valid] / norms[valid, None]
    similarities = images @ candidates.astype(np.float64).T
    if not np.isfinite(similarities).all():
        return fallback, "invalid_or_missing_vectors"
    scores = similarities.mean(axis=0)
    ranking = np.argsort(-similarities, axis=1, kind="stable")
    winners = ranking[:, 0]
    rows = np.arange(len(images))
    supported = ((similarities[rows, winners] >= 0.20) &
                 (similarities[rows, winners] - similarities[rows, ranking[:, 1]] >= 0.025))
    winner_counts = np.bincount(winners[supported], minlength=len(CANDIDATES))
    shares = winner_counts / len(image_vectors)
    order = np.argsort(-scores, kind="stable")
    best_index, second_index = int(order[0]), int(order[1])
    best_name = CANDIDATES[best_index][0]
    # Fixed conservative evidence gates, not calibrated model probabilities.
    mixed = False
    supported_order = np.argsort(-winner_counts, kind="stable")
    first, second = int(supported_order[0]), int(supported_order[1])
    if (shares[first] >= 0.25 and shares[second] >= 0.25
            and shares[first] + shares[second] >= 0.75):
        pair = frozenset((CANDIDATES[first][0], CANDIDATES[second][0]))
        combined = COMPATIBLE_PAIRS.get(pair)
        if combined:
            return combined, "compatible_motifs"
        if CANDIDATES[first][2] != CANDIDATES[second][2]:
            mixed = True
    if (not mixed and scores[best_index] >= 0.20 and shares[best_index] >= 0.70
            and scores[best_index] - scores[second_index] >= 0.025):
        return best_name, "dominant_motif"

    # Related candidates can compete without making a broader theme ambiguous.
    # Maxima, rather than sums, do not favor a family simply for having more labels.
    families = tuple(sorted({family for _, _, family in CANDIDATES}))
    family_indices = [[i for i, (_, _, family) in enumerate(CANDIDATES)
                       if family == key] for key in families]
    family_scores = np.column_stack([similarities[:, indices].max(axis=1)
                                     for indices in family_indices])
    family_ranking = np.argsort(-family_scores, axis=1, kind="stable")
    family_winners = family_ranking[:, 0]
    family_supported = ((family_scores[rows, family_winners] >= 0.20) &
        (family_scores[rows, family_winners] -
         family_scores[rows, family_ranking[:, 1]] >= 0.025))
    family_shares = np.bincount(family_winners[family_supported],
                                minlength=len(families)) / len(image_vectors)
    means = family_scores.mean(axis=0)
    family_order = np.argsort(-means, kind="stable")
    best, second = int(family_order[0]), int(family_order[1])
    if (not mixed and len(family_indices[best]) >= 2 and means[best] >= 0.20
            and family_shares[best] >= 0.70 and means[best] - means[second] >= 0.025):
        return FAMILY_NAMES[families[best]], "dominant_family"

    # A weaker but consistent *broad family* signal is useful as a suggestion,
    # not as an automatic name. Preserve the absolute similarity floor and
    # require at least two valid images, a clear majority, and no strong
    # contradictory family. Exact/near ties and sparse evidence remain neutral.
    tentative_supported = ((family_scores[rows, family_winners] >= 0.20) &
        (family_scores[rows, family_winners] -
         family_scores[rows, family_ranking[:, 1]] >= 0.012))
    tentative_shares = np.bincount(family_winners[tentative_supported],
                                   minlength=len(families)) / len(image_vectors)
    conflicting_share = max((family_shares[i] for i in range(len(families)) if i != best), default=0.0)
    if (not mixed and len(images) >= 2 and len(images) / len(image_vectors) >= 0.80
            and means[best] >= 0.20 and tentative_shares[best] >= 0.75
            and means[best] - means[second] >= 0.015 and conflicting_share < 0.20):
        return f"Möglich: {FAMILY_NAMES[families[best]]}", "tentative_family"
    # An otherwise ambiguous group may contain two *different*, repeatedly
    # supported motifs. Each image supplies at most one vote, so two labels
    # that merely tie on every photo cannot become a combined suggestion.
    # Require at least two photos for each motif and substantial joint
    # coverage; neither the proposed pair nor its components are reliable
    # hierarchy labels. Prefer specific repeated candidate evidence over an
    # umbrella family when the candidate accounts for most family votes.
    if len(images) >= 4 and len(images) / len(image_vectors) >= 0.80:
        family_counts = np.bincount(family_winners[tentative_supported],
                                    minlength=len(families))
        def pair_indices(counts):
            ranked = sorted(range(len(counts)), key=lambda i: (-counts[i], i))
            a, b = ranked[:2]
            total = len(image_vectors)
            if (min(counts[a], counts[b]) >= 2
                    and counts[b] / total >= 0.20
                    and (counts[a] + counts[b]) / total >= 0.65
                    and not any(counts[i] / total >= 0.20 for i in ranked[2:])):
                return a, b
            return None

        def family_display(index):
            key = families[index]
            best_candidate = max(family_indices[index],
                                 key=lambda i: (winner_counts[i], -i))
            if (winner_counts[best_candidate] >= 2
                    and winner_counts[best_candidate] >= 0.70 * family_counts[index]):
                return CANDIDATES[best_candidate][0]
            return FAMILY_NAMES[key]

        family_pair = pair_indices(family_counts)
        if family_pair is not None:
            names = [family_display(i) for i in family_pair]
            return "Möglich: " + " & ".join(sorted(names, key=str.casefold)), "tentative_motif_pair"

        # A pair of strong candidate winners within one family can also
        # describe a group whose remaining photos make the umbrella uncertain.
        candidate_pair = pair_indices(winner_counts)
        if (candidate_pair is not None
                and CANDIDATES[candidate_pair[0]][2] == CANDIDATES[candidate_pair[1]][2]
                and max((count for key, count in zip(families, family_counts)
                         if key != CANDIDATES[candidate_pair[0]][2]), default=0) / len(image_vectors) < 0.20):
            names = [CANDIDATES[i][0] for i in candidate_pair]
            return "Möglich: " + " & ".join(sorted(names, key=str.casefold)), "tentative_motif_pair"

        # A clear majority of discriminating votes can still be useful as an
        # explicitly uncertain broad label when remaining images give little
        # evidence, rather than a contradictory theme. Keep absolute score
        # and separation requirements, and demand at least three votes.
        if (not mixed and family_counts[best] >= 3 and tentative_shares[best] >= 0.60
                and means[best] >= 0.20 and means[best] - means[second] >= 0.015
                and max((tentative_shares[i] for i in range(len(families)) if i != best),
                        default=0.0) < 0.20):
            return f"Möglich: {FAMILY_NAMES[families[best]]}", "tentative_family"

    if mixed:
        return "Verschiedene Motive", "contradictory_motifs"
    if len(images) < 2 or len(images) / len(image_vectors) < 0.80:
        return fallback, "insufficient_valid_images"
    if np.count_nonzero(family_scores[rows, family_winners] >= 0.20) / len(image_vectors) < 0.60:
        return fallback, "weak_similarity"
    if tentative_supported.sum() / len(image_vectors) < 0.60:
        return fallback, "ambiguous_similarity"
    return fallback, "dispersed_evidence"


def label_clusters(clusters: list[dict], image_ids: np.ndarray, matrix: np.ndarray,
                   model_id: str, model_version: str, embedder: ImageEmbedder | None,
                   cache_dir: Path | None = None, *,
                   embedder_loader: Callable[[], ImageEmbedder | None] | None = None) -> bool:
    """Setze deterministische Namen aus allen Cluster-Mitgliedern; False ohne Text-Encoder."""
    if not clusters:
        return True
    try:
        texts = _text_embeddings(embedder, model_id, model_version, cache_dir, embedder_loader)
        if matrix.ndim != 2 or matrix.shape[1] != texts.shape[1]:
            raise ValueError("Text- und Bildvektoren sind nicht kompatibel.")
    except Exception:
        for ordinal, cluster in enumerate(clusters, 1):
            cluster.update(name=f"Cluster {ordinal}", label_version=_label_version(),
                           label_status="unavailable", label_reason="text_model_unavailable")
        return False

    positions = {int(image_id): index for index, image_id in enumerate(image_ids)}
    for ordinal, cluster in enumerate(clusters, 1):
        member_ids = cluster.get("member_ids", [])
        members = [positions[member] for member in member_ids
                   if member in positions]
        name, reason = (_assign_name(matrix[members], texts, ordinal)
                        if members and len(members) == len(member_ids)
                        else (f"Cluster {ordinal}", "invalid_or_missing_vectors"))
        status = ("uncertain" if name == f"Cluster {ordinal}" else
                  "mixed" if name == "Verschiedene Motive" else
                  "tentative" if name.startswith("Möglich: ") else "automatic")
        cluster.update(name=name, label_version=_label_version(), label_status=status,
                       label_reason=reason)
    return True


def cached_labels_are_current(clusters: Sequence[dict], text_encoder_available: bool) -> bool:
    return all(cluster.get("label_version") == _label_version() and
               (cluster.get("label_status") in {"automatic", "tentative", "uncertain", "mixed"} or
                (cluster.get("label_status") == "unavailable" and not text_encoder_available))
               for cluster in clusters)
