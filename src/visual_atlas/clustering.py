"""Deterministic, dependency-free projection and density clustering of image embeddings."""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

LAYOUT_VERSION = "4"
DEFAULT_ASSIGNMENT_THRESHOLD = 0.92
ASSIGNMENT_MARGIN = 0.03
ADAPTIVE_MIN_THRESHOLD = 0.65
ADAPTIVE_MAX_THRESHOLD = 0.92
ADAPTIVE_THRESHOLD_SLACK = 0.04
MAX_CORE_REFERENCES = 64
MAX_ADAPTIVE_CANDIDATES = 8


def _principal_coordinates(vectors: np.ndarray) -> np.ndarray:
    if len(vectors) <= 1:
        return np.zeros((len(vectors), 2), dtype=np.float64)
    centered = vectors.astype(np.float64) - vectors.mean(axis=0, keepdims=True)
    try:
        _, _, components = np.linalg.svd(centered, full_matrices=False)
        axes = components[:2].copy()
        for axis in axes:
            pivot = int(np.argmax(np.abs(axis)))
            if axis[pivot] < 0:
                axis *= -1
        coords = centered @ axes.T
    except np.linalg.LinAlgError:
        coords = np.zeros((len(vectors), 2), dtype=np.float64)
    if coords.shape[1] < 2:
        coords = np.pad(coords, ((0, 0), (0, 2 - coords.shape[1])))
    return coords


def _prototype_coordinates(prototypes: np.ndarray) -> np.ndarray:
    count = len(prototypes)
    if count <= 1:
        return np.zeros((count, 2), dtype=np.float64)
    if count > 512:
        return _principal_coordinates(prototypes)
    similarity = np.clip(prototypes @ prototypes.T, -1.0, 1.0)
    distances = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - similarity)))
    squared = distances ** 2
    centering = np.eye(count) - np.ones((count, count)) / count
    gram = -0.5 * centering @ squared @ centering
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1][:2]
    coords = vectors[:, order] * np.sqrt(np.maximum(values[order], 0))
    for axis in range(2):
        pivot = int(np.argmax(np.abs(coords[:, axis])))
        if coords[pivot, axis] < 0:
            coords[:, axis] *= -1
    return coords


def _pack_islands(desired: np.ndarray, radii: np.ndarray, cluster_ids: list[str],
                  previous: dict[str, tuple[float, float]] | None = None) -> np.ndarray:
    """Place circles near their prototype-MDS locations without allowing overlap."""
    if len(radii) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    scale = max(float(np.max(radii)) * 2.2, 1.0)
    desired = desired * (scale / max(float(np.max(np.linalg.norm(desired, axis=1))), 1.0))
    positions: dict[int, np.ndarray] = {}
    cell_size = max(float(np.max(radii)) * 2 + 0.08, 1.0)
    buckets: dict[tuple[int, int], list[int]] = {}
    right_edge = -float("inf")

    def bucket_for(point: np.ndarray) -> tuple[int, int]:
        return math.floor(point[0] / cell_size), math.floor(point[1] / cell_size)

    def nearby(point: np.ndarray) -> list[int]:
        x, y = bucket_for(point)
        return [index for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                for index in buckets.get((x + dx, y + dy), [])]

    def can_place(index: int, point: np.ndarray) -> bool:
        return all(np.linalg.norm(point - positions[other]) >= radii[index] + radii[other] + 0.08
                   for other in nearby(point))

    def add(index: int, point: np.ndarray) -> None:
        nonlocal right_edge
        positions[index] = point
        buckets.setdefault(bucket_for(point), []).append(index)
        right_edge = max(right_edge, float(point[0] + radii[index]))

    previous = previous or {}
    for index, cluster_id in enumerate(cluster_ids):
        if cluster_id in previous:
            point = np.asarray(previous[cluster_id], dtype=np.float64)
            if can_place(index, point):
                add(index, point)
    for index, target in enumerate(desired):
        if index in positions:
            continue
        if can_place(index, target):
            add(index, target.copy())
            continue
        candidates: list[tuple[float, np.ndarray]] = []
        for ring in range(1, 256):
            ring_radius = 0.16 * ring
            for spoke in range(24):
                angle = 2 * math.pi * spoke / 24
                candidate = target + ring_radius * np.array([math.cos(angle), math.sin(angle)])
                if can_place(index, candidate):
                    candidates.append((float(np.linalg.norm(candidate - target)) +
                                       0.02 * float(np.linalg.norm(candidate)), candidate))
            if candidates:
                break
        add(index, min(candidates, key=lambda item: item[0])[1] if candidates else
            np.array([right_edge + radii[index] + 0.1, 0.0]))
    return np.asarray([positions[index] for index in range(len(radii))])


def _representative_indices(indices: list[int], ids: np.ndarray,
                            limit: int = MAX_CORE_REFERENCES) -> list[int]:
    ordered = sorted(indices, key=lambda index: int(ids[index]))
    if len(ordered) <= limit:
        return ordered
    positions = np.linspace(0, len(ordered) - 1, limit, dtype=np.int64)
    return [ordered[int(position)] for position in positions]


def _adaptive_threshold(references: np.ndarray) -> float:
    if len(references) < 4:
        return 0.72
    return float(np.clip(np.quantile(references, 0.10) - ADAPTIVE_THRESHOLD_SLACK,
                         ADAPTIVE_MIN_THRESHOLD, ADAPTIVE_MAX_THRESHOLD))


def _nearest_core_score(vector: np.ndarray, core_vectors: np.ndarray,
                        reference_indices: list[int], image_index: int | None = None) -> float:
    similarities = np.clip(core_vectors @ vector, -1.0, 1.0)
    if image_index is not None:
        similarities = np.delete(similarities, reference_indices.index(image_index))
    if not len(similarities):
        return -1.0
    nearest = np.sort(similarities)[-min(3, len(similarities)):]
    return float(np.mean(nearest))


def _distribution(values: list[float], minimum: float, maximum: float) -> dict[str, Any]:
    if not values:
        return {"quantiles": {}, "histogram": {"edges": [], "counts": []}}
    array = np.asarray(values, dtype=np.float64)
    levels = (0, 10, 25, 50, 75, 90, 100)
    quantiles = {f"p{level}": float(np.quantile(array, level / 100))
                 for level in levels}
    counts, edges = np.histogram(array, bins=10, range=(minimum, maximum))
    return {"quantiles": quantiles, "histogram": {
        "edges": [float(edge) for edge in edges],
        "counts": [int(count) for count in counts],
    }}


def _assignment_diagnostics(cluster_count: int, core_count: int, initial_outlier_count: int,
                            assigned_count: int, outlier_count: int,
                            top1: list[float], top2: list[float], margins: list[float],
                            rejections: dict[str, int]) -> dict[str, Any]:
    return {
        "cluster_count": cluster_count,
        "core_count": core_count,
        "initial_outlier_count": initial_outlier_count,
        "assigned_count": assigned_count,
        "outlier_count": outlier_count,
        "top1": _distribution(top1, -1.0, 1.0),
        "top2": _distribution(top2, -1.0, 1.0),
        "margins": _distribution(margins, 0.0, 2.0),
        "rejections": rejections,
    }


def layout_embeddings(image_ids: np.ndarray, matrix: np.ndarray,
                      previous_clusters: list[dict] | None = None,
                      assignment_threshold: float | None = DEFAULT_ASSIGNMENT_THRESHOLD,
                      assignment_margin: float = ASSIGNMENT_MARGIN,
                      assignment_mode: str | None = None) -> dict[str, Any]:
    """Return deterministic compact islands and separately positioned density outliers."""
    if assignment_mode is None:
        assignment_mode = "dbscan" if assignment_threshold is None else "manual"
    if assignment_mode not in ("adaptive", "manual", "dbscan"):
        raise ValueError("Unbekannter Ausreißer-Zuordnungsmodus.")
    if assignment_threshold is not None and not 0.0 <= assignment_threshold <= 1.0:
        raise ValueError("Die Mindestähnlichkeit muss zwischen 0 und 1 liegen.")
    if not 0.0 <= assignment_margin <= 1.0:
        raise ValueError("Der Ähnlichkeitsabstand muss zwischen 0 und 1 liegen.")
    ids = np.asarray(image_ids, dtype=np.int64)
    vectors = np.asarray(matrix, dtype=np.float32)
    if vectors.ndim != 2 or len(ids) != len(vectors):
        raise ValueError("Embedding- und Bild-IDs haben unterschiedliche Dimensionen.")
    if len(ids) == 0:
        return {"clusters": [], "outliers": []}
    if not np.isfinite(vectors).all():
        raise ValueError("Embeddings enthalten ungültige Werte.")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized = vectors / np.maximum(norms, 1e-12)
    neighbors = []
    for start in range(0, len(ids), 512):
        similarities = np.clip(normalized[start:start + 512] @ normalized.T, -1.0, 1.0)
        for row in similarities:
            nearby = np.flatnonzero(row >= 0.72)
            if len(nearby) > 64:
                nearby = nearby[np.argsort(-row[nearby], kind="stable")[:64]]
            neighbors.append(nearby.tolist())
    min_samples = 3 if len(ids) >= 5 else 2
    groups = _density_groups_from_neighbors(neighbors, min_samples=min_samples)
    groups = [g for g in groups if len(g) >= 2]
    groups.sort(key=lambda group: int(np.min(ids[group])))
    grouped = {i for group in groups for i in group}
    noise = [i for i in range(len(ids)) if i not in grouped]

    core_counts = [len(group) for group in groups]
    prototypes = []
    cluster_ids = []
    for group in groups:
        prototype = normalized[group].mean(axis=0)
        prototype /= max(float(np.linalg.norm(prototype)), 1e-12)
        prototypes.append(prototype)
        cluster_ids.append(f"cluster-{int(np.min(ids[group]))}")
    prototypes_matrix = (np.asarray(prototypes, dtype=np.float32).reshape((len(groups), -1))
                         if groups else np.zeros((0, vectors.shape[1]), dtype=np.float32))
    core_references = []
    adaptive_thresholds = []
    for group in groups:
        cores = [index for index in group if len(neighbors[index]) >= min_samples]
        references = _representative_indices(cores, ids)
        core_references.append(references)
        if assignment_mode == "adaptive" and references:
            reference_vectors = normalized[references]
            similarities = reference_vectors @ reference_vectors.T
            intra_cluster = similarities[np.triu_indices(len(references), k=1)]
            adaptive_thresholds.append(_adaptive_threshold(intra_cluster))
        else:
            adaptive_thresholds.append(assignment_threshold if assignment_threshold is not None else 0.0)
    assigned: list[list[int]] = [[] for _ in groups]
    unassigned = []
    top1_scores: list[float] = []
    top2_scores: list[float] = []
    score_margins: list[float] = []
    rejections = {"threshold": 0, "margin": 0, "no_candidates": 0}
    if assignment_mode != "dbscan" and len(groups):
        for idx in sorted(noise, key=lambda i: int(ids[i])):
            if assignment_mode == "manual":
                similarities = normalized[idx] @ prototypes_matrix.T
                candidate_groups = list(range(len(groups)))
                scores = [float(similarities[group_index]) for group_index in candidate_groups]
            else:
                prototype_scores = normalized[idx] @ prototypes_matrix.T
                candidate_groups = sorted(
                    range(len(groups)),
                    key=lambda group_index: (-float(prototype_scores[group_index]),
                                             cluster_ids[group_index]),
                )
                candidate_groups = [group_index for group_index in candidate_groups
                                    if core_references[group_index]][:MAX_ADAPTIVE_CANDIDATES]
                if not candidate_groups:
                    unassigned.append(idx)
                    rejections["no_candidates"] += 1
                    continue
                scores = []
                for group_index in candidate_groups:
                    references = core_references[group_index]
                    scores.append(_nearest_core_score(
                        normalized[idx], normalized[references], references))
            ranking = sorted(range(len(candidate_groups)),
                             key=lambda index: (-scores[index],
                                                cluster_ids[candidate_groups[index]]))
            if not ranking:
                unassigned.append(idx)
                rejections["no_candidates"] += 1
                continue
            best = ranking[0]
            best_group = candidate_groups[best]
            best_score = scores[best]
            second_score = scores[ranking[1]] if len(ranking) > 1 else None
            top1_scores.append(best_score)
            if second_score is not None:
                top2_scores.append(second_score)
                margin = best_score - second_score
                score_margins.append(margin)
            else:
                margin = None
            required_threshold = (assignment_threshold if assignment_mode == "manual"
                                  else adaptive_thresholds[best_group])
            if required_threshold is None or best_score < required_threshold:
                unassigned.append(idx)
                rejections["threshold"] += 1
            elif margin is not None and margin < assignment_margin:
                unassigned.append(idx)
                rejections["margin"] += 1
            else:
                assigned[best_group].append(idx)
    else:
        unassigned = noise
        if assignment_mode != "dbscan":
            rejections["no_candidates"] = len(noise)
    groups = [group + assigned[index] for index, group in enumerate(groups)]
    assigned_count = sum(map(len, assigned))
    noise = unassigned

    radii = []
    for group in groups:
        radii.append(0.28 + 0.10 * math.sqrt(len(group)))
    radii_array = np.asarray(radii, dtype=np.float64)
    previous = {c["id"]: (c["x"], c["y"]) for c in (previous_clusters or [])}
    centers = _pack_islands(_prototype_coordinates(prototypes_matrix), radii_array, cluster_ids, previous)

    clusters = []
    assigned_indices = {idx for group in assigned for idx in group}
    positions: dict[int, tuple[str | None, float | None, float | None, bool]] = {}
    for cluster_index, group in enumerate(groups):
        cluster_id = cluster_ids[cluster_index]
        group_ids = sorted(int(ids[i]) for i in group)
        coords = _principal_coordinates(normalized[group])
        extent = float(np.max(np.linalg.norm(coords, axis=1))) if len(group) else 0.0
        if extent > 1e-12:
            coords *= radii_array[cluster_index] * 0.72 / extent
        else:
            coords[:] = 0
        center = centers[cluster_index]
        for offset, idx in zip(coords, group):
            positions[int(ids[idx])] = (
                cluster_id, float(center[0] + offset[0]), float(center[1] + offset[1]),
                idx in assigned_indices)
        local_similarity = normalized[group] @ prototypes_matrix[cluster_index]
        ranked = [group[n] for n in np.lexsort((ids[group], -local_similarity))]
        clusters.append({
            "id": cluster_id,
            "x": float(center[0]),
            "y": float(center[1]),
            "radius": float(radii_array[cluster_index]),
            "count": len(group),
            "core_count": core_counts[cluster_index],
            "assigned_count": len(assigned[cluster_index]),
            "representatives": [int(ids[i]) for i in ranked[:3]],
            "member_ids": group_ids,
        })

    if noise:
        right = max((c["x"] + c["radius"] for c in clusters), default=0.0) + 0.55
        for ordinal, idx in enumerate(sorted(noise, key=lambda i: int(ids[i]))):
            positions[int(ids[idx])] = (None, right + (ordinal % 12) * 0.06,
                                        (ordinal // 12) * 0.06, False)
    diagnostics = _assignment_diagnostics(
        len(groups), sum(core_counts), len(noise) + assigned_count, assigned_count, len(noise),
        top1_scores, top2_scores, score_margins, rejections,
    )
    return {"clusters": clusters, "outliers": [int(ids[i]) for i in noise], "points": positions,
            "core_count": sum(core_counts), "assigned_count": assigned_count,
            "diagnostics": diagnostics}


def _density_groups_from_neighbors(neighbors: list[np.ndarray | list[int]],
                                   min_samples: int) -> list[list[int]]:
    count = len(neighbors)
    labels = [-2] * count
    group = 0
    for point in range(count):
        if labels[point] != -2:
            continue
        nearby = neighbors[point]
        if len(nearby) < min_samples:
            labels[point] = -1
            continue
        labels[point] = group
        queue = list(nearby)
        queued = set(queue)
        cursor = 0
        while cursor < len(queue):
            candidate = queue[cursor]
            cursor += 1
            if labels[candidate] == -1:
                labels[candidate] = group
            if labels[candidate] != -2:
                continue
            labels[candidate] = group
            if len(neighbors[candidate]) >= min_samples:
                for neighbor in neighbors[candidate]:
                    if neighbor not in queued:
                        queue.append(neighbor)
                        queued.add(neighbor)
        group += 1
    groups = [[] for _ in range(group)]
    for i, label in enumerate(labels):
        if label >= 0:
            groups[label].append(i)
    return groups


def embedding_fingerprint(model_id: str, model_version: str, image_ids: np.ndarray,
                          matrix: np.ndarray, assignment_threshold: float | None = DEFAULT_ASSIGNMENT_THRESHOLD,
                          assignment_margin: float = ASSIGNMENT_MARGIN,
                          assignment_mode: str | None = None) -> str:
    digest = hashlib.sha256()
    digest.update(LAYOUT_VERSION.encode())
    digest.update(model_id.encode())
    digest.update(model_version.encode())
    digest.update(repr(assignment_threshold).encode())
    digest.update(repr(assignment_margin).encode())
    digest.update(repr(assignment_mode).encode())
    digest.update(np.asarray(image_ids, dtype="<i8").tobytes())
    digest.update(np.ascontiguousarray(matrix, dtype="<f4").tobytes())
    return digest.hexdigest()
