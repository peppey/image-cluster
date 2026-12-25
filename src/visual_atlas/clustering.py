"""Deterministic, dependency-free projection and density clustering of image embeddings."""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np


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


def _pack_islands(desired: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Place circles near their prototype-MDS locations without allowing overlap."""
    if len(radii) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    scale = max(float(np.max(radii)) * 2.2, 1.0)
    desired = desired * (scale / max(float(np.max(np.linalg.norm(desired, axis=1))), 1.0))
    packed: list[np.ndarray] = []
    for index, target in enumerate(desired):
        if all(np.linalg.norm(target - other) >= radii[index] + radii[j] + 0.08
               for j, other in enumerate(packed)):
            packed.append(target.copy())
            continue
        candidates: list[tuple[float, np.ndarray]] = []
        for ring in range(1, 256):
            ring_radius = 0.16 * ring
            for spoke in range(24):
                angle = 2 * math.pi * spoke / 24
                candidate = target + ring_radius * np.array([math.cos(angle), math.sin(angle)])
                if all(np.linalg.norm(candidate - other) >= radii[index] + radii[j] + 0.08
                       for j, other in enumerate(packed)):
                    candidates.append((float(np.linalg.norm(candidate - target)) +
                                       0.02 * float(np.linalg.norm(candidate)), candidate))
            if candidates:
                break
        packed.append(min(candidates, key=lambda item: item[0])[1] if candidates else
                      np.array([max((p[0] + radii[j] for j, p in enumerate(packed)), default=0.0)
                                + radii[index] + 0.1, 0.0]))
    return np.asarray(packed)


def layout_embeddings(image_ids: np.ndarray, matrix: np.ndarray) -> dict[str, Any]:
    """Return deterministic compact islands and separately positioned density outliers."""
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
        neighbors.extend(np.flatnonzero(row >= 0.72).tolist()
                         for row in similarities)
    min_samples = 3 if len(ids) >= 5 else 2
    groups = _density_groups_from_neighbors(neighbors, min_samples=min_samples)
    groups = [g for g in groups if len(g) >= 2]
    groups.sort(key=lambda group: int(np.min(ids[group])))
    grouped = {i for group in groups for i in group}
    noise = [i for i in range(len(ids)) if i not in grouped]

    prototypes = []
    radii = []
    for group in groups:
        prototype = normalized[group].mean(axis=0)
        prototype /= max(float(np.linalg.norm(prototype)), 1e-12)
        prototypes.append(prototype)
        radii.append(0.28 + 0.10 * math.sqrt(len(group)))
    prototypes_matrix = (np.asarray(prototypes, dtype=np.float32).reshape((len(groups), -1))
                         if groups else np.zeros((0, vectors.shape[1]), dtype=np.float32))
    radii_array = np.asarray(radii, dtype=np.float64)
    centers = _pack_islands(_prototype_coordinates(prototypes_matrix), radii_array)

    clusters = []
    positions: dict[int, tuple[str | None, float | None, float | None]] = {}
    for cluster_index, group in enumerate(groups):
        group_ids = sorted(int(ids[i]) for i in group)
        cluster_id = hashlib.sha256(",".join(map(str, group_ids)).encode()).hexdigest()[:12]
        coords = _principal_coordinates(normalized[group])
        extent = float(np.max(np.linalg.norm(coords, axis=1))) if len(group) else 0.0
        if extent > 1e-12:
            coords *= radii_array[cluster_index] * 0.72 / extent
        else:
            coords[:] = 0
        center = centers[cluster_index]
        for offset, idx in zip(coords, group):
            positions[int(ids[idx])] = (
                cluster_id, float(center[0] + offset[0]), float(center[1] + offset[1]))
        ranked = sorted(group, key=lambda idx: (
            float(1.0 - (normalized[idx] @ normalized[group].T).mean()), int(ids[idx])))
        clusters.append({
            "id": cluster_id,
            "x": float(center[0]),
            "y": float(center[1]),
            "radius": float(radii_array[cluster_index]),
            "count": len(group),
            "representatives": [int(ids[i]) for i in ranked[:3]],
            "member_ids": group_ids,
        })

    if noise:
        right = max((c["x"] + c["radius"] for c in clusters), default=0.0) + 0.55
        for ordinal, idx in enumerate(sorted(noise, key=lambda i: int(ids[i]))):
            positions[int(ids[idx])] = (None, right + (ordinal % 12) * 0.06,
                                        (ordinal // 12) * 0.06)
    return {"clusters": clusters, "outliers": [int(ids[i]) for i in noise], "points": positions}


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
    return [[i for i, label in enumerate(labels) if label == n] for n in range(group)]


def embedding_fingerprint(model_id: str, model_version: str, image_ids: np.ndarray,
                          matrix: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(model_id.encode())
    digest.update(model_version.encode())
    digest.update(np.asarray(image_ids, dtype="<i8").tobytes())
    digest.update(np.ascontiguousarray(matrix, dtype="<f4").tobytes())
    return digest.hexdigest()
