"""Deterministic, dependency-free projection and density clustering of image embeddings."""
from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from typing import AbstractSet, Any

import numpy as np

LAYOUT_VERSION = "5"
DEFAULT_ASSIGNMENT_THRESHOLD = 0.92
ASSIGNMENT_MARGIN = 0.03
ADAPTIVE_MIN_THRESHOLD = 0.65
ADAPTIVE_MAX_THRESHOLD = 0.92
ADAPTIVE_THRESHOLD_SLACK = 0.04
MAX_CORE_REFERENCES = 64
MAX_ADAPTIVE_CANDIDATES = 8
MAX_PERSON_CANDIDATES = 64
# A density edge (0.72) can connect a long chain of otherwise unrelated motifs.
# Split only materially heterogeneous leaves; size alone never triggers a split.
MIN_SPLIT_LEAF = 16
MIN_SPLIT_CHILD = 5
MAX_SPLIT_DEPTH = 5
MAX_SPLIT_ANCHOR_PAIRS = 4
HETEROGENEITY_P10_THRESHOLD = 0.60
MIN_CHILD_QUARTILE = 0.72
MAX_CROSS_MEDIAN = 0.65
MIN_SEPARATION_GAIN = 0.15
MAX_STRONG_CROSS_MEDIAN = 0.45
MIN_SPLIT_COVERAGE = 0.65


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


def _nearest_core_score(vector: np.ndarray, core_vectors: np.ndarray) -> float:
    similarities = np.clip(core_vectors @ vector, -1.0, 1.0)
    if not len(similarities):
        return -1.0
    nearest = np.sort(similarities)[-min(3, len(similarities)):]
    return float(np.mean(nearest))


def _jaccard_scores(index: int, candidates: list[int],
                    person_ids: list[frozenset[str]]) -> dict[int, float]:
    """Return person similarities only for candidate images with confirmed identities."""
    people = person_ids[index]
    if not people:
        return {}
    scores = {}
    for candidate in candidates:
        other = person_ids[candidate]
        if other:
            scores[candidate] = len(people & other) / len(people | other)
    return scores


def _manual_assignment_score(index: int, references: list[int], prototype: np.ndarray,
                             normalized: np.ndarray, person_ids: list[frozenset[str]],
                             person_weight: float) -> float:
    """Adjust the semantic prototype score only by confirmed image-pair evidence."""
    semantic_score = float(normalized[index] @ prototype)
    if person_weight <= 0.0 or not person_ids[index] or not references:
        return semantic_score
    person_delta = 0.0
    for reference in references:
        reference_people = person_ids[reference]
        if reference_people:
            pair_semantic = float(normalized[index] @ normalized[reference])
            jaccard = len(person_ids[index] & reference_people) / len(
                person_ids[index] | reference_people)
            person_delta += jaccard - pair_semantic
    return semantic_score + person_weight * person_delta / len(references)


def _blend_scores(scores: np.ndarray, candidate_indices: list[int],
                  person_scores: dict[int, float], weight: float) -> np.ndarray:
    """Blend pairwise person similarity while leaving unknown-person pairs untouched."""
    result = scores.copy()
    for offset, candidate in enumerate(candidate_indices):
        if candidate in person_scores:
            result[offset] = ((1.0 - weight) * result[offset] +
                              weight * person_scores[candidate])
    return result


def _build_person_postings(person_ids: list[frozenset[str]],
                           ordered_indices: np.ndarray) -> dict[str, list[int]]:
    """Build linear-size postings in deterministic image-ID order."""
    postings: dict[str, list[int]] = {}
    for index in ordered_indices:
        image_index = int(index)
        for person_id in person_ids[image_index]:
            postings.setdefault(person_id, []).append(image_index)
    return postings


def _build_person_candidate_graph(person_ids: list[frozenset[str]],
                                  postings: dict[str, list[int]]) -> list[list[int]]:
    """Build a symmetric, degree-capped graph from confirmed identity postings.

    For each confirmed identity, images link to their adjacent members in
    image-ID order. Identities are processed in sorted order; each image keeps
    at most 64 candidates and only mutual selections survive symmetrization.
    This connects arbitrarily large same-person groups without quadratic edges
    or assigning any relationship to unknown identities.
    """
    candidates: list[list[int]] = [[] for _ in person_ids]
    candidate_sets: list[set[int]] = [set() for _ in person_ids]
    for _, members in sorted(postings.items()):
        for offset, index in enumerate(members):
            adjacent = []
            if offset:
                adjacent.append(members[offset - 1])
            if offset + 1 < len(members):
                adjacent.append(members[offset + 1])
            for candidate in adjacent:
                if (candidate not in candidate_sets[index] and
                        len(candidates[index]) < MAX_PERSON_CANDIDATES):
                    candidates[index].append(candidate)
                    candidate_sets[index].add(candidate)
    return [[candidate for candidate in row if index in candidate_sets[candidate]]
            for index, row in enumerate(candidates)]


def _select_neighbor_indices(similarities: np.ndarray, candidate_indices: list[int],
                             person_candidates: list[int],
                             limit: int = 64) -> np.ndarray:
    """Keep eligible person edges before filling remaining slots semantically.

    Person candidates were symmetrized and degree-capped upstream. Reserving
    their eligible edges here prevents the final top-k truncation from making
    those edges directional again.
    """
    candidates = np.asarray(candidate_indices, dtype=np.int64)
    eligible = candidates[similarities[candidates] >= 0.72].tolist()
    person_edges = set(person_candidates)
    selected = [candidate for candidate in eligible if candidate in person_edges]
    semantic = [candidate for candidate in eligible if candidate not in person_edges]
    slots = max(0, limit - len(selected))
    if len(semantic) > slots:
        semantic_array = np.asarray(semantic, dtype=np.int64)
        order = np.argsort(-similarities[semantic_array], kind="stable")[:slots]
        semantic = semantic_array[order].tolist()
    return np.asarray(sorted(selected + semantic), dtype=np.int64)


def _reference_similarities(references: list[int], normalized: np.ndarray,
                            person_ids: list[frozenset[str]],
                            person_weight: float) -> np.ndarray:
    similarities = normalized[references] @ normalized[references].T
    if person_weight <= 0.0:
        return similarities
    for left_offset, left in enumerate(references):
        left_people = person_ids[left]
        if not left_people:
            continue
        for right_offset in range(left_offset + 1, len(references)):
            right_people = person_ids[references[right_offset]]
            if right_people:
                jaccard = len(left_people & right_people) / len(left_people | right_people)
                score = ((1.0 - person_weight) * similarities[left_offset, right_offset] +
                         person_weight * jaccard)
                similarities[left_offset, right_offset] = score
                similarities[right_offset, left_offset] = score
    return similarities


def _anchor_scores(indices: list[int], anchor: int, normalized: np.ndarray,
                   person_ids: list[frozenset[str]], person_weight: float) -> np.ndarray:
    """Same pair evidence as density clustering, with unknown people left semantic."""
    scores = normalized[indices] @ normalized[anchor]
    if person_weight <= 0.0 or not person_ids[anchor]:
        return scores
    return _blend_scores(scores, indices,
                         _jaccard_scores(anchor, indices, person_ids), person_weight)


def _split_heterogeneous_group(group: list[int], ids: np.ndarray, normalized: np.ndarray,
                               person_ids: list[frozenset[str]], person_weight: float,
                               depth: int
                               ) -> tuple[list[int], list[int]] | None:
    """Try a conservative, supported two-anchor split using at most 64 references.

    Separation is evaluated on fresh representative samples of both resulting
    children, not just on the two most dissimilar anchors. Nothing is assigned
    to noise and no child is made solely to satisfy a size cap.
    """
    if len(group) < MIN_SPLIT_LEAF:
        return None
    references = _representative_indices(group, ids)
    similarities = _reference_similarities(references, normalized, person_ids, person_weight)
    left, right = np.triu_indices(len(references), k=1)
    pairs = similarities[left, right]
    if float(np.quantile(pairs, 0.10)) >= HETEROGENEITY_P10_THRESHOLD:
        return None
    # Prefer dissimilar anchors backed by nearby references on both sides;
    # isolated points (or a small tail of chains) cannot force fragmentation.
    support = np.sum(similarities >= MIN_CHILD_QUARTILE, axis=1)
    eligible = np.flatnonzero((pairs < HETEROGENEITY_P10_THRESHOLD)
                             & (support[left] >= 3) & (support[right] >= 3))
    order = eligible[np.argsort(pairs[eligible], kind="stable")][:MAX_SPLIT_ANCHOR_PAIRS]
    ordered = sorted(group, key=lambda index: int(ids[index]))
    minimum = max(MIN_SPLIT_CHILD, math.ceil(len(group) * 0.10))
    for pair_index in order:
        anchors = references[int(left[pair_index])], references[int(right[pair_index])]
        first_scores = _anchor_scores(ordered, anchors[0], normalized, person_ids, person_weight)
        second_scores = _anchor_scores(ordered, anchors[1], normalized, person_ids, person_weight)
        first = [index for index, choose_first in zip(ordered, first_scores >= second_scores) if choose_first]
        second = [index for index, choose_first in zip(ordered, first_scores >= second_scores) if not choose_first]
        if min(len(first), len(second)) < minimum:
            continue
        first_refs = _representative_indices(first, ids, MAX_CORE_REFERENCES // 2)
        second_refs = _representative_indices(second, ids, MAX_CORE_REFERENCES // 2)
        combined = _reference_similarities(first_refs + second_refs, normalized,
                                           person_ids, person_weight)
        pivot = len(first_refs)
        within = [combined[:pivot, :pivot][np.triu_indices(pivot, k=1)],
                  combined[pivot:, pivot:][np.triu_indices(len(second_refs), k=1)]]
        cross = float(np.median(combined[:pivot, pivot:]))
        child_quartile = min(float(np.quantile(scores, 0.25)) for scores in within)
        child_median = min(float(np.median(scores)) for scores in within)
        compact = child_quartile >= MIN_CHILD_QUARTILE
        # A long chain can require multiple cuts before *both* children are compact.
        # Allow this only with much stronger separation and a demonstrated median
        # cohesion gain, and never on the final splitting level.
        strong_recursive = (depth + 1 < MAX_SPLIT_DEPTH
                            and cross <= MAX_STRONG_CROSS_MEDIAN
                            and child_median >= MIN_CHILD_QUARTILE
                            and child_median >= float(np.median(pairs)) + MIN_SEPARATION_GAIN)
        if ((compact or strong_recursive) and cross <= MAX_CROSS_MEDIAN
                and child_median >= cross + MIN_SEPARATION_GAIN):
            return first, second
    return None


def _refine_density_groups(groups: list[list[int]], ids: np.ndarray, normalized: np.ndarray,
                           person_ids: list[frozenset[str]], person_weight: float
                           ) -> tuple[list[list[int]], set[int], int]:
    """Bounded recursive bisection; mark split descendants for adaptive coverage."""
    refined: list[list[int]] = []
    split_children: set[int] = set()
    split_count = 0

    def refine(group: list[int], depth: int) -> None:
        nonlocal split_count
        result = (_split_heterogeneous_group(group, ids, normalized, person_ids, person_weight, depth)
                  if depth < MAX_SPLIT_DEPTH else None)
        if result is None:
            refined.append(group)
            if depth:
                split_children.add(int(np.min(ids[group])))
            return
        split_count += 1
        for child in result:
            refine(child, depth + 1)

    for group in groups:
        refine(group, 0)
    refined.sort(key=lambda group: int(np.min(ids[group])))
    return refined, split_children, split_count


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
                      assignment_mode: str | None = None,
                      person_ids: Mapping[int, AbstractSet[str]] | None = None,
                      person_weight: float = 0.0) -> dict[str, Any]:
    """Return deterministic compact islands and separately positioned density outliers."""
    if not math.isfinite(person_weight) or not 0.0 <= person_weight <= 1.0:
        raise ValueError("Das Personengewicht muss zwischen 0 und 1 liegen.")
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
    people_by_image = person_ids or {}
    confirmed_people = ([frozenset(people_by_image.get(int(image_id), ())) for image_id in ids]
                        if person_weight > 0.0 else [frozenset() for _ in ids])
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized = vectors / np.maximum(norms, 1e-12)
    person_candidates = [[] for _ in ids]
    if person_weight > 0.0:
        person_image_order = np.argsort(ids, kind="stable")
        person_postings = _build_person_postings(confirmed_people, person_image_order)
        person_candidates = _build_person_candidate_graph(confirmed_people, person_postings)
    neighbors = []
    for start in range(0, len(ids), 512):
        similarities = np.clip(normalized[start:start + 512] @ normalized.T, -1.0, 1.0)
        for row_offset, row in enumerate(similarities):
            image_index = start + row_offset
            if person_weight > 0.0 and confirmed_people[image_index]:
                # Limit semantic comparisons to the top 64 semantic neighbors;
                # add at most 64 person-overlap candidates to catch person-only
                # matches. Their union is bounded at 128 before the usual
                # strongest-64 neighbor truncation below.
                semantic_candidates = np.flatnonzero(row >= 0.72)
                if len(semantic_candidates) > MAX_PERSON_CANDIDATES:
                    semantic_candidates = semantic_candidates[
                        np.argsort(-row[semantic_candidates], kind="stable")[
                            :MAX_PERSON_CANDIDATES]]
                candidate_indices = semantic_candidates.tolist()
                candidate_set = set(candidate_indices)
                candidate_indices.extend(candidate for candidate in person_candidates[image_index]
                                          if candidate not in candidate_set)
                candidate_indices.sort()
                for candidate in candidate_indices:
                    target_people = confirmed_people[image_index]
                    candidate_people = confirmed_people[candidate]
                    if target_people and candidate_people:
                        jaccard = (len(target_people & candidate_people) /
                                   len(target_people | candidate_people))
                        row[candidate] = ((1.0 - person_weight) * row[candidate] +
                                          person_weight * jaccard)
                nearby = _select_neighbor_indices(
                    row, candidate_indices, person_candidates[image_index])
            else:
                # With no confirmed identity, preserve the original semantic
                # neighbor search exactly, including its usual top-64 limit.
                nearby = np.flatnonzero(row >= 0.72)
            if len(nearby) > 64:
                nearby = nearby[np.argsort(-row[nearby], kind="stable")[:64]]
            neighbors.append(nearby.tolist())
    min_samples = 3 if len(ids) >= 5 else 2
    groups = _density_groups_from_neighbors(neighbors, min_samples=min_samples)
    groups = [g for g in groups if len(g) >= 2]
    groups, split_children, split_count = _refine_density_groups(
        groups, ids, normalized, confirmed_people, person_weight)
    split_group_indices = {index for index, group in enumerate(groups)
                           if int(np.min(ids[group])) in split_children}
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
            similarities = _reference_similarities(
                references, normalized, confirmed_people, person_weight)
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
            coverage_scores: dict[int, float] = {}
            if assignment_mode == "manual":
                similarities = normalized[idx] @ prototypes_matrix.T
                candidate_groups = list(range(len(groups)))
                scores = []
                for group_index in candidate_groups:
                    references = core_references[group_index]
                    scores.append(_manual_assignment_score(
                        idx, references, prototypes_matrix[group_index], normalized,
                        confirmed_people, person_weight))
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
                    semantic_scores = normalized[references] @ normalized[idx]
                    person_scores = _jaccard_scores(idx, references, confirmed_people)
                    combined_scores = _blend_scores(
                        semantic_scores, references, person_scores, person_weight)
                    if len(combined_scores):
                        if group_index in split_group_indices:
                            coverage_scores[group_index] = float(np.median(combined_scores))
                        nearest = np.sort(combined_scores)[-min(3, len(combined_scores)):]
                        scores.append(float(np.mean(nearest)))
                    else:
                        scores.append(-1.0)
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
            if (required_threshold is None or best_score < required_threshold
                    or (best_group in coverage_scores
                        and coverage_scores[best_group] < MIN_SPLIT_COVERAGE)):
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
    diagnostics["density_splits"] = split_count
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
                          assignment_mode: str | None = None,
                          person_ids: Mapping[int, AbstractSet[str]] | None = None,
                          person_weight: float = 0.0) -> str:
    digest = hashlib.sha256()
    digest.update(LAYOUT_VERSION.encode())
    digest.update(model_id.encode())
    digest.update(model_version.encode())
    digest.update(repr(assignment_threshold).encode())
    digest.update(repr(assignment_margin).encode())
    digest.update(repr(assignment_mode).encode())
    if person_weight > 0.0:
        digest.update(b"person-weight:")
        digest.update(repr(person_weight).encode())
        people_by_image = person_ids or {}
        relevant_people = tuple(
            (int(image_id), tuple(sorted(people_by_image.get(int(image_id), ()))))
            for image_id in np.asarray(image_ids, dtype=np.int64)
        )
        digest.update(repr(relevant_people).encode())
    digest.update(np.asarray(image_ids, dtype="<i8").tobytes())
    digest.update(np.ascontiguousarray(matrix, dtype="<f4").tobytes())
    return digest.hexdigest()
