"""Conservative, derived theme groups for existing semantic leaf clusters."""
from __future__ import annotations

import hashlib
import math
import unicodedata

import numpy as np

from .semantic_labels import CANDIDATES, COMPATIBLE_PAIRS, FAMILY_NAMES, LABEL_VERSION, VOCABULARY_VERSION

HIERARCHY_VERSION = "1"
# A parent theme must be broader than the DBSCAN leaf cut (0.72).
# Current, compatible labels provide additional evidence; missing labels do
# not provide evidence and therefore require a higher cosine similarity.
SAME_LABEL_THRESHOLD = 0.62
FAMILY_THRESHOLD = 0.68
COMPATIBLE_PAIR_THRESHOLD = 0.65
UNLABELLED_THRESHOLD = 0.70



def _normalize_label(value: object) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())


_LABELS = {_normalize_label(name): (name, family) for name, _, family in CANDIDATES}
for _family, _name in FAMILY_NAMES.items():
    _LABELS.setdefault(_normalize_label(_name), (_name, _family))
_COMPATIBLE_PAIRS = set()
for _pair, _display_name in COMPATIBLE_PAIRS.items():
    _names = sorted(_pair)
    _first = _LABELS.get(_normalize_label(_names[0]))
    _second = _LABELS.get(_normalize_label(_names[1]))
    if _first and _second and _first[1] == _second[1]:
        _COMPATIBLE_PAIRS.add(frozenset(_names))
    _combined_label = _LABELS.get(_normalize_label(_display_name))
    if _combined_label is None:
        _LABELS[_normalize_label(_display_name)] = (_display_name, _first[1] if _first else "")


def _reliable_label(cluster: dict) -> tuple[str, str] | None:
    expected_version = f"{LABEL_VERSION}:{VOCABULARY_VERSION}"
    if (cluster.get("label_status") != "automatic"
            or cluster.get("label_version") != expected_version):
        return None
    label = _normalize_label(cluster.get("name", ""))
    return _LABELS.get(label)


def _pair_threshold(first: tuple[str, str] | None,
                    second: tuple[str, str] | None) -> float | None:
    if first is None or second is None:
        return UNLABELLED_THRESHOLD
    if first[1] != second[1]:
        return None
    if _normalize_label(first[0]) == _normalize_label(second[0]):
        if first[0] == FAMILY_NAMES.get(first[1]) and not any(
                name == first[0] and family == first[1] for name, _, family in CANDIDATES):
            return FAMILY_THRESHOLD
        return SAME_LABEL_THRESHOLD
    if frozenset((first[0], second[0])) in _COMPATIBLE_PAIRS:
        return COMPATIBLE_PAIR_THRESHOLD
    return FAMILY_THRESHOLD


def build_cluster_hierarchy(clusters: list[dict],
                            centroids: dict[str, np.ndarray]) -> list[dict]:
    """Group compatible leaves only when every pair passes its label and cosine gates.

    Missing or obsolete labels fall back to stronger embedding-only evidence
    and never supply a descriptive parent name. Invalid core centroids remain
    standalone. The grouping never changes leaf IDs or members.
    """
    items = []
    for cluster in sorted(clusters, key=lambda value: str(value["id"])):
        label = _reliable_label(cluster)
        vector = centroids.get(str(cluster["id"]))
        if vector is None:
            items.append((cluster, None, None))
            continue
        vector = np.asarray(vector, dtype=np.float64)
        norm = float(np.linalg.norm(vector))
        if vector.ndim != 1 or not np.isfinite(vector).all() or norm <= 1e-12:
            items.append((cluster, None, None))
            continue
        items.append((cluster, label, vector / norm))

    groups: list[list[int]] = []
    for index, (cluster, label, vector) in enumerate(items):
        if vector is None:
            groups.append([index])
            continue
        selected = None
        for group_index, group in enumerate(groups):
            if any(items[member][2] is None for member in group):
                continue
            compatible = True
            for member in group:
                other_label, other_vector = items[member][1:]
                threshold = _pair_threshold(label, other_label)
                if (threshold is None or vector.shape != other_vector.shape
                        or float(vector @ other_vector) < threshold):
                    compatible = False
                    break
            if compatible:
                selected = group_index
                break
        if selected is None:
            groups.append([index])
        else:
            groups[selected].append(index)

    result = []
    for group in groups:
        children = [items[index][0] for index in group]
        labels = [items[index][1] for index in group]
        all_labels_reliable = all(label is not None for label in labels)
        family = labels[0][1] if all_labels_reliable else None
        names = {item[0] for item in labels if item}
        if len(children) > 1 and not all_labels_reliable:
            name = "Ähnliche Motive"
        elif len(children) > 1 and len(names) == 1:
            name = labels[0][0]
        elif len(children) > 1 and family:
            name = FAMILY_NAMES.get(family, family.title())
        else:
            name = str(children[0].get("name") or "Unbenanntes Cluster")
        ids = sorted(str(child["id"]) for child in children)
        digest = hashlib.sha256(
            f"{HIERARCHY_VERSION}:{family or 'single'}:{','.join(ids)}".encode("utf-8")
        ).hexdigest()[:16]
        child_summaries = [{
            "id": str(child["id"]),
            "name": str(child.get("name") or "Unbenanntes Cluster"),
            "count": int(child.get("count", 0)),
            "representative": next(iter(child.get("representatives", [])), None),
        } for child in children if int(child.get("count", 0)) > 0]
        if not child_summaries:
            continue
        result.append({
            "id": f"theme-{digest}",
            "name": name,
            "count": sum(child["count"] for child in child_summaries),
            "cluster_count": len(child_summaries),
            "children": child_summaries,
        })
    return sorted(result, key=lambda group: (group["name"].casefold(), group["id"]))


def theme_radius(count: int, maximum: int) -> float:
    """Display area grows with photo count, with a legible minimum hit target."""
    share = max(0.0, min(1.0, count / max(1, maximum)))
    return math.sqrt(1.8 ** 2 + (5.0 ** 2 - 1.8 ** 2) * share)


def theme_layout(themes: list[dict], clusters: list[dict]) -> dict[str, tuple[float, float]]:
    """Pack parent islands near their underlying semantic leaf coordinates.

    Parent geometry is calculated on the complete, unfiltered hierarchy.
    The circle area reflects image count above a minimum hit-target area;
    collision resolution uses a spatial hash and bounded local search.
    """
    if not themes:
        return {}
    leaves = {str(c["id"]): c for c in clusters}
    targets = np.asarray([
        np.mean([[leaves[child["id"]]["x"], leaves[child["id"]]["y"]]
                 for child in theme["children"]], axis=0)
        for theme in themes
    ], dtype=float)
    targets -= np.mean(targets, axis=0)
    extent = max(float(np.max(np.linalg.norm(targets, axis=1))), 1e-12)
    max_count = max(int(theme.get("count", 1)) for theme in themes)
    radii = [theme_radius(int(theme.get("count", 1)), max_count) for theme in themes]
    targets *= max(3.0, 1.5 * float(np.mean(radii))) * math.sqrt(len(themes)) / extent
    gap = 1.0
    cell_size = 2 * max(radii) + gap
    golden = math.pi * (3 - math.sqrt(5))
    buckets: dict[tuple[int, int], list[tuple[float, float, float]]] = {}
    placed: dict[str, tuple[float, float]] = {}

    def place(x: float, y: float, island_radius: float) -> bool:
        bx, by = math.floor(x / cell_size), math.floor(y / cell_size)
        if any(math.hypot(x - px, y - py) < island_radius + previous_radius + gap
               for dx in (-1, 0, 1) for dy in (-1, 0, 1)
               for px, py, previous_radius in buckets.get((bx + dx, by + dy), [])):
            return False
        buckets.setdefault((bx, by), []).append((x, y, island_radius))
        return True

    fallback = 0
    for theme, (tx, ty), island_radius in zip(themes, targets, radii):
        phase = int(hashlib.sha256(theme["id"].encode()).hexdigest()[:8], 16) / 2**32 * 2 * math.pi
        for attempt in range(129):
            radius = 4.0 * math.sqrt(attempt)
            angle = phase + attempt * golden
            x, y = float(tx + radius * math.cos(angle)), float(ty + radius * math.sin(angle))
            if place(x, y, island_radius):
                break
        else:
            # Search an expanding spiral over the whole map; the monotonic
            # cursor prevents quadratic rescanning in dense, degenerate layouts.
            while True:
                fallback += 1
                radius = 7.0 * math.sqrt(fallback)
                x, y = radius * math.cos(fallback * golden), radius * math.sin(fallback * golden)
                if place(x, y, island_radius):
                    break
        placed[theme["id"]] = (x, y)
    return placed
