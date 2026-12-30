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
    if frozenset((first[0], second[0])) in _COMPATIBLE_PAIRS:
        return COMPATIBLE_PAIR_THRESHOLD
    return FAMILY_THRESHOLD


def _tentative_label(cluster: dict) -> tuple[str, str] | None:
    """Only current descriptive vocabulary labels may form a possible theme."""
    if (cluster.get("label_status") != "tentative"
            or cluster.get("label_version") != f"{LABEL_VERSION}:{VOCABULARY_VERSION}"):
        return None
    name = _normalize_label(cluster.get("name", ""))
    prefix = "möglich: "
    return _LABELS.get(name[len(prefix):]) if name.startswith(prefix) else None


def build_cluster_hierarchy(clusters: list[dict],
                            centroids: dict[str, np.ndarray]) -> list[dict]:
    """Group identical current descriptive names, then compatible leaf groups.

    Exact reliable names are enough for a shared parent, independent of their
    core centroids. Different names still require complete-linkage similarity
    and compatible labels for every cross-pair. Neutral fallback names never
    trigger same-name grouping; tentative names stay possible and separate
    from automatic or neutral themes. Leaf memberships are never changed.
    """
    items = []
    units: list[list[int]] = []
    exact_units: dict[tuple[str, str], list[int]] = {}
    for cluster in sorted(clusters, key=lambda value: str(value["id"])):
        label = _reliable_label(cluster)
        tentative = _tentative_label(cluster)
        possible = (cluster.get("label_status") == "tentative"
                    or _normalize_label(cluster.get("name", "")).startswith("möglich:"))
        vector = centroids.get(str(cluster["id"]))
        if vector is not None:
            vector = np.asarray(vector, dtype=np.float64)
            norm = float(np.linalg.norm(vector))
            vector = (vector / norm if vector.ndim == 1 and np.isfinite(vector).all()
                      and norm > 1e-12 else None)

        index = len(items)
        items.append((cluster, label, vector, tentative, possible))
        key = (("automatic", _normalize_label(label[0])) if label is not None else
               ("tentative", _normalize_label(tentative[0])) if tentative is not None else None)
        if key is not None and key in exact_units:
            exact_units[key].append(index)
        else:
            unit = [index]
            units.append(unit)
            if key is not None:
                exact_units[key] = unit

    def compatible(first: int, second: int) -> bool:
        _, label, vector, _, possible = items[first]
        _, other_label, other_vector, _, other_possible = items[second]
        if possible or other_possible or vector is None or other_vector is None:
            return False
        threshold = _pair_threshold(label, other_label)
        return bool(threshold is not None and vector.shape == other_vector.shape
                    and float(vector @ other_vector) >= threshold)

    # Work with pregrouped units rather than single leaves. This makes the
    # exact-name promise independent of iteration order while retaining every
    # cross-pair check before different descriptive names can share a parent.
    groups: list[list[int]] = []
    for unit in units:
        selected = next((group for group in groups
                         if all(compatible(first, second)
                                for first in unit for second in group)), None)
        if selected is None:
            groups.append(unit.copy())
        else:
            selected.extend(unit)

    result = []
    for group in groups:
        group.sort()
        children = [items[index][0] for index in group]
        labels = [items[index][1] for index in group]
        tentative_labels = [items[index][3] for index in group]
        all_labels_reliable = all(label is not None for label in labels)
        all_tentative = all(label is not None for label in tentative_labels)
        # Composite tentative suggestions remain standalone: they are not
        # vocabulary labels and therefore cannot drive a same-name merge.
        # Nevertheless preserve the uncertainty marker in their parent summary.
        single_tentative = (len(children) == 1
                            and children[0].get("label_status") == "tentative"
                            and children[0].get("label_version") == f"{LABEL_VERSION}:{VOCABULARY_VERSION}"
                            and _normalize_label(children[0].get("name", "")).startswith("möglich:"))
        family = labels[0][1] if all_labels_reliable else None
        names = {item[0] for item in labels if item}
        if all_tentative:
            name = f"Möglich: {tentative_labels[0][0]}"
        elif len(children) > 1 and not all_labels_reliable:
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
            **({"label_status": "tentative"} if all_tentative or single_tentative else {}),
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
