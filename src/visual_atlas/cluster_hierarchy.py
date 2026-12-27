"""Conservative, derived theme groups for existing semantic leaf clusters."""
from __future__ import annotations

import hashlib
import unicodedata

import numpy as np

from .semantic_labels import CANDIDATES, COMPATIBLE_PAIRS, LABEL_VERSION, VOCABULARY_VERSION

HIERARCHY_VERSION = "1"
SAME_LABEL_THRESHOLD = 0.84
FAMILY_THRESHOLD = 0.90
COMPATIBLE_PAIR_THRESHOLD = 0.88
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
}


def _normalize_label(value: object) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())


_LABELS = {_normalize_label(name): (name, family) for name, _, family in CANDIDATES}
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


def _pair_threshold(first: tuple[str, str], second: tuple[str, str]) -> float | None:
    if first[1] != second[1]:
        return None
    if _normalize_label(first[0]) == _normalize_label(second[0]):
        return SAME_LABEL_THRESHOLD
    if frozenset((first[0], second[0])) in _COMPATIBLE_PAIRS:
        return COMPATIBLE_PAIR_THRESHOLD
    return FAMILY_THRESHOLD


def build_cluster_hierarchy(clusters: list[dict],
                            centroids: dict[str, np.ndarray]) -> list[dict]:
    """Group compatible leaves only when every pair passes its label and cosine gates.

    Leaves without a current, whitelisted label or a valid core centroid remain
    available as standalone themes. The grouping never changes leaf IDs or members.
    """
    items = []
    for cluster in sorted(clusters, key=lambda value: str(value["id"])):
        label = _reliable_label(cluster)
        vector = centroids.get(str(cluster["id"]))
        if label is None or vector is None:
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
        if label is None or vector is None:
            groups.append([index])
            continue
        selected = None
        for group_index, group in enumerate(groups):
            if any(items[member][1] is None or items[member][2] is None
                   for member in group):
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
        family = labels[0][1] if labels and labels[0] else None
        names = {item[0] for item in labels if item}
        if len(children) > 1 and len(names) == 1:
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
