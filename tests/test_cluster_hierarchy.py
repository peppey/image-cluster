import math

import numpy as np

from visual_atlas.cluster_hierarchy import build_cluster_hierarchy, theme_layout
from visual_atlas.semantic_labels import LABEL_VERSION, VOCABULARY_VERSION


LABEL_VERSION_KEY = f"{LABEL_VERSION}:{VOCABULARY_VERSION}"


def cluster(cluster_id, name, count=3, **extra):
    return {
        "id": cluster_id,
        "name": name,
        "label_status": "automatic",
        "label_version": LABEL_VERSION_KEY,
        "count": count,
        "representatives": [int(cluster_id)],
        **extra,
    }


def test_normalized_similar_labels_group_but_unrelated_themes_do_not():
    leaves = [
        cluster("1", "  ESSEN  "),
        cluster("2", "Essen"),
        cluster("3", "Dokumente"),
        cluster("4", "Essen"),
    ]
    vectors = {
        "1": np.array([1.0, 0.0]),
        "2": np.array([0.99, 0.1]),
        "3": np.array([0.0, 1.0]),
        "4": np.array([0.0, 1.0]),
    }

    themes = build_cluster_hierarchy(leaves, vectors)

    food = next(theme for theme in themes if theme["name"] == "Essen")
    assert {child["id"] for child in food["children"]} == {"1", "2"}
    assert food["count"] == 6 and food["cluster_count"] == 2
    assert {child["id"] for theme in themes for child in theme["children"]} == {
        "1", "2", "3", "4",
    }
    assert sum(theme["count"] for theme in themes) == sum(leaf["count"] for leaf in leaves)


def test_semantic_family_requires_its_documented_similarity_gate():
    leaves = [cluster("1", "Essen"), cluster("2", "Kuchen und Backen")]
    rejected = build_cluster_hierarchy(leaves, {
        "1": np.array([1.0, 0.0]),
        "2": np.array([0.87, np.sqrt(1 - 0.87 ** 2)]),
    })
    accepted = build_cluster_hierarchy(leaves, {
        "1": np.array([1.0, 0.0]),
        "2": np.array([0.89, np.sqrt(1 - 0.89 ** 2)]),
    })

    assert all(theme["cluster_count"] == 1 for theme in rejected)
    assert len(accepted) == 1
    assert accepted[0]["name"] == "Essen und Trinken"


def test_complete_linkage_prevents_transitive_theme_chains():
    leaves = [cluster("1", "Essen"), cluster("2", "Essen"), cluster("3", "Essen")]
    vectors = {
        str(index + 1): np.array([np.cos(angle), np.sin(angle)])
        for index, angle in enumerate((0.0, 0.5, 1.0))
    }

    themes = build_cluster_hierarchy(leaves, vectors)

    assert sorted(theme["cluster_count"] for theme in themes) == [1, 2]


def test_fallback_unavailable_singleton_and_invalid_centroids_remain_usable():
    leaves = [
        cluster("1", "Cluster 1"),
        cluster("2", "Verschiedene Motive"),
        cluster("3", "Essen", label_status="unavailable"),
        cluster("4", "Essen", label_version="old"),
        cluster("5", "Essen"),
    ]
    centroids = {
        "1": np.array([1.0, 0.0]),
        "2": np.array([1.0, 0.0]),
        "3": np.array([1.0, 0.0]),
        "4": np.array([1.0, 0.0]),
        "5": np.array([np.nan, 0.0]),
    }

    themes = build_cluster_hierarchy(leaves, centroids)

    assert len(themes) == 5
    assert all(theme["cluster_count"] == 1 for theme in themes)
    assert {child["id"] for theme in themes for child in theme["children"]} == {
        "1", "2", "3", "4", "5",
    }


def test_filter_counts_change_without_changing_theme_or_leaf_membership():
    all_leaves = [cluster("1", "Essen", 4), cluster("2", "Essen", 5)]
    filtered_leaves = [cluster("1", "Essen", 2), cluster("2", "Essen", 1)]
    vectors = {"1": np.array([1.0, 0.0]), "2": np.array([0.99, 0.1])}

    all_themes = build_cluster_hierarchy(all_leaves, vectors)
    filtered_themes = build_cluster_hierarchy(filtered_leaves, vectors)

    assert all_themes[0]["id"] == filtered_themes[0]["id"]
    assert all_themes[0]["count"] == 9
    assert filtered_themes[0]["count"] == 3
    assert [child["id"] for child in filtered_themes[0]["children"]] == ["1", "2"]
    assert all("member_ids" not in child for theme in filtered_themes for child in theme["children"])
    assert [leaf["id"] for leaf in all_leaves] == ["1", "2"]


def test_empty_and_larger_synthetic_sets_are_deterministic():
    assert build_cluster_hierarchy([], {}) == []
    leaves = [cluster(str(index), "Essen", 1) for index in range(1, 401)]
    vectors = {leaf["id"]: np.array([1.0, 0.0]) for leaf in leaves}

    first = build_cluster_hierarchy(leaves, vectors)
    second = build_cluster_hierarchy(list(reversed(leaves)), vectors)

    assert len(first) == 1 and first[0]["cluster_count"] == 400
    assert first == second


def test_theme_layout_is_deterministic_and_nonoverlapping_with_coincident_centers():
    leaves = [{"id": str(i), "x": 0.0, "y": 0.0} for i in range(120)]
    themes = [{"id": leaf["id"], "children": [{"id": leaf["id"]}]} for leaf in leaves]
    positions = theme_layout(themes, leaves)
    assert positions == theme_layout(themes, list(reversed(leaves)))
    points = list(positions.values())
    assert len(points) == len(themes)
    assert all(math.isfinite(x) and math.isfinite(y) for x, y in points)
    assert all(math.dist(a, b) >= 11 - 1e-10 for i, a in enumerate(points)
               for b in points[i + 1:])
    assert len({round(y, 3) for _, y in points}) > 50
