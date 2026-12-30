import math

import numpy as np

from visual_atlas.cluster_hierarchy import build_cluster_hierarchy, theme_layout, theme_radius
from visual_atlas.clustering import layout_embeddings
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


def test_normalized_identical_descriptive_names_group_despite_different_centroids():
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
    assert {child["id"] for child in food["children"]} == {"1", "2", "4"}
    assert food["count"] == 9 and food["cluster_count"] == 3
    assert {child["id"] for theme in themes for child in theme["children"]} == {
        "1", "2", "3", "4",
    }
    assert sum(theme["count"] for theme in themes) == sum(leaf["count"] for leaf in leaves)


def test_semantic_family_requires_its_documented_similarity_gate():
    leaves = [cluster("1", "Essen"), cluster("2", "Kuchen und Backen")]
    rejected = build_cluster_hierarchy(leaves, {
        "1": np.array([1.0, 0.0]),
        "2": np.array([0.64, np.sqrt(1 - 0.64 ** 2)]),
    })
    accepted = build_cluster_hierarchy(leaves, {
        "1": np.array([1.0, 0.0]),
        "2": np.array([0.66, np.sqrt(1 - 0.66 ** 2)]),
    })

    assert all(theme["cluster_count"] == 1 for theme in rejected)
    assert len(accepted) == 1
    assert accepted[0]["name"] == "Essen und Trinken"


def test_exact_name_pregroup_cannot_bridge_differently_named_themes():
    leaves = [cluster("1", "Wald"), cluster("2", "Wald"),
              cluster("3", "Berge"), cluster("4", "Dokumente")]
    vectors = {"1": np.array([1., 0.]), "2": np.array([0., 1.]),
               "3": np.array([.99, .1]), "4": np.array([0., 1.])}
    themes = build_cluster_hierarchy(leaves, vectors)
    assert sorted(theme["cluster_count"] for theme in themes) == [1, 1, 2]
    assert {child["id"] for child in next(theme for theme in themes if theme["name"] == "Wald")["children"]} == {"1","2"}
    assert themes == build_cluster_hierarchy(list(reversed(leaves)), vectors)


def test_different_compatible_names_still_require_every_cross_pair():
    leaves = [cluster("1", "Wald"), cluster("2", "Berge"), cluster("3", "Gärten und Parks")]
    vectors = {str(i + 1): np.array([np.cos(angle), np.sin(angle)])
               for i, angle in enumerate((0., .5, 1.))}
    themes = build_cluster_hierarchy(leaves, vectors)
    assert sorted(theme["cluster_count"] for theme in themes) == [1, 2]


def test_fallback_unavailable_labels_use_neutral_names_and_invalid_centroid_stays_singleton():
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

    assert len(themes) == 2
    fallback = next(theme for theme in themes if theme["name"] == "Ähnliche Motive")
    assert fallback["cluster_count"] == 4
    invalid = next(theme for theme in themes if theme["name"] == "Essen")
    assert invalid["cluster_count"] == 1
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


def test_actual_density_leaves_form_broader_parent_themes():
    # Four coherent, distinct leaf groups; each neighboring pair is below the
    # 0.72 density cut. The first pair has compatible current labels and the
    # second has strong embedding evidence but no usable labels.
    prototypes = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.66, np.sqrt(1 - 0.66 ** 2), 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.705, np.sqrt(1 - 0.705 ** 2)],
    ], dtype=np.float32)
    matrix = np.repeat(prototypes, 5, axis=0)
    ids = np.arange(1, len(matrix) + 1)
    leaves = layout_embeddings(ids, matrix, assignment_mode="dbscan")["clusters"]
    assert len(leaves) == 4
    centroids = {}
    original_members = {leaf["id"]: list(leaf["member_ids"]) for leaf in leaves}
    for i, leaf in enumerate(leaves):
        leaf.update(name=("Wandern", "Natur und Landschaften", "Cluster 3", "Cluster 4")[i],
                    label_status="automatic" if i < 2 else "unavailable",
                    label_version=LABEL_VERSION_KEY)
        centroids[leaf["id"]] = matrix[np.array(leaf["member_ids"]) - 1].mean(axis=0)
    themes = build_cluster_hierarchy(leaves, centroids)
    assert {theme["name"]: theme["cluster_count"] for theme in themes} == {
        "Draußen und Natur": 2, "Ähnliche Motive": 2,
    }
    assert sum(theme["count"] for theme in themes) == len(ids)
    assert {leaf["id"]: leaf["member_ids"] for leaf in leaves} == original_members


def test_unlabelled_leaf_cannot_bridge_contradictory_reliable_families():
    leaves = [cluster("1", "Essen"), cluster("2", "Cluster 2"),
              cluster("3", "Dokumente")]
    vectors = {leaf["id"]: np.array([1.0, 0.0]) for leaf in leaves}
    themes = build_cluster_hierarchy(leaves, vectors)
    assert sorted(theme["cluster_count"] for theme in themes) == [1, 2]
    assert not any({"1", "3"} <= {child["id"] for child in theme["children"]}
                   for theme in themes)


def test_embedding_only_fallback_rejects_moderate_similarity():
    leaves = [cluster("1", "Cluster 1"), cluster("2", "Cluster 2")]
    vectors = {"1": np.array([1.0, 0.0]),
               "2": np.array([0.68, np.sqrt(1 - 0.68 ** 2)])}
    assert len(build_cluster_hierarchy(leaves, vectors)) == 2

def test_broad_family_same_name_is_grouped_but_specific_name_needs_cross_pair_gate():
    leaves = [cluster("1", "Draußen und Natur"), cluster("2", "Draußen und Natur"),
              cluster("3", "Wald")]
    # Same descriptive family name joins regardless of centroid, but the
    # specific Wald leaf is incompatible with the second family leaf.
    vectors = {"1": np.array([1.0, 0.0]), "2": np.array([0.65, np.sqrt(1 - .65**2)]),
               "3": np.array([0.7, -np.sqrt(1 - .7**2)])}
    themes = build_cluster_hierarchy(leaves, vectors)
    assert sorted(theme["cluster_count"] for theme in themes) == [1, 2]
    assert {c["id"] for c in next(t for t in themes if t["name"] == "Draußen und Natur")["children"]} == {"1","2"}


def test_neutral_names_and_obsolete_labels_do_not_trigger_name_grouping():
    leaves = [cluster("1", "Ähnliche Motive"), cluster("2", "Ähnliche Motive"),
              cluster("3", "Verschiedene Motive"), cluster("4", "Verschiedene Motive"),
              cluster("5", "Cluster 1"), cluster("6", "Cluster 1"),
              cluster("7", "Wald", label_version="old"), cluster("8", "Wald", label_status="unavailable")]
    vectors = {leaf["id"]: np.eye(len(leaves))[i] for i, leaf in enumerate(leaves)}
    assert len(build_cluster_hierarchy(leaves,vectors)) == len(leaves)


def test_same_current_label_can_group_even_with_missing_or_invalid_centroid():
    leaves = [cluster("1", "Wald"), cluster("2", "Wald"), cluster("3", "Wald")]
    vectors = {"1":np.array([1.,0.]),"2":np.array([np.nan,0.])}
    themes=build_cluster_hierarchy(leaves,vectors)
    assert len(themes)==1 and themes[0]["name"]=="Wald" and themes[0]["count"]==9


def test_theme_area_increases_with_count_and_respects_minimum_hit_target():
    counts = [1, 4, 20, 200, 1_000_000]
    radii = [theme_radius(count, counts[-1]) for count in counts]
    assert all(1.8 <= r <= 5.0 for r in radii)
    assert radii == sorted(set(radii))
    assert radii[-1] == 5.0
    # Above the baseline area, twice the image count means twice the area.
    baseline = theme_radius(0, 100) ** 2
    assert math.isclose(theme_radius(20, 100) ** 2 - baseline,
                        2 * (theme_radius(10, 100) ** 2 - baseline))


def test_variable_size_theme_layout_keeps_all_coincident_centers_separate():
    counts = [1, 2, 20, 400, 1_000_000] * 25
    leaves = [{"id": str(i), "x": 0.0, "y": 0.0} for i in range(len(counts))]
    themes = [{"id": str(i), "count": count, "children": [{"id": str(i)}]}
              for i, count in enumerate(counts)]
    positions = theme_layout(themes, leaves)
    radii = {theme["id"]: theme_radius(theme["count"], max(counts)) for theme in themes}
    for i, a in enumerate(themes):
        for b in themes[i + 1:]:
            assert math.dist(positions[a["id"]], positions[b["id"]]) >= (
                radii[a["id"]] + radii[b["id"]] + 1 - 1e-10)
    assert positions == theme_layout(themes, list(reversed(leaves)))


def test_api_same_name_parent_preserves_leaves_geometry_and_filtered_identity(ctx, photos, monkeypatch, embedder):
    from conftest import make_image
    from fastapi.testclient import TestClient
    from visual_atlas.api import create_app
    from visual_atlas.semantic_labels import LABEL_VERSION, VOCABULARY_VERSION

    # Two distinct orthogonal density leaves, with the same current validated
    # descriptive label. Images, vectors and labels are synthetic fixtures.
    for i in range(8):
        year = 2020 if i < 4 else 2025
        make_image(photos / f"{i}.jpg", color=(i * 20, 50, 80),
                   exif_date=f"{year}:01:02 00:00:00")
    ctx.add_source(str(photos))
    ctx.s.sync.start(embed=False)
    ctx.s.sync.wait(30)
    ids = np.array([r[0] for r in ctx.s.repo.db.conn().execute("SELECT id FROM images ORDER BY filename")])
    matrix = np.repeat(np.eye(2,dtype=np.float32),4,axis=0)
    model = "open_clip:fixture:identical"
    ctx.config.model = model
    ctx.s.repo.upsert_model(model,"Fixture","v1","open_clip",2)
    ctx.s.repo.store_embeddings(model,ids.tolist(),matrix)
    before_ids, before_matrix = ctx.s.repo.load_matrix(model)
    calls = []
    def fixture_labels(groups,*args,**kwargs):
        calls.append(True)
        for group in groups:
            group.update(name="Wald",label_status="automatic",
                         label_version=f"{LABEL_VERSION}:{VOCABULARY_VERSION}")
        return True
    monkeypatch.setattr("visual_atlas.api.label_clusters", fixture_labels)
    monkeypatch.setattr("visual_atlas.api.openclip.is_available", lambda:False)
    client = TestClient(create_app(ctx))
    response = client.get("/api/clusters")
    assert response.status_code == 200
    data = response.json()
    assert data["cluster_total"] == 2 and len(data["metaclusters"])==1
    theme = data["metaclusters"][0]
    assert theme["name"]=="Wald" and theme["count"]==8 and theme["cluster_count"]==2
    child_ids = {child["id"] for child in theme["children"]}
    assert child_ids == {leaf["id"] for leaf in data["clusters"]}
    assert sum(leaf["count"] for leaf in data["clusters"]) == 8
    child_images = []
    for child in child_ids:
        response = client.get(f"/api/clusters/{child}/images?limit=20").json()
        assert response["total"] == 4
        child_images.extend(item["id"] for item in response["items"])
    assert sorted(child_images)==sorted(ids.tolist())
    selected=client.get("/api/clusters",params={"metacluster_id":theme["id"]}).json()
    assert {leaf["id"] for leaf in selected["clusters"]}==child_ids
    cached=client.get("/api/clusters").json()
    assert cached["computed_at"]==data["computed_at"] and len(calls)==1
    filtered=client.get("/api/clusters",params={"year":2020}).json()["metaclusters"][0]
    assert filtered["id"]==theme["id"] and filtered["count"]==4 and filtered["cluster_count"]==1
    assert (filtered["layout_x"],filtered["layout_y"])==(theme["layout_x"], theme["layout_y"])
    assert filtered["children"][0]["id"] in child_ids
    assert filtered["children"][0]["representative"] is None
    assert embedder.images_embedded==0
    after_ids, after_matrix = ctx.s.repo.load_matrix(model)
    assert np.array_equal(before_ids,after_ids)
    assert np.array_equal(before_matrix,after_matrix)
