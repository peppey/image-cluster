"""Conservative semantic splits guard against density chains, not cluster size."""
import math

import numpy as np

from visual_atlas import clustering
from visual_atlas.clustering import embedding_fingerprint, layout_embeddings


def chain(count=12):
    # Consecutive modes have cosine 0.766 (>0.72), but the endpoints
    # are nearly orthogonal. Every mode has independent density support.
    angles = np.repeat(np.deg2rad([0., 40., 80.]), count)
    return np.column_stack([np.cos(angles), np.sin(angles), np.zeros(len(angles))]).astype(np.float32)


def members(result):
    return [cluster["member_ids"] for cluster in result["clusters"]]


def assert_complete(ids, result):
    represented = [image_id for cluster in members(result) for image_id in cluster] + result["outliers"]
    assert sorted(represented) == sorted(ids.tolist())
    assert len(set(represented)) == len(represented)
    assert set(result["points"]) == set(ids.tolist())


def test_density_chain_splits_only_when_children_are_supported():
    matrix = chain()
    ids = np.arange(1, len(matrix) + 1)
    result = layout_embeddings(ids, matrix, assignment_mode="dbscan")
    assert result["diagnostics"]["density_splits"] == 1
    assert len(result["clusters"]) == 2 and result["outliers"] == []
    assert result["clusters"][0]["id"] == "cluster-1"  # existing ID retained
    assert result["points"][1][0] != result["points"][len(ids)][0]
    assert all(len(cluster) >= 5 for cluster in members(result))
    assert_complete(ids, result)
    assert result == layout_embeddings(ids, matrix, assignment_mode="dbscan")
    # Image-ID order, not incidental matrix order, determines refinement.
    reverse = layout_embeddings(ids[::-1], matrix[::-1], assignment_mode="dbscan")
    assert members(reverse) == members(result)


def test_large_homogeneous_leaf_is_not_split_by_size():
    rng = np.random.default_rng(42)
    matrix = np.tile([1.0, 0.0, 0.0], (100, 1)) + rng.normal(0, .005, (100, 3))
    ids = np.arange(1, len(matrix) + 1)
    result = layout_embeddings(ids, matrix, assignment_mode="adaptive")
    assert result["diagnostics"]["density_splits"] == 0
    assert len(result["clusters"]) == 1 and members(result)[0] == ids.tolist()
    assert_complete(ids, result)


def test_small_or_thin_tail_does_not_force_split():
    matrix = chain(3)
    ids = np.arange(1, len(matrix) + 1)
    result = layout_embeddings(ids, matrix, assignment_mode="dbscan")
    assert result["diagnostics"]["density_splits"] == 0
    assert members(result) == [ids.tolist()]
    # A thin tail of only two photos doesn't have adequate child size/support.
    matrix = np.vstack([np.tile([1.,0.,0.],(24,1)), chain(2)[2:]])
    ids = np.arange(1, len(matrix) + 1)
    result = layout_embeddings(ids, matrix, assignment_mode="dbscan")
    assert result["diagnostics"]["density_splits"] == 0
    assert_complete(ids, result)


def test_adaptive_recalibrates_after_split_and_keeps_unrelated_edge_out():
    matrix = chain()
    # Candidate with nearest similarity .69: below the density threshold;
    # previously dragged into a heterogeneous group by adaptive floor .65.
    matrix = np.vstack([matrix, [.69, 0., math.sqrt(1-.69**2)]])
    ids = np.arange(1,len(matrix)+1)
    result = layout_embeddings(ids,matrix,assignment_mode="adaptive")
    assert result["diagnostics"]["density_splits"] == 1
    assert result["outliers"] == [int(ids[-1])]
    assert result["points"][int(ids[-1])][0] is None
    assert result["assigned_count"] == 0
    assert_complete(ids,result)


def test_confirmed_person_weight_is_respected_even_for_heterogeneous_semantics():
    matrix = chain()
    ids = np.arange(1, len(matrix) + 1)
    semantic = layout_embeddings(ids, matrix, assignment_mode="dbscan")
    people = {int(i): {"same-confirmed-person"} for i in ids}
    person_only = layout_embeddings(ids,matrix,person_ids=people,person_weight=1.0,assignment_mode="dbscan")
    assert semantic["diagnostics"]["density_splits"] == 1
    assert person_only["diagnostics"]["density_splits"] == 0
    assert members(person_only) == [ids.tolist()]
    assert layout_embeddings(ids,matrix,person_ids=people,person_weight=0.0,assignment_mode="dbscan") == semantic
    unknown = layout_embeddings(ids,matrix,person_ids={1:{"single"}},person_weight=1.0,assignment_mode="dbscan")
    assert members(unknown) == members(semantic)
    assert_complete(ids,person_only)


def test_layout_fingerprint_invalidates_old_cached_members(monkeypatch):
    matrix=chain()
    ids=np.arange(1,len(matrix)+1)
    current=embedding_fingerprint("fixture","v1",ids,matrix)
    monkeypatch.setattr(clustering,"LAYOUT_VERSION","4")
    assert current != embedding_fingerprint("fixture","v1",ids,matrix)


def test_api_refreshes_old_layout_without_reembedding(ctx, photos, embedder, monkeypatch):
    from conftest import make_image
    from fastapi.testclient import TestClient
    from visual_atlas.api import create_app

    matrix = chain(6)
    for index in range(len(matrix)):
        make_image(photos / f"{index:02}.jpg", color=(index * 10, 50, 70))
    ctx.add_source(str(photos))
    ctx.s.sync.start(embed=False)
    ctx.s.sync.wait(30)
    ids = np.array([row[0] for row in ctx.s.repo.db.conn().execute("SELECT id FROM images ORDER BY id")])
    model = "open_clip:fixture:chain"
    ctx.config.model = model
    ctx.s.repo.upsert_model(model, "Synthetic fixture", "v1", "open_clip", 3)
    ctx.s.repo.store_embeddings(model, ids.tolist(), matrix)
    before = ctx.s.repo.load_matrix(model)[1].copy()
    client = TestClient(create_app(ctx))
    # Simulate previously cached density-only membership, using the previous version
    # fingerprint, not a real user's database.
    with monkeypatch.context() as legacy:
        legacy.setattr(clustering, "LAYOUT_VERSION", "4")
        legacy.setattr(clustering, "_refine_density_groups",
                       lambda groups, *_: (groups, set(), 0))
        old = client.get("/api/clusters").json()
        old_fp = ctx.s.repo.get_latest_cluster_layout(model)["fingerprint"]
        assert old["cluster_total"] == 1
    updated = client.get("/api/clusters?diagnostics=true")
    assert updated.status_code == 200
    output = updated.json()
    assert output["cluster_total"] == 2 and output["diagnostics"]["density_splits"] == 1
    assert output["core_count"] + output["assigned_count"] + output["outlier_count"] == len(ids)
    assert ctx.s.repo.get_latest_cluster_layout(model)["fingerprint"] != old_fp
    assert np.array_equal(before, ctx.s.repo.load_matrix(model)[1])
    assert embedder.images_embedded == 0
    assert client.post("/api/clusters/recalculate").status_code == 200
    assert embedder.images_embedded == 0


def test_long_density_chain_is_recursively_refined_without_losing_photos():
    angles = np.repeat(np.deg2rad(np.arange(8)*35), 10)
    matrix = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(len(angles))]).astype(np.float32)
    ids = np.arange(1,len(matrix)+1)
    result = layout_embeddings(ids,matrix,assignment_mode="dbscan")
    assert result["diagnostics"]["density_splits"] >= 3
    assert len(result["clusters"]) >= 4
    for group in members(result):
        vectors = matrix[np.array(group)-1]
        scores = (vectors @ vectors.T)[np.triu_indices(len(group),1)]
        assert np.quantile(scores,.25) >= .72
    assert_complete(ids,result)
