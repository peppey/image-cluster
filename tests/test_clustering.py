import numpy as np

from visual_atlas.clustering import embedding_fingerprint, layout_embeddings


def synthetic_groups():
    rng = np.random.default_rng(17)
    vectors = []
    for direction in range(3):
        center = np.eye(8, dtype=np.float32)[direction]
        vectors.extend(center + rng.normal(0, 0.025, (6, 8)).astype(np.float32))
    vectors.extend(np.eye(8, dtype=np.float32)[3:5])
    matrix = np.asarray(vectors, dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.arange(1, len(matrix) + 1), matrix


def test_density_groups_are_deterministic_compact_and_separate():
    ids, matrix = synthetic_groups()
    first = layout_embeddings(ids, matrix)
    second = layout_embeddings(ids, matrix)

    assert [c["count"] for c in first["clusters"]] == [6, 6, 6]
    assert first["outliers"] == [19, 20]
    assert first == second
    for i, left in enumerate(first["clusters"]):
        for right in first["clusters"][i + 1:]:
            distance = np.hypot(left["x"] - right["x"], left["y"] - right["y"])
            assert distance >= left["radius"] + right["radius"]
        members = left["member_ids"]
        assert len(members) == 6
        assert len({first["points"][image_id][0] for image_id in members}) == 1


def test_empty_and_small_embedding_sets_have_defined_results():
    empty = layout_embeddings(np.array([], dtype=np.int64), np.zeros((0, 0), dtype=np.float32))
    single = layout_embeddings(np.array([10]), np.array([[1.0, 0.0]], dtype=np.float32))
    pair = layout_embeddings(np.array([10, 11]), np.array([[1.0, 0.0], [0.99, 0.01]], dtype=np.float32))

    assert empty["clusters"] == [] and empty["outliers"] == []
    assert single["clusters"] == [] and single["outliers"] == [10]
    assert len(pair["clusters"]) == 1 and pair["clusters"][0]["count"] == 2


def test_embedding_fingerprint_changes_with_model_version_or_vectors():
    ids, matrix = synthetic_groups()
    original = embedding_fingerprint("model", "1", ids, matrix)
    changed = matrix.copy()
    changed[0, 0] += 0.1

    assert embedding_fingerprint("model", "1", ids, changed) != original
    assert embedding_fingerprint("model", "2", ids, matrix) != original
