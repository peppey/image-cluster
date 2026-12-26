import sqlite3

import numpy as np

from visual_atlas.clustering import (DEFAULT_ASSIGNMENT_THRESHOLD, MAX_CORE_REFERENCES,
                                     _representative_indices, embedding_fingerprint,
                                     layout_embeddings)
from visual_atlas.db import Database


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
        member_indexes = np.asarray(left["member_ids"], dtype=np.int64) - ids[0]
        prototype = matrix[member_indexes].mean(axis=0)
        prototype /= np.linalg.norm(prototype)
        expected = sorted(left["member_ids"], key=lambda image_id: (
            -float(matrix[image_id - ids[0]] @ prototype), image_id))[:3]
        assert left["representatives"] == expected
        for right in first["clusters"][i + 1:]:
            distance = np.hypot(left["x"] - right["x"], left["y"] - right["y"])
            assert distance >= left["radius"] + right["radius"]
        members = left["member_ids"]
        assert len(members) == 6
        assert len({first["points"][image_id][0] for image_id in members}) == 1


def test_empty_and_small_embedding_sets_have_defined_results():
    empty = layout_embeddings(np.array([], dtype=np.int64), np.zeros((0, 0), dtype=np.float32))
    single = layout_embeddings(np.array([10]), np.array([[1.0, 0.0]], dtype=np.float32))
    adaptive_single = layout_embeddings(np.array([10]), np.array([[1.0, 0.0]], dtype=np.float32),
                                        assignment_mode="adaptive")
    pair = layout_embeddings(np.array([10, 11]), np.array([[1.0, 0.0], [0.99, 0.01]], dtype=np.float32))

    assert empty["clusters"] == [] and empty["outliers"] == []
    assert single["clusters"] == [] and single["outliers"] == [10]
    assert adaptive_single["diagnostics"]["rejections"]["no_candidates"] == 1
    assert len(pair["clusters"]) == 1 and pair["clusters"][0]["count"] == 2


def test_second_stage_assigns_similar_noise_to_frozen_prototypes_only():
    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    ring = np.column_stack([
        np.full(12, np.sqrt(0.5)),
        np.sqrt(0.5) * np.cos(angles),
        np.sqrt(0.5) * np.sin(angles),
    ])
    ring = np.pad(ring, ((0, 0), (0, 5)))
    rng = np.random.default_rng(23)
    other_cluster = np.eye(8, dtype=np.float32)[4] + rng.normal(0, 0.02, (6, 8))
    other_cluster /= np.linalg.norm(other_cluster, axis=1, keepdims=True)
    edge = np.eye(8, dtype=np.float32)[0]
    foreign = np.eye(8, dtype=np.float32)[6]
    matrix = np.vstack([ring, other_cluster, edge, foreign]).astype(np.float32)
    ids = np.arange(1, len(matrix) + 1)

    first = layout_embeddings(ids, matrix)
    second = layout_embeddings(ids, matrix)

    assert first == second
    assert len(first["clusters"]) == 2
    ring_cluster = next(c for c in first["clusters"] if c["id"] == "cluster-1")
    assert ring_cluster["core_count"] == 12
    assert ring_cluster["assigned_count"] == 1
    assert ring_cluster["count"] == 13
    assert first["assigned_count"] == 1
    assert first["core_count"] == 18
    assert first["outliers"] == [20]
    assert first["points"][19][0] == "cluster-1"
    assert first["points"][19][3] is True
    assert first["points"][20][0] is None

    dbscan_only = layout_embeddings(ids, matrix, assignment_threshold=None)
    assert dbscan_only["outliers"] == [19, 20]
    assert dbscan_only["assigned_count"] == 0


def test_adaptive_assignment_uses_local_core_neighbors_and_keeps_isolated_images_out():
    rng = np.random.default_rng(77)
    center = np.eye(8, dtype=np.float32)[0]
    core = center + rng.normal(0, 0.25, (20, 8))
    core /= np.linalg.norm(core, axis=1, keepdims=True)
    candidates = rng.normal(size=(10_000, 8))
    candidates /= np.linalg.norm(candidates, axis=1, keepdims=True)
    candidate = candidates[416]
    isolated = np.eye(8, dtype=np.float32)[7]
    matrix = np.vstack([core, candidate, isolated]).astype(np.float32)
    ids = np.arange(1, len(matrix) + 1)

    dbscan = layout_embeddings(ids, matrix, assignment_threshold=None)
    adaptive = layout_embeddings(ids, matrix, assignment_mode="adaptive")

    assert dbscan["outliers"] == [14, 21, 22]
    assert adaptive["assigned_count"] == 2
    assert adaptive["outliers"] == [22]
    assert adaptive["diagnostics"]["rejections"] == {
        "threshold": 1, "margin": 0, "no_candidates": 0,
    }
    assert adaptive["diagnostics"]["top1"]["quantiles"]["p50"] < 0.80
    assert adaptive["diagnostics"]["top1"]["histogram"]["counts"]
    assert adaptive["diagnostics"]["margins"]["quantiles"] == {}


def test_adaptive_core_reference_sampling_is_deterministic_and_bounded():
    ids = np.arange(10_000, dtype=np.int64)
    first = _representative_indices(list(range(len(ids))), ids)
    second = _representative_indices(list(range(len(ids))), ids)

    assert first == second
    assert len(first) == MAX_CORE_REFERENCES == 64
    assert first[0] == 0 and first[-1] == len(ids) - 1


def test_ambiguous_noise_and_invalid_thresholds_are_rejected():
    vectors = []
    for direction, spread_axis in ((0, 2), (1, 3)):
        center = np.eye(4, dtype=np.float32)[direction]
        rows = np.tile(center, (6, 1))
        rows[:, spread_axis] = np.linspace(-0.02, 0.02, 6)
        vectors.extend(rows)
    vectors.append(np.array([1, 1, 0, 0], dtype=np.float32) / np.sqrt(2))
    matrix = np.asarray(vectors, dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)

    result = layout_embeddings(np.arange(1, len(matrix) + 1), matrix,
                               assignment_threshold=0.70, assignment_margin=0.03)
    assert result["outliers"] == [13]
    assert result["assigned_count"] == 0
    for invalid in (-0.01, 1.01):
        try:
            layout_embeddings(np.arange(1, len(matrix) + 1), matrix,
                              assignment_threshold=invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid assignment threshold was accepted.")


def test_existing_island_centers_stay_stable_when_a_new_group_is_added():
    ids, matrix = synthetic_groups()
    previous = layout_embeddings(ids, matrix)
    new_group = np.eye(8, dtype=np.float32)[5] + np.random.default_rng(9).normal(0, 0.01, (4, 8))
    new_group = new_group.astype(np.float32)
    new_group /= np.linalg.norm(new_group, axis=1, keepdims=True)
    expanded = layout_embeddings(np.r_[ids, np.arange(21, 25)], np.vstack([matrix, new_group]),
                                 previous_clusters=previous["clusters"])
    old_centers = {c["id"]: (c["x"], c["y"]) for c in previous["clusters"]}
    new_centers = {c["id"]: (c["x"], c["y"]) for c in expanded["clusters"]}

    assert len(expanded["clusters"]) == 4
    for cluster_id, center in old_centers.items():
        assert new_centers[cluster_id] == center
    for i, left in enumerate(expanded["clusters"]):
        for right in expanded["clusters"][i + 1:]:
            assert np.hypot(left["x"] - right["x"], left["y"] - right["y"]) >= left["radius"] + right["radius"]


def test_embedding_fingerprint_changes_with_model_version_or_vectors():
    ids, matrix = synthetic_groups()
    original = embedding_fingerprint("model", "1", ids, matrix)
    stricter = embedding_fingerprint("model", "1", ids, matrix, 0.95)
    dbscan_only = embedding_fingerprint("model", "1", ids, matrix, None)
    adaptive = embedding_fingerprint("model", "1", ids, matrix,
                                     assignment_mode="adaptive")
    changed = matrix.copy()
    changed[0, 0] += 0.1

    assert embedding_fingerprint("model", "1", ids, changed) != original
    assert embedding_fingerprint("model", "2", ids, matrix) != original
    assert stricter != original and dbscan_only != original and adaptive != original
    assert DEFAULT_ASSIGNMENT_THRESHOLD == 0.92


def test_existing_cluster_point_cache_gets_default_core_marker(tmp_path):
    database_path = tmp_path / "legacy.sqlite"
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """CREATE TABLE cluster_points (
                model_id TEXT NOT NULL, image_id INTEGER NOT NULL, cluster_id TEXT,
                x REAL, y REAL, PRIMARY KEY (model_id, image_id))"""
        )
        connection.execute(
            "INSERT INTO cluster_points(model_id, image_id, cluster_id, x, y) "
            "VALUES ('model', 1, 'cluster-1', 0, 0)"
        )
        connection.execute(
            """CREATE TABLE cluster_layouts (
                model_id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL,
                clusters_json TEXT NOT NULL, computed_at TEXT NOT NULL)"""
        )
        connection.execute(
            "INSERT INTO cluster_layouts VALUES ('model', 'fingerprint', '[]', 'now')"
        )

    database = Database(database_path)
    try:
        point = database.conn().execute(
            "SELECT assigned FROM cluster_points WHERE model_id='model' AND image_id=1"
        ).fetchone()
        assert point["assigned"] == 0
        diagnostics = database.conn().execute(
            "SELECT diagnostics_json FROM cluster_layouts WHERE model_id='model'"
        ).fetchone()
        assert diagnostics["diagnostics_json"] == "{}"
        columns = {row["name"] for row in database.conn().execute(
            "PRAGMA table_info(cluster_layouts)"
        )}
        assert "diagnostics_json" in columns
    finally:
        database.close()
