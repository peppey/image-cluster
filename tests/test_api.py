import json
import os
import threading
from pathlib import Path

import pytest
import numpy as np
from fastapi.testclient import TestClient

from conftest import make_image
from visual_atlas.api import create_app
from visual_atlas.auth import hash_password
from visual_atlas.config import ConfigStore
from visual_atlas.sync import scan_source


@pytest.fixture
def client(ctx):
    return TestClient(create_app(ctx))


def test_legacy_cluster_settings_keep_their_existing_mode(tmp_path):
    config_path = tmp_path / "config"
    config_path.mkdir()
    (config_path / "config.json").write_text(
        json.dumps({"cluster_assignment_threshold": 0.87}), encoding="utf-8")
    assert ConfigStore(config_path).config.cluster_assignment_mode == "manual"

    (config_path / "config.json").write_text(
        json.dumps({"cluster_assignment_threshold": None}), encoding="utf-8")
    assert ConfigStore(config_path).config.cluster_assignment_mode == "dbscan"


def test_api_flow(client, ctx, photos):
    make_image(photos / "a.jpg", exif_date="2018:05:05 12:00:00")
    assert client.get("/api/state").json()["configured"] is True
    sid = client.post("/api/sources", json={"path": str(photos)}).json()["id"]
    assert client.post("/api/sync", json={}).status_code == 200
    ctx.s.sync.wait(30)
    st = client.get("/api/sync/status").json()
    assert st["state"] == "completed" and st["stats"]["new"] == 1
    items = client.get("/api/images?year=2018").json()
    assert items["total"] == 1
    iid = items["items"][0]["id"]
    assert client.get(f"/api/images/{iid}/thumbnail").headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/images/{iid}/preview").status_code == 200
    assert client.get("/api/dashboard").json()["counts"]["available"] == 1
    assert client.get("/api/sources").json()[0]["image_count"] == 1
    assert client.delete(f"/api/sources/{sid}").status_code == 200
    assert (photos / "a.jpg").exists()


def test_images_sort_server_side_with_filters_and_pagination(client, ctx, photos):
    make_image(photos / "early.jpg", exif_date="2010:01:01 00:00:00")
    fallback = make_image(photos / "fallback.jpg")
    os.utime(fallback, (1420070400, 1420070400))
    pair_a = make_image(photos / "one" / "Pair.jpg", exif_date="2020:01:01 00:00:00")
    pair_b = make_image(photos / "two" / "pair.JPG", exif_date="2020:01:01 00:00:00")
    make_image(photos / "unicode-one" / "Äpfel.jpg", exif_date="2020:01:01 00:00:00")
    make_image(photos / "unicode-two" / "äPFEL.jpg", exif_date="2020:01:01 00:00:00")
    ctx.add_source(str(photos))
    ctx.s.sync.start()
    ctx.s.sync.wait(30)

    early_id = next(row["id"] for row in ctx.s.repo.query_images(limit=20)[0]
                    if row["filename"] == "early.jpg")
    fallback_id = next(row["id"] for row in ctx.s.repo.query_images(limit=20)[0]
                       if row["filename"] == "fallback.jpg")
    pair_ids = sorted(
        row["id"] for row in ctx.s.repo.query_images(limit=20)[0]
        if row["filename"].lower() == "pair.jpg"
    )
    unicode_ids = sorted(
        row["id"] for row in ctx.s.repo.query_images(limit=20)[0]
        if row["filename"].casefold() == "äpfel.jpg"
    )
    assert pair_a.exists() and pair_b.exists()

    ascending = client.get("/api/images?sort=date_asc&limit=2").json()
    assert [item["id"] for item in ascending["items"]] == [early_id, fallback_id]
    assert ascending["items"][1]["creation_at"].startswith("2015-01-01")
    assert client.get("/api/images?sort=date_asc&offset=2&limit=2").json()["items"][0]["id"] == pair_ids[0]
    descending = client.get("/api/images?sort=date_desc&limit=2").json()["items"]
    assert [item["id"] for item in descending] == pair_ids
    assert [item["id"] for item in client.get("/api/images?sort=added_asc&q=pair").json()["items"]] == pair_ids
    assert [item["id"] for item in client.get(
        "/api/images?sort=added_desc&year=2020&q=pair").json()["items"]] == pair_ids
    assert [item["id"] for item in client.get("/api/images?sort=date_asc&q=pfel").json()["items"]] == unicode_ids
    filtered_page = client.get("/api/images?sort=date_asc&year=2020&q=pair&offset=1&limit=1").json()
    assert filtered_page["total"] == 2 and filtered_page["items"][0]["id"] == pair_ids[1]
    assert client.get("/api/images?sort=invalid").status_code == 422


def test_sync_all_api_reports_progress_and_only_one_job_runs(client, ctx, photos, monkeypatch):
    make_image(photos / "a.jpg")
    ctx.add_source(str(photos))
    entered, release = threading.Event(), threading.Event()
    def blocked_scan(root, should_stop):
        entered.set()
        release.wait(5)
        return scan_source(root, should_stop)

    monkeypatch.setattr("visual_atlas.sync.scan_source", blocked_scan)
    started = client.post("/api/sync", json={})
    assert started.status_code == 200
    assert started.json()["source_total"] == 1
    assert entered.wait(5)
    assert client.post("/api/sync", json={}).status_code == 409
    release.set()
    ctx.s.sync.wait(30)
    assert ctx.s.sync.job.state == "completed"


def test_errors_are_readable_json(client):
    r = client.post("/api/sources", json={"path": "/gibt/es/nicht"})
    assert r.status_code == 400 and "nicht erreichbar" in r.json()["error"]["message"]
    assert client.get("/api/images/999").status_code == 404


def test_color_fallback_is_not_reported_as_semantic_clustering(client, ctx):
    ctx.config.model = "builtin-color"
    result = client.get("/api/clusters").json()
    assert result["semantic"] is False
    assert result["metaclusters"] == []
    assert "keine semantische Clusterung" in result["reason"]


def test_foreign_origin_and_host_rejected(client):
    assert client.post("/api/sync/cancel", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/state", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/state", headers={"Host": "evil.example"}).status_code == 403


def test_semantic_clusters_are_cached_invalidated_and_year_filterable(client, ctx, photos):
    for i in range(20):
        make_image(photos / f"{i:02}.jpg", color=(i * 11 % 255, i * 23 % 255, i * 37 % 255))
    source_id = ctx.add_source(str(photos))
    ctx.s.sync.start([source_id])
    ctx.s.sync.wait(30)
    ids = np.array([row["id"] for row in ctx.s.repo.query_images(limit=50)[0]], dtype=np.int64)

    rng = np.random.default_rng(31)
    vectors = []
    for direction in range(3):
        center = np.eye(8, dtype=np.float32)[direction]
        vectors.extend(center + rng.normal(0, 0.02, (6, 8)).astype(np.float32))
    vectors.extend(np.eye(8, dtype=np.float32)[3:5])
    vectors = np.asarray(vectors, dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    model_id = "open_clip:test:fixture"
    ctx.config.model = model_id
    ctx.s.repo.upsert_model(model_id, "Fixture CLIP", "test-v1", "open_clip", 8)
    assert ctx.s.db.conn().execute("SELECT id FROM models WHERE id=?", (model_id,)).fetchone()
    assert len(ids) == ctx.s.db.conn().execute(
        "SELECT COUNT(*) FROM images WHERE id IN (%s)" % ",".join("?" * len(ids)), ids.tolist()
    ).fetchone()[0]
    ctx.s.repo.store_embeddings(model_id, ids.tolist(), vectors)

    first = client.get("/api/clusters")
    assert first.status_code == 200
    data = first.json()
    assert data["semantic"] is True and len(data["clusters"]) == 3
    assert all("member_ids" not in cluster for cluster in data["clusters"])
    theme_children = [child for theme in data["metaclusters"] for child in theme["children"]]
    assert len(theme_children) == data["cluster_total"]
    assert len({child["id"] for child in theme_children}) == len(theme_children)
    assert sum(theme["count"] for theme in data["metaclusters"]) == (
        data["core_count"] + data["assigned_count"])
    assert data["outlier_count"] == 2
    assert data["assignment_mode"] == "adaptive"
    assert all(cluster["name"].startswith("Cluster ") for cluster in data["clusters"])
    assert data["core_count"] == 18 and data["assigned_count"] == 0
    assert data["initial_outlier_count"] == data["outlier_count"] == 2
    assert "diagnostics" not in data
    diagnostic_data = client.get("/api/clusters?diagnostics=true").json()
    assert all("member_ids" not in cluster for cluster in diagnostic_data["clusters"])
    assert diagnostic_data["diagnostics"]["cluster_count"] == 3
    assert diagnostic_data["diagnostics"]["initial_outlier_count"] == 2
    assert diagnostic_data["computed_at"] == data["computed_at"]
    assert set(diagnostic_data["diagnostics"]["rejections"]) == {
        "threshold", "margin", "no_candidates",
    }
    assert data["clusters"][0]["map_points"]
    assert all(theme["preview"]["map_points"] for theme in data["metaclusters"])
    assert all(len(theme["preview"]["map_points"]) <= 24 for theme in data["metaclusters"])
    first_page = client.get("/api/clusters?limit=2").json()
    second_page = client.get("/api/clusters?limit=2&offset=2").json()
    assert first_page["cluster_total"] == 3 and first_page["next_offset"] == 2
    assert len(first_page["clusters"]) == 2 and len(second_page["clusters"]) == 1
    original_fingerprint = ctx.s.db.conn().execute(
        "SELECT fingerprint FROM cluster_layouts WHERE model_id=?", (model_id,)
    ).fetchone()["fingerprint"]
    assert client.get("/api/clusters?unknown_year=true").json()["clusters"][0]["count"] > 0
    filtered_data = client.get("/api/clusters?unknown_year=true").json()
    assert all("member_ids" not in cluster for cluster in filtered_data["clusters"])
    cluster_id = data["clusters"][0]["id"]
    assert client.get(f"/api/clusters/{cluster_id}/images?limit=3").json()["total"] == 6

    changed = vectors.copy()
    changed[0] = np.eye(8, dtype=np.float32)[7]
    ctx.s.repo.store_embeddings(model_id, [int(ids[0])], changed[:1])
    assert client.get("/api/clusters").status_code == 200
    current_fingerprint = ctx.s.db.conn().execute(
        "SELECT fingerprint FROM cluster_layouts WHERE model_id=?", (model_id,)
    ).fetchone()["fingerprint"]
    assert current_fingerprint != original_fingerprint
    assert client.post("/api/clusters/recalculate").status_code == 200

    original_fingerprint = current_fingerprint
    assert client.post("/api/clusters/recalculate", json={
        "assignment_mode": "manual", "assignment_threshold": 0.75,
    }).status_code == 200
    assert ctx.config.cluster_assignment_threshold == 0.75
    assert client.get("/api/clusters").json()["assignment_threshold"] == 0.75
    low_threshold_fingerprint = ctx.s.db.conn().execute(
        "SELECT fingerprint FROM cluster_layouts WHERE model_id=?", (model_id,)
    ).fetchone()["fingerprint"]
    assert low_threshold_fingerprint != original_fingerprint

    assert client.post("/api/clusters/recalculate",
                       json={"assignment_threshold": 0.88}).status_code == 200
    assert ctx.config.cluster_assignment_threshold == 0.88
    assert client.get("/api/clusters").json()["assignment_threshold"] == 0.88
    stricter_fingerprint = ctx.s.db.conn().execute(
        "SELECT fingerprint FROM cluster_layouts WHERE model_id=?", (model_id,)
    ).fetchone()["fingerprint"]
    assert stricter_fingerprint != original_fingerprint
    assert client.post("/api/clusters/recalculate",
                       json={"assignment_threshold": None}).status_code == 200
    assert client.get("/api/clusters").json()["assignment_threshold"] is None
    assert client.get("/api/clusters").json()["assignment_mode"] == "dbscan"
    assert ctx.config.cluster_assignment_threshold is None
    assert client.post("/api/clusters/recalculate",
                       json={"assignment_threshold": 0.79}).status_code == 200
    assert client.get("/api/clusters").json()["assignment_threshold"] == 0.79
    assert client.post("/api/clusters/recalculate",
                       json={"assignment_mode": "adaptive"}).status_code == 200
    adaptive_settings = client.get("/api/clusters").json()
    assert adaptive_settings["assignment_mode"] == "adaptive"
    assert adaptive_settings["manual_assignment_threshold"] == 0.79
    assert ctx.config.cluster_assignment_threshold == 0.79
    assert client.post("/api/clusters/recalculate",
                       json={"assignment_threshold": 0.49}).status_code == 422
    assert client.post("/api/clusters/recalculate",
                       json={"assignment_threshold": 0.99}).status_code == 422
    ctx.config.lan_password_hash = hash_password("correct horse battery")
    remote = TestClient(create_app(ctx, lan_enabled=True, allowed_hosts=["atlas.home:8765"]),
                        base_url="https://atlas.home:8765")
    headers = {"Origin": "https://atlas.home:8765"}
    assert remote.post("/api/login", json={"password": "correct horse battery"},
                       headers=headers).status_code == 200
    remote_data = remote.get("/api/clusters?diagnostics=true").json()
    assert "diagnostics" not in remote_data


def test_api_metaclusters_keep_leaf_memberships_and_filtered_counts_stable(
        client, ctx, photos, monkeypatch):
    from visual_atlas.semantic_labels import LABEL_VERSION, VOCABULARY_VERSION

    for index in range(6):
        year = 2020 if index < 3 else 2021
        make_image(photos / f"{index}.jpg", exif_date=f"{year}:05:05 12:00:00")
    source_id = ctx.add_source(str(photos))
    ctx.s.sync.start([source_id])
    ctx.s.sync.wait(30)
    ids = [int(row["id"]) for year in (2020, 2021)
           for row in ctx.s.repo.query_images(year=year, limit=10)[0]]
    model_id = "open_clip:test:metaclusters"
    ctx.config.model = model_id
    ctx.s.repo.upsert_model(model_id, "Fixture CLIP", "test-v1", "open_clip", 2)
    ctx.s.repo.store_embeddings(model_id, ids, np.tile([1.0, 0.0], (6, 1)))

    def layout(*args, **kwargs):
        groups = [
            {"id": "leaf-a", "x": 0.0, "y": 0.0, "radius": 0.5,
             "count": 3, "core_count": 3, "assigned_count": 0,
             "representatives": ids[:3], "member_ids": ids[:3]},
            {"id": "leaf-b", "x": 1.0, "y": 0.0, "radius": 0.5,
             "count": 3, "core_count": 3, "assigned_count": 0,
             "representatives": ids[3:], "member_ids": ids[3:]},
        ]
        points = {
            image_id: (group["id"], float(index), 0.0, False)
            for group in groups
            for index, image_id in enumerate(group["member_ids"])
        }
        return {"clusters": groups, "points": points, "diagnostics": {}}

    def label(groups, *args, **kwargs):
        for group in groups:
            group.update(name="Essen", label_status="automatic",
                         label_version=f"{LABEL_VERSION}:{VOCABULARY_VERSION}")
        return True

    monkeypatch.setattr("visual_atlas.api.layout_embeddings", layout)
    monkeypatch.setattr("visual_atlas.api.label_clusters", label)

    all_data = client.get("/api/clusters").json()
    assert all_data["cluster_total"] == 2
    assert len(all_data["metaclusters"]) == 1
    theme = all_data["metaclusters"][0]
    assert theme["count"] == 6 and theme["cluster_count"] == 2
    assert {child["id"] for child in theme["children"]} == {"leaf-a", "leaf-b"}
    assert client.get("/api/clusters/leaf-a/images").json()["total"] == 3
    assert client.get("/api/clusters/leaf-b/images").json()["total"] == 3

    filtered = client.get("/api/clusters?year=2020").json()
    filtered_theme = filtered["metaclusters"][0]
    assert filtered_theme["id"] == theme["id"]
    assert filtered_theme["count"] == 3 and filtered_theme["cluster_count"] == 1
    assert filtered_theme["layout_x"] == theme["layout_x"]
    assert filtered_theme["layout_y"] == theme["layout_y"]
    assert 1.8 <= filtered_theme["layout_radius"] < theme["layout_radius"]
    assert [child["id"] for child in filtered_theme["children"]] == ["leaf-a"]
    assert all(child["representative"] is None for child in filtered_theme["children"])

    child_page = client.get(
        f"/api/clusters?metacluster_id={theme['id']}&limit=1").json()
    assert child_page["metaclusters"] == []
    assert child_page["cluster_total"] == 2
    assert len(child_page["clusters"]) == 1
    assert child_page["clusters"][0]["id"] in {"leaf-a", "leaf-b"}
    assert child_page["clusters"][0]["map_points"]
    assert "member_ids" not in child_page["clusters"][0]
    assert child_page["core_count"] == all_data["core_count"]
    assert client.get("/api/clusters?metacluster_id=not-a-theme").status_code == 404
    filtered_child_page = client.get(
        f"/api/clusters?metacluster_id={theme['id']}&year=2020").json()
    assert filtered_child_page["metaclusters"] == []
    assert filtered_child_page["cluster_total"] == 1
    assert filtered_child_page["clusters"][0]["id"] == "leaf-a"
    assert "member_ids" not in filtered_child_page["clusters"][0]
    assert filtered_child_page["core_count"] == filtered["core_count"]


def test_api_real_density_layout_groups_related_leaves_at_parent_level(
        client, ctx, photos, monkeypatch):
    from visual_atlas.semantic_labels import LABEL_VERSION, VOCABULARY_VERSION

    for index in range(6):
        year = 2020 if index < 3 else 2021
        make_image(photos / f"theme-{index}.jpg", exif_date=f"{year}:05:05 12:00:00")
    source_id = ctx.add_source(str(photos))
    ctx.s.sync.start([source_id])
    ctx.s.sync.wait(30)
    ids = [int(row["id"]) for year in (2020, 2021)
           for row in ctx.s.repo.query_images(year=year, limit=10)[0]]
    model_id = "open_clip:test:real-hierarchy"
    ctx.config.model = model_id
    ctx.s.repo.upsert_model(model_id, "Fixture CLIP", "test-v1", "open_clip", 2)
    vectors = np.array([[1.0, 0.0]] * 3 +
                       [[0.66, np.sqrt(1 - 0.66 ** 2)]] * 3, dtype=np.float32)
    ctx.s.repo.store_embeddings(model_id, ids, vectors)

    # Real clustering and centroid computation; only the expensive model-based
    # zero-shot labeler is replaced with deterministic synthetic labels.
    def label(groups, *args, **kwargs):
        assert len(groups) == 2
        for group in groups:
            group.update(name="Essen" if ids[0] in group["member_ids"] else "Kuchen und Backen",
                         label_status="automatic",
                         label_version=f"{LABEL_VERSION}:{VOCABULARY_VERSION}")
        return True

    monkeypatch.setattr("visual_atlas.api.label_clusters", label)
    result = client.get("/api/clusters?limit=1").json()
    assert result["cluster_total"] == 2
    assert len(result["metaclusters"]) == 1
    theme = result["metaclusters"][0]
    assert theme["name"] == "Essen und Trinken"
    assert theme["cluster_count"] == 2 and theme["count"] == 6
    page = client.get(f"/api/clusters?metacluster_id={theme['id']}").json()
    assert page["cluster_total"] == 2
    assert all(len(cluster["map_points"]) == 3 for cluster in page["clusters"])
    filtered = client.get("/api/clusters?year=2020").json()["metaclusters"][0]
    assert filtered["id"] == theme["id"]
    assert filtered["cluster_count"] == 1 and filtered["count"] == 3
    assert result["label_summary"]["automatic"] == 2

    # Simulate a label upgrade on an existing layout. It must not recluster
    # or change any underlying coordinates, assignments or timestamps.
    cached = ctx.s.repo.get_latest_cluster_layout(model_id)
    clusters = json.loads(cached["clusters_json"])
    for group in clusters:
        group["label_version"] = "old"
        group["name"] = "Cluster ALT"
    ctx.s.repo.update_cluster_labels(model_id, cached["fingerprint"], clusters)

    def unexpected_layout(*args, **kwargs):
        raise AssertionError("label refresh must not recompute the layout")

    monkeypatch.setattr("visual_atlas.api.layout_embeddings", unexpected_layout)
    refreshed = client.get("/api/clusters").json()
    assert refreshed["metaclusters"][0]["id"] == theme["id"]
    assert refreshed["label_summary"]["automatic"] == 2
    assert refreshed["computed_at"] == result["computed_at"]
    def geometry(payload):
        return {leaf["id"]: (leaf["x"], leaf["y"], leaf["radius"], leaf["map_points"])
                for leaf in payload["clusters"]}
    assert geometry(refreshed) == geometry(page)

    # A missing optional encoder must not destroy the image layout or error
    # on the request. A neutral label is the correct explicit fallback.
    from visual_atlas.semantic_labels import label_clusters as real_labeler
    monkeypatch.setattr("visual_atlas.api.label_clusters", real_labeler)
    def unavailable_factory():
        raise AssertionError("Opening the map must not invoke the sync model loader")
    monkeypatch.setattr(ctx.s.sync, "embedder_factory", unavailable_factory)
    def unavailable_offline(self):
        raise RuntimeError("local encoder missing")
    monkeypatch.setattr("visual_atlas.embeddings.openclip.OpenClipEmbedder.load_offline", unavailable_offline)
    renewed = ctx.s.repo.get_latest_cluster_layout(model_id)
    stale = json.loads(renewed["clusters_json"])
    for group in stale:
        group["label_version"] = "old"
    ctx.s.repo.update_cluster_labels(model_id, renewed["fingerprint"], stale)
    fallback = client.get("/api/clusters").json()
    assert fallback["label_summary"]["unavailable"] == 2
    assert geometry(fallback) == geometry(page)
    assert fallback["computed_at"] == result["computed_at"]


def test_cluster_geometry_paginates_beyond_500_and_can_be_loaded_by_theme(
        client, ctx, monkeypatch):
    model_id = "open_clip:test:large-layout"
    ctx.config.model = model_id
    ctx.s.repo.upsert_model(model_id, "Fixture CLIP", "test-v1", "open_clip", 2)
    cluster_count = 501
    clusters = [
        {"id": f"leaf-{index:03}", "name": f"Cluster {index}",
         "x": float(index), "y": 0.0, "radius": 0.5, "representatives": []}
        for index in range(cluster_count)
    ]
    monkeypatch.setattr(
        ctx.s.repo, "load_matrix",
        lambda requested_model: (np.array([1], dtype=np.int64), np.ones((1, 2), dtype=np.float32)))
    monkeypatch.setattr(
        "visual_atlas.api.layout_embeddings",
        lambda *args, **kwargs: {"clusters": clusters, "points": {}, "diagnostics": {}})

    def label(groups, *args, **kwargs):
        for group in groups:
            group["label_status"] = "unavailable"
        return True

    monkeypatch.setattr("visual_atlas.api.label_clusters", label)

    def image_counts(*args, **kwargs):
        counts = {cluster["id"]: 1 for cluster in clusters}
        if kwargs.get("year_from") == 2020 or kwargs.get("unknown_year") is True:
            counts.pop("leaf-000", None)
        return counts

    monkeypatch.setattr(ctx.s.repo, "cluster_image_counts", image_counts)
    monkeypatch.setattr(ctx.s.repo, "cluster_assignment_counts", lambda *args, **kwargs: {})
    monkeypatch.setattr(ctx.s.repo, "cluster_core_members", lambda *args, **kwargs: [])
    monkeypatch.setattr(ctx.s.repo, "cluster_preview_points", lambda *args, **kwargs: {})
    monkeypatch.setattr(ctx.s.repo, "count_cluster_outliers", lambda *args, **kwargs: 0)
    monkeypatch.setattr(ctx.s.repo, "cluster_outliers", lambda *args, **kwargs: [])

    first = client.get("/api/clusters?limit=500").json()
    last = client.get("/api/clusters?limit=500&offset=500").json()
    assert first["cluster_total"] == cluster_count
    assert first["next_offset"] == 500 and len(first["clusters"]) == 500
    assert last["next_offset"] is None and len(last["clusters"]) == 1
    assert len(first["metaclusters"]) == cluster_count
    assert [theme["layout_index"] for theme in first["metaclusters"]] == list(range(cluster_count))
    assert all(theme["layout_total"] == cluster_count for theme in first["metaclusters"])

    filtered = client.get("/api/clusters?year=2020").json()
    assert len(filtered["metaclusters"]) == cluster_count - 1
    assert filtered["metaclusters"][0]["layout_index"] == 1
    assert filtered["metaclusters"][0]["layout_total"] == cluster_count
    assert (filtered["metaclusters"][0]["layout_x"], filtered["metaclusters"][0]["layout_y"]) == (
        first["metaclusters"][1]["layout_x"], first["metaclusters"][1]["layout_y"])
    assert len({round(theme["layout_y"], 4) for theme in first["metaclusters"]}) > 5
    unknown = client.get("/api/clusters?unknown_year=true").json()
    assert unknown["metaclusters"][0]["layout_index"] == 1
    assert unknown["metaclusters"][0]["layout_total"] == cluster_count

    theme_id = next(
        theme["id"] for theme in first["metaclusters"]
        if theme["children"][0]["id"] == "leaf-500")
    child = client.get(f"/api/clusters?metacluster_id={theme_id}&limit=1").json()
    assert child["cluster_total"] == 1
    assert child["core_count"] == cluster_count
    assert child["metaclusters"] == []
    assert len(child["clusters"]) == 1
    assert "member_ids" not in child["clusters"][0]
    assert child["clusters"][0]["id"] == "leaf-500"
    assert child["clusters"][0]["x"] == 500.0


def test_manual_slider_exposes_expanded_range_and_three_modes():
    app_js = Path(__file__).parents[1] / "src" / "visual_atlas" / "static" / "app.js"
    source = app_js.read_text(encoding="utf-8")
    assert 'min="0.50" max="0.98"' in source
    assert 'value="adaptive"' in source and 'value="manual"' in source
    assert 'value="dbscan"' in source


def test_photo_dashboard_is_default_without_bypassing_onboarding_or_direct_navigation():
    app_js = Path(__file__).parents[1] / "src" / "visual_atlas" / "static" / "app.js"
    source = app_js.read_text(encoding="utf-8")
    assert 'if (!state?.configured) { $("#nav").hidden = true; return views.setup(el); }' in source
    assert 'let name = (location.hash.slice(1) in views) ? location.hash.slice(1) : "dashboard";' in source
    assert 'location.hash = "#clusters"; name = "clusters";' in source


def test_lan_mode_requires_https_session_and_keeps_admin_local(ctx, photos):
    make_image(photos / "private.jpg")
    source_id = ctx.add_source(str(photos))
    ctx.s.sync.start([source_id])
    ctx.s.sync.wait(30)
    ctx.config.lan_password_hash = hash_password("correct horse battery")
    app = create_app(ctx, lan_enabled=True, allowed_hosts=["atlas.home:8765"])
    remote = TestClient(app, base_url="https://atlas.home:8765")
    headers = {"Origin": "https://atlas.home:8765"}

    assert remote.get("/api/state").status_code == 401
    assert remote.get("/api/images/1/thumbnail").status_code == 401
    assert remote.get("/api/state", headers={"Host": "evil.home"}).status_code == 403
    assert remote.get("/api/settings", headers=headers).status_code == 403
    assert TestClient(app, base_url="http://atlas.home:8765").get("/api/state").status_code == 403
    assert remote.post("/api/login", json={"password": "correct horse battery"},
                       headers={"Origin": "https://evil.home"}).status_code == 403
    login_response = remote.post("/api/login", json={"password": "correct horse battery"},
                                 headers=headers)
    assert login_response.status_code == 200
    assert "secure" in login_response.headers["set-cookie"].lower()
    assert "httponly" in login_response.headers["set-cookie"].lower()
    assert "samesite=strict" in login_response.headers["set-cookie"].lower()
    cookie = remote.cookies.get("visual_atlas_session")
    assert cookie and remote.cookies.get("visual_atlas_session")
    assert remote.get("/api/state").json()["storage_path"] is None
    image = remote.get("/api/images").json()["items"][0]
    assert "path" not in image
    assert "creation_at" not in image
    detail = remote.get(f"/api/images/{image['id']}").json()
    assert "path" not in detail and "sha256" not in detail
    assert remote.get("/api/sources").status_code == 403
    assert remote.get("/api/sync/status").status_code == 403
    assert remote.post("/api/settings", json={}, headers=headers).status_code == 403
    assert remote.post("/api/clusters/recalculate", headers=headers).status_code == 403
    assert remote.post("/api/sync", json={}, headers=headers).status_code == 403
    assert remote.get("/api/dashboard").status_code == 200
    remote_clusters = remote.get("/api/clusters?diagnostics=true").json()
    assert "diagnostics" not in remote_clusters
    assert remote.post("/api/logout").status_code == 403


def test_lan_login_rate_limit(ctx):
    ctx.config.lan_password_hash = hash_password("correct horse battery")
    remote = TestClient(create_app(ctx, lan_enabled=True, allowed_hosts=["atlas.home:8765"]),
                        base_url="https://atlas.home:8765")
    headers = {"Origin": "https://atlas.home:8765"}
    for _ in range(5):
        assert remote.post("/api/login", json={"password": "incorrect"}, headers=headers).status_code == 401
    assert remote.post("/api/login", json={"password": "incorrect"}, headers=headers).status_code == 429
