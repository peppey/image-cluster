from __future__ import annotations

import hashlib
import json
import sqlite3
import threading

import numpy as np
import pytest
from fastapi.testclient import TestClient
from fastapi.responses import JSONResponse, RedirectResponse

from conftest import make_image
from visual_atlas.api import create_app
from visual_atlas.app import AppContext
from visual_atlas.auth import hash_password
from visual_atlas.config import ConfigStore
from visual_atlas.embeddings.base import ImageEmbedder, ModelInfo
from visual_atlas.faces import Detection


class SyntheticBackend:
    model_hash = "synthetic-v1"

    def __init__(self, *args):
        pass

    def analyze(self, image):
        return [Detection((1, 2, 8, 9), 0.99, 0.9, np.array([1.0, 0.0]))]


@pytest.fixture
def face_client(ctx, tmp_path, monkeypatch):
    monkeypatch.setattr("visual_atlas.faces.YuNetSFace", SyntheticBackend)
    monkeypatch.setattr("visual_atlas.faces._check_model_type", lambda *_: None)
    ctx.s.root.chmod(0o700)
    (ctx.s.root / "models").chmod(0o755)
    from visual_atlas.faces import import_face_model, register_face_model
    for kind in ("yunet", "sface"):
        source = tmp_path / f"{kind}.onnx"
        data = kind.encode()
        source.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        imported = import_face_model(source, ctx.s.root, kind, digest)
        register_face_model(ctx.s.root, imported, kind, digest)
        setattr(ctx.config, f"face_{kind}_path", str(imported))
    client = TestClient(create_app(ctx))
    result = client.put("/api/faces/settings", json={
        "enabled": True, "yunet_path": ctx.config.face_yunet_path,
        "sface_path": ctx.config.face_sface_path,
    })
    assert result.status_code == 200, result.text
    return client


def test_scan_review_filter_delete_and_restart(face_client, ctx, photos, tmp_path):
    make_image(photos / "one.jpg")
    make_image(photos / "two.jpg", color=(10, 90, 90))
    ctx.add_source(str(photos))
    assert face_client.post("/api/sync", json={}).status_code == 200
    ctx.s.sync.wait(30)
    assert ctx.s.sync.job.state == "completed"
    page = face_client.get("/api/faces/images?limit=1").json()
    assert page["total"] == 2 and len(page["items"]) == 1
    assert face_client.get("/api/faces/images?limit=1&offset=1").json()["total"] == 2
    images = face_client.get("/api/images").json()["items"]
    first, second = [item["id"] for item in images]
    face = face_client.get(f"/api/images/{first}/faces").json()["faces"][0]
    assert set(face) == {"id", "image_id", "box", "confidence", "quality",
                         "uncertainty", "state", "person_id"}
    assert face["box"] == [1, 2, 8, 9]
    person = face_client.post("/api/people", json={"name": "  A  "}).json()
    other = face_client.post("/api/people", json={"name": "B"}).json()
    assert person["name"] == "A"
    assert face_client.put(f"/api/faces/{face['id']}/assignment",
                           json={"person_id": person["id"]}).json() == {"ok": True}
    params = [("person_id", person["id"]), ("person_id", other["id"])]
    assert face_client.get("/api/images", params=params + [("person_mode", "and")]).json()["total"] == 0
    assert face_client.get("/api/images", params=params + [("person_mode", "or")]).json()["total"] == 1
    assert face_client.get("/api/images", params={"person_id": person["id"], "q": "none"}).json()["total"] == 0
    assert face_client.get("/api/images", params=[("person_id", "a")] * 101).status_code == 400
    assert face_client.post(f"/api/faces/{face['id']}/unknown").status_code == 200
    assert face_client.get("/api/images", params={"person_id": person["id"]}).json()["total"] == 0
    assert face_client.put(f"/api/faces/{face['id']}/assignment",
                           json={"person_id": person["id"]}).status_code == 200
    assert face_client.post(f"/api/people/{person['id']}/merge",
                            json={"target_id": other["id"]}).status_code == 200
    assert face_client.get("/api/images", params={"person_id": other["id"]}).json()["total"] == 1
    assert face_client.patch(f"/api/people/{other['id']}", json={"name": "C"}).status_code == 200
    assert face_client.get(f"/api/people/{other['id']}/faces").json()["faces"][0]["id"] == face["id"]

    ctx.close()
    restarted = AppContext(ConfigStore(tmp_path / "cfg"))
    try:
        client = TestClient(create_app(restarted))
        assert client.get("/api/images", params={"person_id": other["id"]}).json()["total"] == 1
        assert client.get("/api/people").status_code == 200
        assert client.get("/api/images", params={"person_id": other["id"]}).json()["total"] == 1
        assert client.delete("/api/faces/index").json() == {"ok": True, "enabled": False}
        assert client.get("/api/faces/settings").json()["enabled"] is False
        assert client.post("/api/sync", json={}).status_code == 200
        restarted.s.sync.wait(30)
        assert restarted.s.db.conn().execute("SELECT COUNT(*) FROM face_scans").fetchone()[0] == 0
        assert (photos / "one.jpg").exists() and (photos / "two.jpg").exists()
    finally:
        restarted.close()


def test_semantic_search_uses_only_confirmed_people_and_is_not_cached(
        face_client, ctx, photos):
    class TextModel(ImageEmbedder):
        @property
        def info(self):
            return ModelInfo("open_clip:fixture:test", "Fixture", "1", "open_clip", 2, True)

        def embed_images(self, images):
            raise AssertionError("Search must reuse stored image vectors")

        def embed_texts(self, texts):
            assert texts == ["Strand"]
            return np.array([[1.0, 0.0]], dtype=np.float32)

    make_image(photos / "strand.jpg")
    make_image(photos / "kuchen.jpg", color=(10, 90, 90))
    source = ctx.add_source(str(photos))
    assert face_client.post("/api/sync", json={"source_ids": [source]}).status_code == 200
    ctx.s.sync.wait(30)
    images = {item["filename"]: item["id"] for item in face_client.get("/api/images").json()["items"]}
    strand_face = face_client.get(f"/api/images/{images['strand.jpg']}/faces").json()["faces"][0]
    cake_face = face_client.get(f"/api/images/{images['kuchen.jpg']}/faces").json()["faces"][0]
    anna = face_client.post("/api/people", json={"name": "Anna"}).json()
    alex = face_client.post("/api/people", json={"name": "Alex"}).json()
    assert face_client.put(f"/api/faces/{strand_face['id']}/assignment",
                           json={"person_id": anna["id"]}).status_code == 200
    assert face_client.put(f"/api/faces/{cake_face['id']}/assignment",
                           json={"person_id": alex["id"]}).status_code == 200

    model_id = "open_clip:fixture:test"
    ctx.config.model = model_id
    ctx.s.repo.upsert_model(model_id, "Fixture", "1", "open_clip", 2)
    ctx.s.repo.store_embeddings(model_id, [images["strand.jpg"], images["kuchen.jpg"]],
                                 np.array([[1, 0], [0, 1]], dtype=np.float32))
    client = TestClient(create_app(ctx, text_embedder_loader=lambda *_: TextModel()))

    natural = client.get("/api/search", params={"q": "Strand mit Person Anna"})
    assert natural.status_code == 200
    assert natural.headers["cache-control"] == "no-store"
    assert [item["id"] for item in natural.json()["items"]] == [images["strand.jpg"]]
    assert natural.json()["items"][0]["score"] == pytest.approx(1.0)

    both = client.get("/api/search", params=[
        ("q", "Strand"), ("person_id", anna["id"]), ("person_id", alex["id"])])
    assert both.json()["total"] == 0
    either = client.get("/api/search", params=[
        ("q", "Strand"), ("person_id", anna["id"]), ("person_id", alex["id"]),
        ("person_mode", "or")])
    assert {item["id"] for item in either.json()["items"]} == set(images.values())

    face_client.post("/api/people", json={"name": "Anna"})
    ambiguous = client.get("/api/search", params={"q": "Strand mit Person Anna"}).json()
    assert ambiguous["status"] == "ambiguous" and ambiguous["items"] == []
    assert len(ambiguous["people"][0]["candidates"]) == 2
    assert client.get("/api/search", params={"q": "Strand mit Person Unknown"}).json()[
        "status"] == "unavailable"

    ctx.config.lan_password_hash = hash_password("correct horse battery")
    remote = TestClient(create_app(ctx, lan_enabled=True, allowed_hosts=["atlas.test"]),
                        base_url="https://atlas.test")
    headers = {"origin": "https://atlas.test"}
    assert remote.post("/api/login", json={"password": "correct horse battery"},
                       headers=headers).status_code == 200
    assert remote.get("/api/search?q=Strand&person_id=" + anna["id"]).status_code == 403
    blocked = remote.get("/api/search/?person_name=Anna")
    assert blocked.status_code == 403 and blocked.headers["cache-control"] == "no-store"


def test_disabled_does_not_load_models(ctx, monkeypatch):
    client = TestClient(create_app(ctx))
    def forbidden(*args):
        pytest.fail("Modelle dürfen nicht geladen werden")
    monkeypatch.setattr(ctx.s, "face_store", forbidden)
    assert client.get("/api/images?person_id=x").status_code == 409
    assert client.post("/api/clusters/recalculate", json={"person_weight": 0.5}).status_code == 409
    assert client.delete("/api/faces/index").status_code == 200


def test_missing_models_are_sanitized_and_lan_does_not_load(ctx, tmp_path, monkeypatch):
    ctx.s.root.chmod(0o700)
    ctx.config.face_enabled = True
    ctx.config.face_yunet_path = str(tmp_path / "secret-yunet")
    ctx.config.face_sface_path = str(tmp_path / "secret-sface")
    ctx.config.cluster_person_weight = 0.5
    class BrokenBackend:
        def __init__(self, *args):
            raise RuntimeError(f"Sensitive path {tmp_path}")
    monkeypatch.setattr("visual_atlas.faces.YuNetSFace", BrokenBackend)
    client = TestClient(create_app(ctx))
    for path in ("/api/images?person_id=x", "/api/clusters"):
        result = client.get(path)
        assert result.status_code == 400
        assert "Modelle" in result.json()["error"]["message"]
        assert str(tmp_path) not in result.text
    ctx.config.lan_password_hash = hash_password("correct horse battery")
    remote = TestClient(create_app(ctx, lan_enabled=True, allowed_hosts=["atlas.test"]),
                        base_url="https://atlas.test")
    assert remote.post("/api/login", json={"password": "correct horse battery"},
                       headers={"origin": "https://atlas.test"}).status_code == 200
    def forbidden(*args):
        pytest.fail("LAN darf keine Modelle laden")
    monkeypatch.setattr(ctx.s, "face_store", forbidden)
    assert remote.get("/api/images?person_id=x").status_code == 403
    assert remote.get("/api/clusters").status_code == 403


def test_lan_rejected_even_with_session(face_client, ctx):
    ctx.config.lan_password_hash = hash_password("correct horse battery")
    remote = TestClient(create_app(ctx, lan_enabled=True, allowed_hosts=["atlas.test"]),
                        base_url="https://atlas.test")
    headers = {"origin": "https://atlas.test"}
    assert remote.post("/api/login", json={"password": "correct horse battery"}, headers=headers).status_code == 200
    for path in ("/api/faces/settings", "/api/faces/images", "/api/people",
                 "/api/images/1/faces", "/api/images/1/faces/", "/api/images?person_id=x"):
        assert remote.get(path).status_code == 403
    assert remote.delete("/api/faces/index", headers=headers).status_code == 403


def test_private_directory_required_without_chmod(ctx, tmp_path, monkeypatch):
    monkeypatch.setattr("visual_atlas.faces.YuNetSFace", SyntheticBackend)
    ctx.s.root.chmod(0o755)
    ctx.config.face_yunet_path = str(tmp_path / "a")
    ctx.config.face_sface_path = str(tmp_path / "b")
    client = TestClient(create_app(ctx))
    result = client.put("/api/faces/settings", json={
        "enabled": True, "yunet_path": str(tmp_path / "a"), "sface_path": str(tmp_path / "b")})
    assert result.status_code == 400
    assert str(tmp_path) not in result.text
    assert "Gruppen-" in result.json()["error"]["message"]
    assert ctx.s.root.stat().st_mode & 0o777 == 0o755
    assert ctx.config.face_enabled is False


def test_non_boolean_opt_in_is_rejected(tmp_path):
    directory = tmp_path / "cfg"
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps({"face_enabled": "true"}), encoding="utf-8")
    assert ConfigStore(directory).config.face_enabled is False


def test_scanned_image_with_no_faces_is_listed(face_client, ctx, photos, monkeypatch):
    monkeypatch.setattr(ctx.s._face_store.backend, "analyze", lambda image: [])
    make_image(photos / "empty.jpg")
    ctx.add_source(str(photos))
    face_client.post("/api/sync", json={})
    ctx.s.sync.wait(30)
    data = face_client.get("/api/faces/images").json()
    assert data["total"] == 1
    assert data["items"][0]["face_count"] == 0
    assert data["items"][0]["unreviewed_count"] == 0


def test_sync_failure_is_sanitized_and_management_locked(face_client, ctx, photos, monkeypatch, caplog):
    entered, release = threading.Event(), threading.Event()
    def fail(image):
        entered.set()
        assert release.wait(10)
        raise RuntimeError(f"private path {photos}")
    monkeypatch.setattr(ctx.s._face_store.backend, "analyze", fail)
    make_image(photos / "one.jpg")
    ctx.add_source(str(photos))
    face_client.post("/api/sync", json={})
    try:
        assert entered.wait(10)
        assert face_client.delete("/api/faces/index").status_code == 409
    finally:
        release.set()
        ctx.s.sync.wait(30)
    assert ctx.s.sync.job.state == "failed"
    assert ctx.s.sync.job.message.startswith("Gesichtsindexierung fehlgeschlagen.")
    assert ctx.s.sync.job.stats.faces.reason == "analysis"
    assert ctx.s.sync.job.stats.faces.failed == 0
    assert str(photos) not in caplog.text


@pytest.mark.parametrize("operation", ["disable", "delete"])
def test_weight_restart_and_reset(face_client, ctx, photos, tmp_path, operation):
    for index in range(6):
        make_image(photos / f"{index}.jpg", color=(index * 30, 40, 50))
    ctx.add_source(str(photos))
    face_client.post("/api/sync", json={})
    ctx.s.sync.wait(30)
    ids = [row["id"] for row in ctx.s.repo.query_images(limit=20)[0]]
    face = face_client.get(f"/api/images/{ids[0]}/faces").json()["faces"][0]
    person = face_client.post("/api/people", json={"name": "A"}).json()["id"]
    face_client.put(f"/api/faces/{face['id']}/assignment", json={"person_id": person})
    model_id = "open_clip:test:fixture"
    ctx.config.model = model_id
    ctx.s.repo.upsert_model(model_id, "Fixture", "1", "open_clip", 4)
    vectors = np.tile(np.array([[1, 0, 0, 0]], dtype=np.float32), (len(ids), 1))
    ctx.s.repo.store_embeddings(model_id, ids, vectors)
    result = face_client.post("/api/clusters/recalculate", json={"person_weight": 0.5})
    assert result.status_code == 200 and result.json()["person_weight"] == 0.5
    original = ctx.s.db.conn().execute("SELECT fingerprint FROM cluster_layouts").fetchone()[0]
    face_client.post(f"/api/faces/{face['id']}/unknown")
    assert face_client.get("/api/clusters").status_code == 200
    changed = ctx.s.db.conn().execute("SELECT fingerprint FROM cluster_layouts").fetchone()[0]
    assert changed != original
    ctx.close()
    restarted = AppContext(ConfigStore(tmp_path / "cfg"))
    try:
        client = TestClient(create_app(restarted))
        assert client.get("/api/clusters").json()["person_weight"] == 0.5
        restarted.config.lan_password_hash = hash_password("correct horse battery")
        remote = TestClient(create_app(restarted, lan_enabled=True, allowed_hosts=["atlas.test"]),
                            base_url="https://atlas.test")
        assert remote.post("/api/login", json={"password": "correct horse battery"},
                           headers={"origin": "https://atlas.test"}).status_code == 200
        assert remote.get("/api/clusters").status_code == 403
        assert remote.get("/api/clusters/arbitrary/images").status_code == 403
        if operation == "disable":
            response = client.put("/api/faces/settings", json={
                "enabled": False, "yunet_path": None, "sface_path": None})
        else:
            response = client.delete("/api/faces/index")
        assert response.status_code == 200
        assert restarted.config.cluster_person_weight == 0
        assert restarted.s.db.conn().execute("SELECT COUNT(*) FROM cluster_points").fetchone()[0] == 0
        assert client.get("/api/clusters").json()["person_weight"] == 0
        assert remote.get("/api/clusters").status_code == 200
    finally:
        restarted.close()


def test_cancel_between_images_and_resume(face_client, ctx, photos, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    backend = ctx.s._face_store.backend
    original = backend.analyze
    def wait_once(image):
        entered.set()
        assert release.wait(10)
        return original(image)
    monkeypatch.setattr(backend, "analyze", wait_once)
    make_image(photos / "a.jpg")
    make_image(photos / "b.jpg")
    ctx.add_source(str(photos))
    face_client.post("/api/sync", json={})
    try:
        assert entered.wait(10)
        assert face_client.post("/api/sync/cancel").status_code == 200
    finally:
        release.set()
        ctx.s.sync.wait(30)
    assert ctx.s.sync.job.state == "cancelled"
    assert ctx.s.db.conn().execute("SELECT COUNT(*) FROM face_scans").fetchone()[0] == 1
    face_client.post("/api/sync", json={})
    ctx.s.sync.wait(30)
    assert ctx.s.sync.job.state == "completed"
    assert ctx.s.db.conn().execute("SELECT COUNT(*) FROM face_scans").fetchone()[0] == 2


def test_consistency_while_disabled(face_client, ctx, photos):
    path = make_image(photos / "one.jpg")
    source_id = ctx.add_source(str(photos))
    face_client.post("/api/sync", json={})
    ctx.s.sync.wait(30)
    assert ctx.s.db.conn().execute("SELECT COUNT(*) FROM face_scans").fetchone()[0] == 1
    face_client.put("/api/faces/settings", json={"enabled": False})
    make_image(path, color=(4, 5, 6), size=(55, 55))
    face_client.post("/api/sync", json={})
    ctx.s.sync.wait(30)
    assert ctx.s.db.conn().execute("SELECT COUNT(*) FROM face_scans").fetchone()[0] == 0
    assert face_client.delete(f"/api/sources/{source_id}").status_code == 200
    assert path.exists()


def test_permissions_are_rechecked_without_loading_models(face_client, ctx):
    ctx.s.root.chmod(0o755)
    try:
        result = face_client.get("/api/images?person_id=x")
        assert result.status_code == 400
        assert "Gruppen-" in result.json()["error"]["message"]
        assert face_client.get("/api/people").status_code == 400
    finally:
        ctx.s.root.chmod(0o700)


def test_face_metadata_responses_are_not_cacheable(face_client, ctx, photos):
    make_image(photos / "synthetic.jpg")
    ctx.add_source(str(photos))
    face_client.post("/api/sync", json={})
    ctx.s.sync.wait(30)
    image_id = face_client.get("/api/images").json()["items"][0]["id"]
    face = face_client.get(f"/api/images/{image_id}/faces").json()["faces"][0]
    person = face_client.post("/api/people", json={"name": "Synthetic"}).json()
    face_client.put(f"/api/faces/{face['id']}/assignment", json={"person_id": person["id"]})
    for path in ("/api/faces/settings", "/api/faces/images", "/api/people",
                 f"/api/images/{image_id}/faces", f"/api/people/{person['id']}/faces",
                 f"/api/faces/{face['id']}/suggestion"):
        response = face_client.get(path)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
    assert face_client.get(f"/api/images/{image_id}/thumbnail").headers["cache-control"] == (
        "private, max-age=31536000, immutable")


@pytest.mark.parametrize(("method", "path", "kwargs", "status"), [
    ("get", "/api/faces/settings", {"headers": {"Host": "evil.example"}}, 403),
    ("get", "/api/faces/settings", {"headers": {"Origin": "https://evil.example"}}, 403),
    ("get", "/api/faces/images?limit=0", {}, 422),
    ("put", "/api/faces/settings", {"json": {}}, 422),
    ("get", "/api/faces/not-a-route", {}, 404),
    ("post", "/api/images/1/faces", {}, 405),
    ("get", "/api/images/1/faces/", {"follow_redirects": False}, 404),
    ("get", "/api/people", {}, 409),
])
def test_face_error_and_redirect_responses_are_not_cacheable(ctx, method, path, kwargs, status):
    client = TestClient(create_app(ctx))
    response = getattr(client, method)(path, **kwargs)
    assert response.status_code == status
    assert response.headers["cache-control"] == "no-store"


def test_face_lan_denials_are_not_cacheable(ctx):
    ctx.config.lan_password_hash = hash_password("correct horse battery")
    remote = TestClient(create_app(ctx, lan_enabled=True, allowed_hosts=["atlas.test"]),
                        base_url="https://atlas.test")
    for path in ("/api/faces/settings", "/api/people", "/api/images/1/faces"):
        response = remote.get(path)
        assert response.status_code == 403
        assert response.headers["cache-control"] == "no-store"


def test_face_server_error_and_existing_cache_header_are_overridden(ctx):
    app = create_app(ctx)

    @app.get("/api/faces/test-error")
    def server_error():
        raise RuntimeError("synthetic error")

    @app.get("/api/people/test-cache")
    def cached_response():
        return JSONResponse({"ok": True}, headers={"Cache-Control": "public, max-age=3600"})

    @app.get("/api/faces/test-redirect")
    def redirect_response():
        return RedirectResponse("/api/faces/settings", status_code=307)

    # Die Test-Routen müssen vor dem Root-Static-Mount stehen.
    app.router.routes.insert(0, app.router.routes.pop())
    app.router.routes.insert(0, app.router.routes.pop())
    app.router.routes.insert(0, app.router.routes.pop())
    client = TestClient(app, raise_server_exceptions=False)
    failure = client.get("/api/faces/test-error")
    assert failure.status_code == 500
    assert failure.headers["cache-control"] == "no-store"
    cached = client.get("/api/people/test-cache")
    assert cached.status_code == 200
    assert cached.headers["cache-control"] == "no-store"
    redirect = client.get("/api/faces/test-redirect", follow_redirects=False)
    assert redirect.status_code == 307
    assert redirect.headers["cache-control"] == "no-store"


def test_single_unreadable_face_image_does_not_stop_later_images_and_retries(
        face_client, ctx, photos, monkeypatch, caplog):
    import builtins
    for i in range(3):
        make_image(photos / f"{i}.jpg", color=(i * 40, 30, 60))
    ctx.add_source(str(photos))
    store = ctx.s._face_store
    original = store.index_image
    attempts = []

    def fail_middle(image_id):
        attempts.append(image_id)
        if len(attempts) == 2:
            path = ctx.s.repo.get_image(image_id)["path"]
            def fail_open(name, *args, **kwargs):
                if str(name) == path:
                    raise PermissionError(f"private path {path}")
                return builtins.open(name, *args, **kwargs)
            with monkeypatch.context() as isolated:
                isolated.setattr("visual_atlas.faces.open", fail_open, raising=False)
                return original(image_id)
        return original(image_id)

    monkeypatch.setattr(store, "index_image", fail_middle)
    face_client.post("/api/sync", json={})
    ctx.s.sync.wait(30)
    snapshot = face_client.get("/api/sync/status").json()
    face_stats = snapshot["stats"]["faces"]
    assert snapshot["state"] == "completed"
    assert snapshot["done"] == snapshot["total"] == len(attempts) == 3
    assert snapshot["stats"]["failed"] == 0 and snapshot["stats"]["new"] == 3
    assert face_stats == {
        "status": "partial", "total": 3, "indexed": 2, "already_current": 0,
        "failed": 1, "retryable": 1, "errors": {"unreadable": 1}, "reason": None,
    }
    scans = {row[0] for row in ctx.s.db.conn().execute("SELECT image_id FROM face_scans")}
    assert scans == {attempts[0], attempts[2]}
    assert str(photos) not in json.dumps(face_stats)
    assert str(photos) not in caplog.text
    last = face_client.get("/api/dashboard").json()["last_run"]
    assert last["stats"]["faces"] == face_stats

    ctx.config.lan_password_hash = hash_password("correct horse battery")
    remote = TestClient(create_app(ctx, lan_enabled=True, allowed_hosts=["atlas.test"]),
                        base_url="https://atlas.test")
    assert remote.post("/api/login", json={"password": "correct horse battery"},
                       headers={"origin": "https://atlas.test"}).status_code == 200
    remote_dashboard = remote.get("/api/dashboard").json()
    assert "faces" not in remote_dashboard["last_run"]["stats"]
    assert remote.get("/api/sync/status").status_code == 403

    monkeypatch.setattr(store, "index_image", original)
    face_client.post("/api/sync", json={})
    ctx.s.sync.wait(30)
    snapshot = face_client.get("/api/sync/status").json()
    assert snapshot["stats"]["skipped"] == 3
    assert snapshot["stats"]["faces"]["indexed"] == 1
    assert snapshot["stats"]["faces"]["failed"] == 0
    assert ctx.s.db.conn().execute("SELECT COUNT(*) FROM face_scans").fetchone()[0] == 3


@pytest.mark.parametrize("reason", ["disabled", "configuration", "database", "analysis"])
def test_systemic_face_failures_stop_without_marking_later_images(
        face_client, ctx, photos, monkeypatch, reason, caplog):
    for i in range(3):
        make_image(photos / f"{i}.jpg", color=(i * 40, 30, 60))
    ctx.add_source(str(photos))
    store = ctx.s._face_store
    calls = []
    original = store.index_image
    factory = ctx.s.sync.face_factory
    def gate():
        if calls and reason == "disabled":
            return None
        if calls and reason == "configuration":
            raise RuntimeError(f"private setup data {photos}")
        return factory()
    def index(image_id):
        if calls and reason == "database":
            raise sqlite3.OperationalError(f"private DB path {photos}")
        if calls and reason == "analysis":
            raise ValueError(f"private model details {photos}")
        calls.append(image_id)
        return original(image_id)
    monkeypatch.setattr(ctx.s.sync, "face_factory", gate)
    monkeypatch.setattr(store, "index_image", index)
    face_client.post("/api/sync", json={})
    ctx.s.sync.wait(30)
    job = ctx.s.sync.job
    assert job.state == "failed"
    assert job.done == len(calls) == 1
    assert job.stats.faces.status == "failed" and job.stats.faces.reason == reason
    assert job.stats.faces.failed == 0
    assert ctx.s.db.conn().execute("SELECT COUNT(*) FROM face_scans").fetchone()[0] == 1
    assert str(photos) not in job.message and str(photos) not in caplog.text


def test_face_cancel_stops_and_resume_indexes_pending(face_client, ctx, photos, monkeypatch):
    for i in range(3):
        make_image(photos / f"{i}.jpg", color=(i * 40, 30, 60))
    ctx.add_source(str(photos))
    store = ctx.s._face_store
    original = store.index_image
    def cancel_after_first(image_id):
        result = original(image_id)
        ctx.s.sync.cancel()
        return result
    monkeypatch.setattr(store, "index_image", cancel_after_first)
    face_client.post("/api/sync", json={})
    ctx.s.sync.wait(30)
    job = ctx.s.sync.job
    assert job.state == "cancelled" and job.done == 1
    assert job.stats.faces.status == "cancelled" and job.stats.faces.indexed == 1
    assert ctx.s.db.conn().execute("SELECT COUNT(*) FROM face_scans").fetchone()[0] == 1

    monkeypatch.setattr(store, "index_image", original)
    face_client.post("/api/sync", json={})
    ctx.s.sync.wait(30)
    assert ctx.s.sync.job.stats.faces.indexed == 2
    assert ctx.s.db.conn().execute("SELECT COUNT(*) FROM face_scans").fetchone()[0] == 3


def test_face_initial_factory_failure_does_not_reuse_embedding_progress(
        face_client, ctx, photos, monkeypatch):
    make_image(photos / "one.jpg")
    ctx.add_source(str(photos))
    def fail():
        raise RuntimeError(f"private model path {photos}")
    monkeypatch.setattr(ctx.s.sync, "face_factory", fail)
    face_client.post("/api/sync", json={})
    ctx.s.sync.wait(30)
    job = ctx.s.sync.job
    assert job.state == "failed" and job.phase == "faces"
    assert job.done == job.total == 0
    assert job.stats.embedded == 1 and job.stats.failed == 0
    assert job.stats.faces.total is None
    assert job.stats.faces.reason == "configuration"
    assert str(photos) not in job.message
