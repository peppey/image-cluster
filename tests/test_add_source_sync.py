"""Synchronization selected from the source-add workflow (synthetic files only)."""
import threading

from fastapi.testclient import TestClient

from conftest import make_image
from visual_atlas.api import create_app


def test_add_and_sync_only_new_source_in_all_phases(ctx, tmp_path):
    old_folder = tmp_path / "old"
    new_folder = tmp_path / "new"
    old_photo = make_image(old_folder / "old.jpg", color=(10, 20, 30))
    new_photo = make_image(new_folder / "new.jpg", color=(200, 190, 180))
    old_id = ctx.add_source(str(old_folder))
    # Make the existing source's indexed photo pending without embedding it.
    ctx.s.sync.face_factory = None
    ctx.s.sync.start([old_id], embed=False)
    ctx.s.sync.wait(30)
    assert ctx.s.repo.count_pending_embeddings("test:model") == 1
    old_sync = ctx.s.repo.get_source(old_id)["last_sync_at"]
    # New file in old folder must not be discovered by selected-source sync.
    make_image(old_folder / "not-yet.jpg")
    # Actual face-store schema with a synthetic backend; no real face models.
    from visual_atlas.faces import FaceStore
    class FakeBackend:
        model_hash = "synthetic-face-model"
        def analyze(self, image):
            return []
    ctx.s.root.chmod(0o700)
    fake_faces = FaceStore(ctx.s.repo, FakeBackend())
    ctx.s.sync.face_factory = lambda: fake_faces
    client = TestClient(create_app(ctx))
    added = client.post("/api/sources", json={"path": str(new_folder)})
    assert added.status_code == 200
    new_id = added.json()["id"]
    assert client.post("/api/sync", json={"source_ids": [new_id]}).status_code == 200
    ctx.s.sync.wait(30)
    job = ctx.s.sync.job
    assert job.state == "completed" and job.source_total == 1
    assert job.stats.found == 1 and job.stats.embedded == 1
    assert ctx.s.repo.count_pending_embeddings("test:model", [old_id]) == 1
    assert ctx.s.repo.count_pending_embeddings("test:model", [new_id]) == 0
    assert ctx.s.repo.get_source(old_id)["last_sync_at"] == old_sync
    rows = ctx.s.repo.query_images()[0]
    assert {r["path"] for r in rows} == {str(old_photo), str(new_photo)}
    scanned = ctx.s.repo.db.conn().execute("SELECT image_id FROM face_scans").fetchall()
    assert [r["image_id"] for r in scanned] == [next(r["id"] for r in rows if r["path"] == str(new_photo))]
    assert job.stats.faces.indexed == 1


def test_add_only_is_idle_and_duplicate_source_fails(ctx, photos):
    make_image(photos / "demo.jpg")
    client = TestClient(create_app(ctx))
    assert client.post("/api/sources", json={"path": str(photos)}).status_code == 200
    assert client.get("/api/sync/status").json()["state"] == "idle"
    assert ctx.s.repo.counts()["available"] == 0
    assert client.post("/api/sources", json={"path": str(photos)}).status_code == 400
    assert ctx.s.repo.counts()["sources"] == 1


def test_duplicate_sync_rejected_without_second_start(ctx, photos, monkeypatch):
    make_image(photos / "demo.jpg")
    sid = ctx.add_source(str(photos))
    started, release = threading.Event(), threading.Event()
    real_scan = ctx.s.sync._sync_source
    calls = []
    def slow_scan(*args):
        calls.append(args[1])
        started.set()
        assert release.wait(5)
        return real_scan(*args)
    monkeypatch.setattr(ctx.s.sync, "_sync_source", slow_scan)
    client = TestClient(create_app(ctx))
    try:
        assert client.post("/api/sync", json={"source_ids": [sid]}).status_code == 200
        assert started.wait(5)
        assert client.post("/api/sync", json={"source_ids": [sid]}).status_code == 409
        assert calls == [sid]
    finally:
        release.set()
        ctx.s.sync.wait(30)


def test_empty_selection_internal_rebuild_keeps_existing_behavior(ctx, photos):
    make_image(photos / "demo.jpg")
    ctx.add_source(str(photos))
    ctx.s.sync.start(embed=False)
    ctx.s.sync.wait(30)
    assert ctx.s.repo.count_pending_embeddings("test:model") == 1
    ctx.s.sync.start([], embed=True)
    ctx.s.sync.wait(30)
    assert ctx.s.sync.job.source_total == 0
    assert ctx.s.repo.count_pending_embeddings("test:model") == 0


def test_selected_source_reuse_does_not_fill_other_source(ctx, tmp_path):
    import shutil
    first = make_image(tmp_path / "old" / "same.jpg")
    old_id = ctx.add_source(str(first.parent))
    ctx.s.sync.start([old_id], embed=False)
    ctx.s.sync.wait(30)
    second = tmp_path / "new" / "same.jpg"
    second.parent.mkdir()
    shutil.copyfile(first, second)
    new_id = ctx.add_source(str(second.parent))
    ctx.s.sync.start([new_id])
    ctx.s.sync.wait(30)
    assert ctx.s.sync.job.state == "completed"
    assert ctx.s.repo.count_pending_embeddings("test:model", [old_id]) == 1
    assert ctx.s.repo.count_pending_embeddings("test:model", [new_id]) == 0


def test_selected_source_does_not_move_missing_row_from_other_source(ctx, tmp_path):
    import shutil
    first = make_image(tmp_path / "old" / "same.jpg")
    old_id = ctx.add_source(str(first.parent))
    ctx.s.sync.start([old_id])
    ctx.s.sync.wait(30)
    second = tmp_path / "new" / "same.jpg"
    second.parent.mkdir()
    shutil.copyfile(first, second)
    first.unlink()
    ctx.s.sync.start([old_id])
    ctx.s.sync.wait(30)
    old_row = ctx.s.repo.images_of_source(old_id)[str(first)]
    assert old_row.status == "missing"
    new_id = ctx.add_source(str(second.parent))
    ctx.s.sync.start([new_id])
    ctx.s.sync.wait(30)
    assert ctx.s.repo.images_of_source(old_id)[str(first)].id == old_row.id
    assert ctx.s.repo.images_of_source(old_id)[str(first)].status == "missing"
    assert ctx.s.repo.images_of_source(new_id)[str(second)].id != old_row.id
