import os
import shutil

from conftest import make_image, run_sync


def count_embeddings(ctx):
    return ctx.s.db.conn().execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]


def test_import_new_images_recursive_and_formats(ctx, photos, embedder):
    make_image(photos / "a.jpg")
    make_image(photos / "sub" / "deep" / "b.PNG", fmt="PNG")
    make_image(photos / "c.webp", fmt="WEBP")
    make_image(photos / "d.tiff", fmt="TIFF")
    (photos / "notes.txt").write_text("kein Bild")
    ctx.add_source(str(photos))
    job = run_sync(ctx)
    assert job.state == "completed"
    assert (job.stats.found, job.stats.new, job.stats.failed) == (4, 4, 0)
    assert count_embeddings(ctx) == 4
    row = ctx.s.repo.query_images()[0][0]
    assert row["width"] == 40 and row["height"] == 30
    assert ctx.s.repo.list_sources()[0]["image_count"] == 4


def test_sync_is_idempotent(ctx, photos, embedder):
    for i in range(5):
        make_image(photos / f"{i}.jpg", color=(i * 40, 0, 0))
    ctx.add_source(str(photos))
    run_sync(ctx)
    embedded = embedder.images_embedded
    job = run_sync(ctx)
    assert (job.stats.new, job.stats.updated, job.stats.skipped) == (0, 0, 5)
    assert embedder.images_embedded == embedded == 5
    assert count_embeddings(ctx) == 5


def test_embedding_is_batched(ctx, photos, embedder):
    for i in range(10):
        make_image(photos / f"{i}.jpg", color=(i * 20, 5, 5))
    ctx.add_source(str(photos))
    run_sync(ctx)
    assert embedder.batches == [4, 4, 2]


def test_changed_file_is_reembedded(ctx, photos, embedder):
    p = make_image(photos / "a.jpg", color=(10, 10, 10))
    ctx.add_source(str(photos))
    run_sync(ctx)
    make_image(p, color=(250, 250, 0), size=(60, 60))
    os.utime(p, ns=(1, 1_000_000_000_000))
    job = run_sync(ctx)
    assert job.stats.updated == 1 and job.stats.new == 0
    assert embedder.images_embedded == 2
    assert count_embeddings(ctx) == 1
    assert ctx.s.repo.query_images()[0][0]["width"] == 60


def test_touched_but_identical_content_not_reembedded(ctx, photos, embedder):
    p = make_image(photos / "a.jpg")
    ctx.add_source(str(photos))
    run_sync(ctx)
    imported_at = ctx.s.repo.get_image(1)["imported_at"]
    os.utime(p, ns=(5, 5_000_000_000))
    job = run_sync(ctx)
    assert (job.stats.updated, job.stats.skipped) == (0, 1)
    assert embedder.images_embedded == 1
    assert ctx.s.repo.get_image(1)["imported_at"] == imported_at


def test_sync_all_sources_continues_after_unreachable_source(ctx, tmp_path):
    first = tmp_path / "sources" / "a"
    offline = tmp_path / "sources" / "b"
    last = tmp_path / "sources" / "c"
    make_image(first / "one.jpg")
    offline.mkdir(parents=True)
    make_image(last / "two.jpg", color=(0, 200, 0))
    ctx.add_source(str(first))
    ctx.add_source(str(offline))
    ctx.add_source(str(last))
    offline.rmdir()

    job = run_sync(ctx)

    assert job.state == "completed"
    assert job.source_total == 3 and job.sources_completed == 3
    assert job.stats.new == 2 and job.stats.unreachable == [str(offline)]
    assert any(str(offline) in warning and "nicht erreichbar" in warning
               for warning in job.stats.warnings)
    assert ctx.s.repo.counts()["available"] == 2


def test_sync_all_without_sources_completes(ctx):
    job = run_sync(ctx)

    assert job.state == "completed"
    assert job.source_total == job.sources_completed == 0


def test_deleted_marked_missing_and_restored(ctx, photos):
    p = make_image(photos / "a.jpg")
    make_image(photos / "b.jpg", color=(0, 200, 0))
    ctx.add_source(str(photos))
    run_sync(ctx)
    backup = photos.parent / "a.bak"
    shutil.move(p, backup)
    job = run_sync(ctx)
    assert job.stats.missing == 1
    assert ctx.s.repo.counts()["available"] == 1 and ctx.s.repo.counts()["missing"] == 1
    shutil.move(backup, p)
    run_sync(ctx)
    assert ctx.s.repo.counts() == {"available": 2, "missing": 0, "error": 0, "sources": 1}


def test_moved_and_renamed_keeps_id_and_embedding(ctx, photos, embedder):
    p = make_image(photos / "a.jpg")
    ctx.add_source(str(photos))
    run_sync(ctx)
    image_id = ctx.s.repo.query_images()[0][0]["id"]
    (photos / "neu").mkdir()
    shutil.move(p, photos / "neu" / "umbenannt.jpg")
    job = run_sync(ctx)
    assert job.stats.moved == 1 and job.stats.new == 0 and job.stats.missing == 0
    rows = ctx.s.repo.query_images()[0]
    assert len(rows) == 1 and rows[0]["id"] == image_id and rows[0]["filename"] == "umbenannt.jpg"
    assert embedder.images_embedded == 1


def test_duplicates_reuse_embedding(ctx, photos, embedder):
    p = make_image(photos / "a.jpg")
    (photos / "kopie").mkdir()
    shutil.copy(p, photos / "kopie" / "a_copy.jpg")
    ctx.add_source(str(photos))
    job = run_sync(ctx)
    assert job.stats.new == 2 and job.stats.duplicates == 1
    assert embedder.images_embedded == 1
    assert count_embeddings(ctx) == 2


def test_unreachable_source_does_not_mark_missing(ctx, photos):
    make_image(photos / "a.jpg")
    ctx.add_source(str(photos))
    run_sync(ctx)
    hidden = photos.parent / "offline"
    photos.rename(hidden)
    job = run_sync(ctx)
    assert job.stats.unreachable == [str(photos)]
    assert ctx.s.repo.counts()["available"] == 1 and ctx.s.repo.counts()["missing"] == 0


def test_corrupt_image_counted_as_failed_once(ctx, photos):
    make_image(photos / "ok.jpg")
    (photos / "kaputt.jpg").write_bytes(b"not an image")
    ctx.add_source(str(photos))
    job = run_sync(ctx)
    assert job.stats.failed == 1 and job.stats.new == 1
    assert run_sync(ctx).stats.failed == 1  # wird nicht erneut verarbeitet, aber weiter gemeldet
    assert ctx.s.repo.counts()["error"] == 1


def test_cancel_and_resume(ctx, photos, embedder):
    for i in range(6):
        make_image(photos / f"{i}.jpg", color=(i * 30, 1, 1))
    ctx.add_source(str(photos))
    orig = embedder.embed_images

    def cancel_after_first(images):
        out = orig(images)
        ctx.s.sync.job.cancel.set()
        return out

    embedder.embed_images = cancel_after_first
    job = run_sync(ctx)
    assert job.state == "cancelled"
    assert count_embeddings(ctx) == 4  # erster Batch gesichert
    embedder.embed_images = orig
    job = run_sync(ctx)
    assert job.state == "completed" and job.stats.skipped == 6
    assert count_embeddings(ctx) == 6 and embedder.images_embedded == 6


def test_model_change_rebuild_only_target_model(ctx, photos, embedder):
    make_image(photos / "a.jpg")
    ctx.add_source(str(photos))
    run_sync(ctx)
    assert ctx.s.repo.delete_embeddings_for_model("test:model") == 1
    assert ctx.s.repo.count_pending_embeddings("test:model") == 1
    run_sync(ctx)
    assert embedder.images_embedded == 2


def test_remove_source_keeps_originals(ctx, photos):
    p = make_image(photos / "a.jpg")
    sid = ctx.add_source(str(photos))
    run_sync(ctx)
    ctx.remove_source(sid)
    assert p.exists()
    assert ctx.s.repo.counts()["available"] == 0 and count_embeddings(ctx) == 0
