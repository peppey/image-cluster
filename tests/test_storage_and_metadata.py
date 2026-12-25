import pytest
from PIL import Image

from conftest import make_image, run_sync
from visual_atlas import imaging, storage
from visual_atlas.errors import AtlasError, StorageError


def test_exif_date_preferred_and_year_extracted(ctx, photos):
    make_image(photos / "a.jpg", exif_date="2019:07:14 10:30:00")
    ctx.add_source(str(photos))
    run_sync(ctx)
    r = ctx.s.repo.query_images()[0][0]
    assert r["taken_at"] == "2019-07-14T10:30:00" and r["taken_year"] == 2019


def test_no_exif_means_unknown_year_not_mtime(ctx, photos):
    make_image(photos / "a.jpg")
    ctx.add_source(str(photos))
    run_sync(ctx)
    r = ctx.s.repo.query_images()[0][0]
    assert r["taken_at"] is None and r["taken_year"] is None
    assert ctx.s.repo.year_histogram() == ([], 1)
    assert ctx.s.repo.query_images(unknown_year=True)[1] == 1


def test_year_filter(ctx, photos):
    make_image(photos / "a.jpg", exif_date="2020:01:01 00:00:00")
    make_image(photos / "b.jpg", exif_date="2021:01:01 00:00:00", color=(0, 9, 0))
    ctx.add_source(str(photos))
    run_sync(ctx)
    assert ctx.s.repo.query_images(year=2020)[1] == 1
    assert ctx.s.repo.query_images(year_from=2020, year_to=2021)[1] == 2


@pytest.mark.parametrize("value", ["0000:00:00 00:00:00", "  :  :     :  :  ", "", None, "2999:01:01 00:00:00"])
def test_invalid_exif_dates_rejected(value):
    assert imaging.parse_exif_date(value) is None


def test_metadata_fields_complete(ctx, photos):
    make_image(photos / "a.png", fmt="PNG")
    ctx.add_source(str(photos))
    run_sync(ctx)
    r = ctx.s.repo.get_image(1)
    for k in ("id", "path", "filename", "size", "mtime_ns", "width", "height", "format", "sha256",
              "taken_at", "taken_year", "imported_at"):
        assert k in r.keys()
    assert r["format"] == "PNG" and len(r["sha256"]) == 64 and r["imported_at"]


def test_embedding_linked_to_image_and_model(ctx, photos):
    make_image(photos / "a.jpg")
    ctx.add_source(str(photos))
    run_sync(ctx)
    ids, mat = ctx.s.repo.load_matrix("test:model")
    assert list(ids) == [1] and mat.shape == (1, 4)
    assert ctx.s.repo.list_models()[0]["version"] == "1"


def test_thumbnails_in_storage_and_source_overlap_rejected(ctx, photos):
    make_image(photos / "a.jpg", size=(1000, 500))
    ctx.add_source(str(photos))
    run_sync(ctx)
    row = ctx.s.repo.get_image(1)
    thumb = ctx.s.thumbs.path_for(row["sha256"])
    assert thumb.exists() and max(Image.open(thumb).size) <= 320
    with pytest.raises(AtlasError):
        ctx.add_source(str(photos / "sub"))  # existiert nicht
    (photos / "sub").mkdir()
    with pytest.raises(AtlasError, match="überschneidet"):
        ctx.add_source(str(photos / "sub"))
    with pytest.raises(AtlasError):
        ctx.add_source(str(photos))


def test_storage_check_errors(tmp_path):
    with pytest.raises(StorageError, match="absoluten"):
        storage.check_location("relativ/pfad")
    f = tmp_path / "datei"
    f.write_text("x")
    with pytest.raises(StorageError, match="kein Ordner"):
        storage.check_location(f)
    with pytest.raises(StorageError, match="Speicherplatz"):
        storage.check_location(tmp_path, required_bytes=10**18)


def test_migration_preserves_data(ctx, photos, tmp_path):
    make_image(photos / "a.jpg")
    ctx.add_source(str(photos))
    run_sync(ctx)
    old = ctx.config.storage_path
    new = tmp_path / "neu"
    ctx.set_storage(str(new), "migrate")
    assert ctx.config.storage_path == str(new)
    assert ctx.s.repo.counts()["available"] == 1
    assert ctx.s.db.conn().execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 1
    assert ctx.s.thumbs.exists(ctx.s.repo.get_image(1)["sha256"])
    assert (tmp_path / "data" / storage.DB_NAME).exists() and old != ctx.config.storage_path  # Altbestand intakt


def test_migration_into_nonempty_atlas_refused_and_app_keeps_running(ctx, photos, tmp_path):
    make_image(photos / "a.jpg")
    ctx.add_source(str(photos))
    run_sync(ctx)
    other = tmp_path / "other"
    from visual_atlas.db import Database
    other.mkdir()
    Database(other / storage.DB_NAME).close()
    with pytest.raises(StorageError):
        ctx.set_storage(str(other), "migrate")
    assert ctx.configured and ctx.s.repo.counts()["available"] == 1


def test_link_existing(ctx, photos, tmp_path):
    make_image(photos / "a.jpg")
    ctx.add_source(str(photos))
    run_sync(ctx)
    ctx.set_storage(str(tmp_path / "empty"), "new")
    assert ctx.s.repo.counts()["available"] == 0
    ctx.set_storage(str(tmp_path / "data"), "link")
    assert ctx.s.repo.counts()["available"] == 1
    with pytest.raises(StorageError):
        ctx.set_storage(str(tmp_path / "nichts"), "link")


def test_interrupted_run_marked_on_start(ctx):
    ctx.s.repo.start_run()
    assert ctx.s.repo.mark_interrupted_runs() == 1
    assert ctx.s.repo.last_run()["state"] == "interrupted"
