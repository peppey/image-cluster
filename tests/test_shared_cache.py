import errno
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from conftest import make_image, run_sync
from visual_atlas.app import AppContext
from visual_atlas.config import ConfigStore
from visual_atlas.embeddings.base import ImageEmbedder, ModelInfo, l2_normalize
from visual_atlas.errors import AtlasError
from visual_atlas.shared_cache import CACHE_FORMAT, CACHE_VERSION, SharedCache, sha256_source_file


class CacheTestEmbedder(ImageEmbedder):
    def __init__(self, weights="weights-v1", version="test-1"):
        self.weights = weights
        self.version = version
        self.calls = 0

    @property
    def info(self):
        return ModelInfo("cache-test:model", "Cache test", self.version, "test", 4, False)

    def shared_cache_identity(self):
        return {
            "model_hash": hashlib.sha256(self.weights.encode()).hexdigest(),
            "preprocessing": hashlib.sha256(b"fixed preprocessing").hexdigest(),
        }

    def embed_images(self, images):
        self.calls += len(images)
        vectors = []
        for image in images:
            rgb = np.asarray(image.resize((1, 1)), dtype=np.float32).reshape(-1)
            vectors.append(np.append(rgb + 1, 1))
        return l2_normalize(np.stack(vectors))


def _device(tmp_path: Path, name: str, embedder: CacheTestEmbedder) -> AppContext:
    ctx = AppContext(ConfigStore(tmp_path / name / "config"))
    ctx.set_storage(str(tmp_path / name / "data"), "new")
    ctx.s.sync.embedder_factory = lambda: embedder
    return ctx


def _configure_cache(ctx: AppContext, path: Path, *, writer: bool) -> None:
    ctx.config.shared_cache_path = str(path)
    ctx.config.shared_cache_writer = writer


def _shared_source(ctx: AppContext, root: Path) -> None:
    ctx.add_source(str(root), source_type="shared", source_id="stable-nas-id")


def _manifest(path: Path) -> dict:
    return json.loads((path / "manifest.json").read_text(encoding="utf-8"))


def test_two_devices_reuse_only_shared_source_embeddings(tmp_path):
    cache_root = tmp_path / "nas-cache"
    device_a, device_b = tmp_path / "device-a", tmp_path / "device-b"
    shared_a, shared_b = device_a / "shared-photos", device_b / "shared-photos"
    private_a, private_b = device_a / "private-photos", device_b / "private-photos"
    make_image(shared_a / "same.jpg", color=(200, 20, 10))
    shutil.copytree(shared_a, shared_b)
    make_image(private_a / "private.jpg", color=(10, 200, 30))
    make_image(private_b / "private.jpg", color=(10, 20, 200))
    embedder_a, embedder_b = CacheTestEmbedder(), CacheTestEmbedder()
    ctx_a = _device(tmp_path, "device-a", embedder_a)
    ctx_b = _device(tmp_path, "device-b", embedder_b)
    try:
        _configure_cache(ctx_a, cache_root, writer=True)
        _configure_cache(ctx_b, cache_root, writer=False)
        _shared_source(ctx_a, shared_a)
        ctx_a.add_source(str(private_a), source_type="local")
        assert run_sync(ctx_a).state == "completed"
        assert embedder_a.calls == 2

        manifest = _manifest(cache_root)
        assert manifest["format"] == CACHE_FORMAT
        assert manifest["version"] == CACHE_VERSION
        assert len(manifest["entries"]) == 1
        only_entry = next(iter(manifest["entries"].values()))
        assert only_entry["source_id"] == "stable-nas-id"
        assert only_entry["relative_path"] == "same.jpg"

        _shared_source(ctx_b, shared_b)
        ctx_b.add_source(str(private_b), source_type="local")
        job = run_sync(ctx_b)
        assert job.state == "completed"
        assert embedder_b.calls == 1  # private photo computed locally; shared photo reused
        assert ctx_b.s.repo.count_pending_embeddings("cache-test:model") == 0
    finally:
        ctx_a.close()
        ctx_b.close()


@pytest.mark.parametrize("failure", ["file-hash", "corrupt-object", "model-weights", "offline"])
def test_cache_misses_fail_closed_and_sync_locally(tmp_path, failure):
    cache_root = tmp_path / "shared-cache"
    source_a, source_b = tmp_path / "a" / "photos", tmp_path / "b" / "photos"
    make_image(source_a / "image.jpg", color=(150, 50, 25))
    shutil.copytree(source_a, source_b)
    if failure == "file-hash":
        make_image(source_b / "image.jpg", color=(25, 50, 150))

    first_embedder = CacheTestEmbedder()
    first = _device(tmp_path, "writer-device", first_embedder)
    try:
        _configure_cache(first, cache_root, writer=True)
        _shared_source(first, source_a)
        assert run_sync(first).state == "completed"
        assert first_embedder.calls == 1
    finally:
        first.close()

    if failure == "corrupt-object":
        entry = next(iter(_manifest(cache_root)["entries"].values()))
        object_path = cache_root / "objects" / entry["object"][:2] / f'{entry["object"]}.f32'
        object_path.write_bytes(b"\x00" * object_path.stat().st_size)

    second_embedder = CacheTestEmbedder(
        weights="changed-weights" if failure == "model-weights" else "weights-v1")
    second = _device(tmp_path, "reader-device", second_embedder)
    try:
        configured_cache = tmp_path / "unavailable-cache" if failure == "offline" else cache_root
        _configure_cache(second, configured_cache, writer=False)
        _shared_source(second, source_b)
        job = run_sync(second)
        assert job.state == "completed"
        assert second_embedder.calls == 1
        assert second.s.repo.count_pending_embeddings("cache-test:model") == 0
    finally:
        second.close()


def test_cache_identity_includes_model_version(tmp_path):
    cache_root = tmp_path / "cache"
    source_a, source_b = tmp_path / "first" / "photos", tmp_path / "second" / "photos"
    make_image(source_a / "image.jpg")
    shutil.copytree(source_a, source_b)
    original = _device(tmp_path, "identity-writer", CacheTestEmbedder())
    changed_embedder = CacheTestEmbedder(version="test-2")
    changed = _device(tmp_path, "identity-reader", changed_embedder)
    try:
        _configure_cache(original, cache_root, writer=True)
        _shared_source(original, source_a)
        run_sync(original)
        _configure_cache(changed, cache_root, writer=False)
        _shared_source(changed, source_b)
        assert run_sync(changed).state == "completed"
        assert changed_embedder.calls == 1
        assert changed.s.repo.count_pending_embeddings("cache-test:model") == 0
    finally:
        original.close()
        changed.close()


def test_symlinked_image_is_never_shared(tmp_path):
    cache_root = tmp_path / "cache"
    source = tmp_path / "photos"
    private = make_image(tmp_path / "private" / "outside.jpg")
    source.mkdir()
    (source / "linked.jpg").symlink_to(private)
    embedder = CacheTestEmbedder()
    ctx = _device(tmp_path, "symlink-device", embedder)
    try:
        _configure_cache(ctx, cache_root, writer=True)
        _shared_source(ctx, source)
        assert run_sync(ctx).state == "completed"
        assert embedder.calls == 1
        assert not (cache_root / "manifest.json").exists()
    finally:
        ctx.close()


@pytest.mark.parametrize("operation", ["lookup", "publish"])
@pytest.mark.parametrize("component", ["source-root", "nested-directory"])
def test_ancestor_swap_never_hashes_outside_source(tmp_path, monkeypatch, operation, component):
    import visual_atlas.embeddings.pipeline as pipeline

    cache_root = tmp_path / "cache"
    original = tmp_path / "original"
    source = tmp_path / "reader-source"
    outside = tmp_path / "outside"
    make_image(original / "nested" / "image.jpg")
    shutil.copytree(original, source)
    shutil.copytree(original, outside)

    if operation == "lookup":
        writer = _device(tmp_path, "writer-device", CacheTestEmbedder())
        try:
            _configure_cache(writer, cache_root, writer=True)
            _shared_source(writer, original)
            assert run_sync(writer).state == "completed"
            assert len(_manifest(cache_root)["entries"]) == 1
        finally:
            writer.close()

    embedder = CacheTestEmbedder()
    reader = _device(tmp_path, "reader-device", embedder)
    try:
        _configure_cache(reader, cache_root, writer=operation == "publish")
        _shared_source(reader, source)
        assert run_sync(reader, embed=False).state == "completed"

        original_normalize = pipeline.normalized_relative_path
        normalizations = []
        swap_on_call = 1 if operation == "lookup" else 2

        def swap_after_validation(path, root):
            relative = original_normalize(path, root)
            normalizations.append(relative)
            if len(normalizations) == swap_on_call:
                replaced = source if component == "source-root" else source / "nested"
                target = outside if component == "source-root" else outside / "nested"
                replaced.rename(tmp_path / "saved-directory")
                replaced.symlink_to(target, target_is_directory=True)
            return relative

        outside_stat = (outside / "nested" / "image.jpg").stat()
        original_fdopen = os.fdopen
        outside_reads = []

        def track_fdopen(fd, *args, **kwargs):
            info = os.fstat(fd)
            if (info.st_dev, info.st_ino) == (outside_stat.st_dev, outside_stat.st_ino):
                outside_reads.append(fd)
            return original_fdopen(fd, *args, **kwargs)

        monkeypatch.setattr(pipeline, "normalized_relative_path", swap_after_validation)
        monkeypatch.setattr(os, "fdopen", track_fdopen)
        job = run_sync(reader)
        assert job.state == "completed"
        assert len(normalizations) == swap_on_call
        assert outside_reads == []
        assert embedder.calls == 1  # unsafe cache operation falls back to local sync
        if operation == "publish":
            assert not (cache_root / "manifest.json").exists()
    finally:
        reader.close()


def test_source_hash_rejects_oversize_hardlinks_and_nonregular_files(tmp_path, monkeypatch):
    import visual_atlas.shared_cache as shared_cache

    source = tmp_path / "source"
    source.mkdir()
    photo = source / "photo.jpg"
    photo.write_bytes(b"1234")
    monkeypatch.setattr(shared_cache, "_MAX_SOURCE_BYTES", 4)
    assert sha256_source_file(str(source), "photo.jpg") == hashlib.sha256(b"1234").hexdigest()
    photo.write_bytes(b"12345")
    with pytest.raises(ValueError):
        sha256_source_file(str(source), "photo.jpg")
    photo.write_bytes(b"1234")
    os.link(photo, tmp_path / "hardlink")
    with pytest.raises(ValueError):
        sha256_source_file(str(source), "photo.jpg")
    (source / "directory").mkdir()
    with pytest.raises(ValueError):
        sha256_source_file(str(source), "directory")
    if hasattr(os, "mkfifo"):
        os.mkfifo(source / "pipe")
        with pytest.raises(ValueError):
            sha256_source_file(str(source), "pipe")
    with pytest.raises(ValueError):
        sha256_source_file(str(source), "../hardlink")


def test_hostile_manifest_and_symlink_cache_paths_fail_closed(tmp_path):
    cache_root = tmp_path / "cache"
    writer = SharedCache(cache_root, writer=True)
    writer.put_embedding(
        "cache-test:model", hashlib.sha256(b"weights").hexdigest(),
        hashlib.sha256(b"preprocess").hexdigest(), "test-1", 4,
        "stable-nas-id", "image.jpg", hashlib.sha256(b"photo").hexdigest(),
        np.asarray([1, 0, 0, 0], dtype="<f4").tobytes(),
    )
    manifest_path = cache_root / "manifest.json"
    raw = json.loads(manifest_path.read_text())
    entry = next(iter(raw["entries"].values()))
    entry["relative_path"] = "../outside.jpg"
    manifest_path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        SharedCache(cache_root).read_manifest()
    assert SharedCache(cache_root).get_embedding(
        "cache-test:model", hashlib.sha256(b"weights").hexdigest(),
        hashlib.sha256(b"preprocess").hexdigest(), "test-1", "stable-nas-id",
        "image.jpg", hashlib.sha256(b"photo").hexdigest(), 4) is None

    real = tmp_path / "real-cache"
    real.mkdir()
    alias = tmp_path / "cache-link"
    alias.symlink_to(real, target_is_directory=True)
    with pytest.raises(OSError):
        SharedCache(alias).read_manifest()


def test_missing_object_directory_does_not_leak_descriptors(tmp_path, monkeypatch):
    cache_root = tmp_path / "cache"
    model_hash = hashlib.sha256(b"weights").hexdigest()
    preprocessing = hashlib.sha256(b"preprocess").hexdigest()
    file_hash = hashlib.sha256(b"photo").hexdigest()
    writer = SharedCache(cache_root, writer=True)
    entry = writer.put_embedding(
        "cache-test:model", model_hash, preprocessing, "test-1", 4,
        "stable-nas-id", "image.jpg", file_hash,
        np.asarray([1, 0, 0, 0], dtype="<f4").tobytes(),
    )
    shutil.rmtree(cache_root / "objects" / entry["object"][:2])

    opened_objects = []
    open_child_dir = SharedCache._open_child_dir

    def track_objects(cls, parent_fd, name, *, create=False):
        fd = open_child_dir(parent_fd, name, create=create)
        if name == "objects":
            opened_objects.append(fd)
        return fd

    monkeypatch.setattr(SharedCache, "_open_child_dir", classmethod(track_objects))
    reader = SharedCache(cache_root)
    for _ in range(64):
        assert reader.get_embedding(
            "cache-test:model", model_hash, preprocessing, "test-1", "stable-nas-id",
            "image.jpg", file_hash, 4) is None
        fd = opened_objects[-1]
        try:
            with pytest.raises(OSError) as exc_info:
                os.fstat(fd)
            assert exc_info.value.errno == errno.EBADF
        finally:
            try:
                os.close(fd)
            except OSError as exc:
                if exc.errno != errno.EBADF:
                    raise
    assert len(opened_objects) == 64


def test_cache_path_validation_settings_sources_and_clear(ctx, tmp_path, photos):
    with pytest.raises(AtlasError):
        ctx.update_settings(None, None, None, None, shared_cache_path="relative/cache")
    with pytest.raises(AtlasError):
        ctx.update_settings(None, None, None, None,
                            shared_cache_path=str(Path(ctx.config.storage_path) / "inside"))

    cache_path = tmp_path / "cache-area" / "cache"
    cache_path.parent.mkdir()
    ctx.update_settings(None, None, None, None, shared_cache_path=str(cache_path))
    ctx.update_settings(None, None, None, None, shared_cache_path=None)
    assert ctx.config.shared_cache_path == str(cache_path)
    with pytest.raises(AtlasError):
        ctx.add_source(str(cache_path.parent), source_type="shared", source_id="shared-root")

    ctx.update_settings(None, None, None, None, shared_cache_path="")
    assert ctx.config.shared_cache_path is None


def test_cache_settings_reject_symlink_ancestors(ctx, tmp_path):
    real_parent = tmp_path / "real"
    real_parent.mkdir()
    link_parent = tmp_path / "linked"
    link_parent.symlink_to(real_parent, target_is_directory=True)
    with pytest.raises(AtlasError):
        ctx.update_settings(None, None, None, None,
                            shared_cache_path=str(link_parent / "cache"))


def test_legacy_overlapping_cache_is_disabled_at_runtime_and_sync_continues(
        tmp_path, monkeypatch):
    embedder = CacheTestEmbedder()
    monkeypatch.setattr("visual_atlas.app.create_embedder", lambda *args, **kwargs: embedder)
    ctx = AppContext(ConfigStore(tmp_path / "legacy-config"))
    ctx.set_storage(str(tmp_path / "legacy-data"), "new")
    photos = tmp_path / "legacy-photos"
    make_image(photos / "image.jpg")
    _shared_source(ctx, photos)
    # Simulate a path persisted by an older version before path validation existed.
    ctx.config.shared_cache_path = str(photos)
    try:
        with pytest.raises(AtlasError):
            ctx.s.shared_cache()
        job = run_sync(ctx)
        assert job.state == "completed"
        assert embedder.calls == 1
        assert not (photos / "manifest.json").exists()
    finally:
        ctx.close()


def test_legacy_cache_inside_private_storage_is_disabled(tmp_path, monkeypatch):
    embedder = CacheTestEmbedder()
    monkeypatch.setattr("visual_atlas.app.create_embedder", lambda *args, **kwargs: embedder)
    ctx = AppContext(ConfigStore(tmp_path / "private-config"))
    data_root = tmp_path / "private-data"
    ctx.set_storage(str(data_root), "new")
    photos = tmp_path / "private-root-test-photos"
    make_image(photos / "image.jpg")
    _shared_source(ctx, photos)
    ctx.config.shared_cache_path = str(data_root / "cache")
    try:
        with pytest.raises(AtlasError):
            ctx.s.shared_cache()
        job = run_sync(ctx)
        assert job.state == "completed"
        assert embedder.calls == 1
        assert not (data_root / "cache").exists()
    finally:
        ctx.close()


def test_storage_cannot_be_moved_inside_configured_shared_cache(ctx, tmp_path):
    cache_root = tmp_path / "external-cache"
    ctx.update_settings(None, None, None, None, shared_cache_path=str(cache_root))
    with pytest.raises(AtlasError):
        ctx.set_storage(str(cache_root / "private-data"), "new")
