from pathlib import Path

from visual_atlas.db import Database
from visual_atlas.faces import discover_face_models
from visual_atlas.shared_cache import SharedCache, normalized_relative_path


def test_shared_cache_is_atomic_read_only_and_model_specific(tmp_path):
    cache = SharedCache(tmp_path / "cache", writer=True)
    cache.put_embedding(
        "open_clip:model:v1", "sha256:model", "rgb-224", 4,
        "nas-source-1", "familie/a.jpg", "sha256:file",
        bytes(range(16)),
    )
    assert cache.get_embedding(
        "open_clip:model:v1", "sha256:model", "nas-source-1",
        "familie/a.jpg", "sha256:file", 4,
    ) == bytes(range(16))
    assert cache.get_embedding(
        "open_clip:model:v2", "sha256:model", "nas-source-1",
        "familie/a.jpg", "sha256:file", 4,
    ) is None
    cache = SharedCache(tmp_path / "cache", writer=False)
    assert cache.get_embedding(
        "open_clip:model:v1", "sha256:model", "nas-source-1",
        "familie/a.jpg", "sha256:file", 4,
    ) == bytes(range(16))
    try:
        cache.put_embedding(
            "open_clip:model:v1", "sha256:model", "rgb-224", 4,
            "nas-source-1", "familie/a.jpg", "sha256:file", bytes(range(16)),
        )
    except PermissionError:
        pass
    else:
        raise AssertionError("read-only cache accepted a write")


def test_shared_cache_rejects_path_traversal(tmp_path):
    source = tmp_path / "nas"
    source.mkdir()
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"x")
    try:
        normalized_relative_path(str(outside), str(source))
    except ValueError:
        pass
    else:
        raise AssertionError("path outside the source was accepted")


def test_face_model_auto_discovery_is_local_and_name_based(tmp_path):
    faces = tmp_path / "models" / "faces"
    faces.mkdir(parents=True)
    yunet = faces / "face_detection_yunet.onnx"
    sface = faces / "face_recognition_sface.onnx"
    yunet.write_bytes(b"synthetic")
    sface.write_bytes(b"synthetic")
    (faces / "other.onnx").write_bytes(b"ignored")
    result = discover_face_models(tmp_path)
    assert result["yunet"] == str(yunet.resolve())
    assert result["sface"] == str(sface.resolve())


def test_existing_source_is_migrated_local_and_shared_source_is_explicit(tmp_path):
    db = Database(tmp_path / "visual_atlas.db")
    repo = db.repo if hasattr(db, "repo") else None
    from visual_atlas.db import Repository
    repository = Repository(db)
    local_id = repository.add_source(str(tmp_path / "local"))
    shared_id = repository.add_source(str(tmp_path / "nas"), "shared", "stable-nas-id")
    local = repository.get_source(local_id)
    shared = repository.get_source(shared_id)
    assert dict(local)["source_type"] == "local"
    assert dict(shared)["source_type"] == "shared"
    assert dict(shared)["source_id"] == "stable-nas-id"
