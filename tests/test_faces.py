from __future__ import annotations

import hashlib
import os
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from visual_atlas.db import Database, Repository
from visual_atlas.errors import FaceImageError
from visual_atlas.faces import (Detection, FaceStore, YuNetSFace, import_face_model,
                                register_face_model)


class SyntheticBackend:
    def __init__(self) -> None:
        self.model_hash = "synthetic-v1"
        self.vectors = [[1.0, 0.0], [0.0, 1.0]]
        self.quality = 0.95
        self.calls = 0

    def analyze(self, image: Image.Image) -> list[Detection]:
        self.calls += 1
        assert image.mode == "RGB"
        return [Detection((i * 20.0, 0, 15, 15), 0.98, self.quality, np.array(v))
                for i, v in enumerate(self.vectors)]


@pytest.fixture
def setup(tmp_path: Path):
    db = Database(tmp_path / "test.sqlite")
    repo = Repository(db)
    source = repo.add_source(str(tmp_path))
    backend = SyntheticBackend()
    store = FaceStore(repo, backend)

    def add_image(name: str, color=(30, 60, 90)) -> int:
        path = tmp_path / name
        Image.new("RGB", (80, 60), color).save(path)
        stat = path.stat()
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        with db.tx() as c:
            return repo.insert_image(c, source, str(path), name, stat.st_size, stat.st_mtime_ns, {}, sha)

    yield repo, store, backend, add_image, source
    db.close()


def test_opt_in_incremental_multiple_and_empty(setup):
    repo, store, backend, add_image, _ = setup
    first = add_image("one.png")
    assert store.index_image(first)
    faces = store.faces_for_image(first)
    assert len(faces) == 2
    assert all(f.state == "unreviewed" and f.person_id is None for f in faces)
    assert faces[0].quality == 0.95
    assert faces[0].uncertainty == pytest.approx(0.05)
    assert not store.index_image(first)
    assert backend.calls == 1
    assert not hasattr(faces[0], "vector")
    backend.vectors = []
    second = add_image("empty.png")
    assert store.index_image(second)
    assert not store.index_image(second)
    assert store.faces_for_image(second) == []
    assert repo.db.conn().execute("SELECT COUNT(*) FROM face_scans").fetchone()[0] == 2


def test_confirmed_suggestions_are_not_assignments_and_unknown_is_respected(setup):
    _, store, backend, add_image, _ = setup
    image1, image2, image3 = (add_image(f"{i}.png") for i in range(3))
    for image_id in (image1, image2, image3):
        store.index_image(image_id)
    p1, p2 = store.create_person("Alice"), store.create_person("Bob")
    refs = store.faces_for_image(image1)
    store.assign(refs[0].id, p1)
    store.assign(refs[1].id, p2)
    candidates = store.faces_for_image(image2)
    suggestion = store.suggest(candidates[0].id)
    assert suggestion is not None and suggestion.person_id == p1
    assert suggestion.margin == pytest.approx(1.0)
    assert store.faces_for_image(image2)[0].state == "unreviewed"
    assert [face.id for face in store.confirmed_faces(p1)] == [refs[0].id]
    store.mark_unknown(candidates[0].id)
    assert store.suggest(candidates[0].id) is None
    store.assign(candidates[0].id, p2)
    assert {face.image_id for face in store.confirmed_faces(p2)} == {image1, image2}
    store.rename_person(p2, " B ")
    assert (p2, "B") in store.people()
    store.merge_people(p2, p1)
    assert {face.image_id for face in store.confirmed_faces(p1)} == {image1, image2}
    assert store.people() == [(p1, "Alice")]
    store.delete_person(p1)
    assert store.people() == []
    assert store.faces_for_image(image1) == []
    with pytest.raises(ValueError):
        store.confirmed_faces(p1)


def test_delete_person_removes_assigned_vectors_only_and_reindex_is_unreviewed(setup):
    repo, store, backend, add_image, _ = setup
    backend.vectors = [[1, 0], [0, 1], [1, 1], [-1, 0]]
    first, second, candidate_image = (add_image(f"delete-{i}.png") for i in range(3))
    for image_id in (first, second, candidate_image):
        store.index_image(image_id)
    person = store.create_person("delete")
    other_person = store.create_person("keep")
    first_faces = store.faces_for_image(first)
    second_faces = store.faces_for_image(second)
    candidate = store.faces_for_image(candidate_image)[0]
    removed_ids = {first_faces[0].id, second_faces[0].id}
    for face_id in removed_ids:
        store.assign(face_id, person)
    store.assign(first_faces[1].id, other_person)
    store.mark_unknown(first_faces[2].id)
    assert store.suggest(candidate.id).person_id == person
    c = repo.db.conn()
    with repo.db.tx() as transaction:
        transaction.execute("UPDATE images SET status='missing' WHERE id=?", (second,))
    before = {row["id"]: tuple(row) for row in c.execute(
        "SELECT id, image_id, vector, state, person_id FROM face_detections"
    ) if row["id"] not in removed_ids}

    store.delete_person(person)

    after = {row["id"]: tuple(row) for row in c.execute(
        "SELECT id, image_id, vector, state, person_id FROM face_detections"
    )}
    assert after == before
    assert len(store.confirmed_faces(other_person)) == 1
    assert store.confirmed_faces(other_person)[0].id == first_faces[1].id
    assert store.suggest(candidate.id) is None
    for face_id in removed_ids:
        assert c.execute("SELECT vector FROM face_detections WHERE id=?", (face_id,)).fetchone() is None
        with pytest.raises(ValueError):
            store.assign(face_id, other_person)
    assert not store.index_image(first)
    store.invalidate(first)
    assert store.index_image(first)
    reindexed = store.faces_for_image(first)
    assert len(reindexed) == 4
    assert all(face.state == "unreviewed" and face.person_id is None for face in reindexed)
    assert not removed_ids.intersection(face.id for face in reindexed)


def test_delete_person_covers_other_model_versions(setup):
    repo, store, _, add_image, _ = setup
    first, second = add_image("old.png"), add_image("new.png")
    person = store.create_person("delete")
    store.index_image(first)
    old_face = store.faces_for_image(first)[0]
    store.assign(old_face.id, person)
    new_backend = SyntheticBackend()
    new_backend.model_hash = "synthetic-v2"
    new_store = FaceStore(repo, new_backend)
    new_store.index_image(second)
    new_face = new_store.faces_for_image(second)[0]
    new_store.assign(new_face.id, person)

    new_store.delete_person(person)

    c = repo.db.conn()
    assert c.execute("SELECT COUNT(*) FROM face_detections WHERE id IN (?, ?)",
                     (old_face.id, new_face.id)).fetchone()[0] == 0
    assert len(store.faces_for_image(first)) == 1
    assert len(new_store.faces_for_image(second)) == 1


def test_delete_person_rolls_back_detections_if_person_delete_fails(setup):
    repo, store, _, add_image, _ = setup
    image = add_image("rollback.png")
    store.index_image(image)
    person = store.create_person("delete")
    face = store.faces_for_image(image)[0]
    store.assign(face.id, person)
    c = repo.db.conn()
    vector = c.execute("SELECT vector FROM face_detections WHERE id=?", (face.id,)).fetchone()[0]
    c.execute("""CREATE TRIGGER test_person_delete_failure BEFORE DELETE ON face_people
                 BEGIN SELECT RAISE(ABORT, 'test failure'); END""")

    with pytest.raises(sqlite3.IntegrityError):
        store.delete_person(person)

    assert store.people() == [(person, "delete")]
    assert store.confirmed_faces(person)[0].id == face.id
    assert c.execute("SELECT vector FROM face_detections WHERE id=?", (face.id,)).fetchone()[0] == vector


def test_ambiguous_low_quality_and_same_image_do_not_suggest(setup):
    _, store, backend, add_image, _ = setup
    reference = add_image("ref.png")
    target = add_image("target.png")
    backend.vectors = [[1.0, 0.0], [1.0, 0.01]]
    store.index_image(reference)
    p1, p2 = store.create_person("a"), store.create_person("b")
    refs = store.faces_for_image(reference)
    store.assign(refs[0].id, p1)
    assert store.suggest(refs[1].id) is None
    store.assign(refs[1].id, p2)
    store.index_image(target)
    assert store.suggest(store.faces_for_image(target)[0].id) is None
    low = add_image("low.png")
    backend.quality = 0.2
    store.index_image(low)
    assert store.suggest(store.faces_for_image(low)[0].id) is None


def test_invalidation_changes_model_and_cascades(setup):
    repo, store, backend, add_image, source = setup
    image = add_image("one.png")
    store.index_image(image)
    face = store.faces_for_image(image)[0]
    person = store.create_person("a")
    store.assign(face.id, person)
    backend2 = SyntheticBackend()
    backend2.model_hash = "synthetic-v2"
    new_store = FaceStore(repo, backend2)
    assert new_store.faces_for_image(image) == []
    assert new_store.confirmed_faces(person) == []
    assert new_store.index_image(image)
    assert new_store.confirmed_faces(person) == []
    with pytest.raises(ValueError):
        new_store.assign(face.id, person)
    new_face = new_store.faces_for_image(image)[0]
    new_store.assign(new_face.id, person)
    with repo.db.tx() as c:
        c.execute("UPDATE images SET sha256=? WHERE id=?", ("changed", image))
    assert new_store.confirmed_faces(person) == []
    assert repo.db.conn().execute("SELECT COUNT(*) FROM face_scans").fetchone()[0] == 0
    with pytest.raises(ValueError):
        new_store.index_image(image)
    # A missing image is not exposed or used as a reference, but may return unchanged.
    image2 = add_image("two.png")
    new_store.index_image(image2)
    with repo.db.tx() as c:
        c.execute("UPDATE images SET status='missing' WHERE id=?", (image2,))
    assert new_store.faces_for_image(image2) == []
    repo.remove_source(source)
    assert repo.db.conn().execute("SELECT COUNT(*) FROM face_scans").fetchone()[0] == 0
    assert repo.db.conn().execute("SELECT COUNT(*) FROM face_detections").fetchone()[0] == 0


def test_failure_never_commits_partial_results_and_races_are_rejected(setup):
    repo, store, backend, add_image, _ = setup
    image = add_image("test.png")
    backend.vectors = [[1.0, 0.0], [float("nan"), 1]]
    with pytest.raises(ValueError):
        store.index_image(image)
    assert repo.db.conn().execute("SELECT COUNT(*) FROM face_scans").fetchone()[0] == 0
    backend.vectors = [[1.0, 0.0]]
    analyze = backend.analyze

    def changed(im):
        result = analyze(im)
        with repo.db.tx() as c:
            c.execute("UPDATE images SET sha256='other' WHERE id=?", (image,))
        return result

    backend.analyze = changed
    with pytest.raises(RuntimeError):
        store.index_image(image)
    assert repo.db.conn().execute("SELECT COUNT(*) FROM face_scans").fetchone()[0] == 0


def test_failed_new_model_never_exposes_old_assignments(setup, caplog):
    repo, store, backend, add_image, _ = setup
    image = add_image("test.png")
    store.index_image(image)
    person = store.create_person("sensitive name")
    store.assign(store.faces_for_image(image)[0].id, person)
    next_backend = SyntheticBackend()
    next_backend.model_hash = "v2"
    next_backend.vectors = [[0.0, 0.0]]
    next_store = FaceStore(repo, next_backend)
    with pytest.raises(ValueError):
        next_store.index_image(image)
    assert next_store.confirmed_faces(person) == []
    assert next_store.faces_for_image(image) == []
    assert not caplog.records
    backend.model_hash = "changed"
    with pytest.raises(RuntimeError):
        store.confirmed_faces(person)
    with pytest.raises(RuntimeError):
        store.index_image(image)


def test_invalidation_during_analysis_rejects_inflight_results(setup):
    repo, store, backend, add_image, _ = setup
    image = add_image("test.png")
    analyze = backend.analyze

    def invalidate_during_analysis(im):
        result = analyze(im)
        store.invalidate(image)
        return result

    backend.analyze = invalidate_during_analysis
    with pytest.raises(RuntimeError, match="invalidiert"):
        store.index_image(image)
    assert repo.db.conn().execute("SELECT COUNT(*) FROM face_scans").fetchone()[0] == 0


def test_direct_image_delete_cascades_and_foreign_keys_are_enabled(setup):
    repo, store, _, add_image, _ = setup
    image = add_image("test.png")
    store.index_image(image)
    assert repo.db.conn().execute("PRAGMA foreign_keys").fetchone()[0] == 1
    with repo.db.tx() as c:
        c.execute("DELETE FROM images WHERE id=?", (image,))
    assert repo.db.conn().execute("SELECT COUNT(*) FROM face_scans").fetchone()[0] == 0
    assert repo.db.conn().execute("SELECT COUNT(*) FROM face_detections").fetchone()[0] == 0


def test_refuses_disabled_foreign_keys(tmp_path):
    db = Database(tmp_path / "test.sqlite")
    try:
        db.conn().execute("PRAGMA foreign_keys=OFF")
        with pytest.raises(RuntimeError, match="Fremdschlüssel"):
            FaceStore(Repository(db), SyntheticBackend())
    finally:
        db.close()


@pytest.mark.skipif(os.name != "posix", reason="POSIX-Rechteprüfung")
def test_unprotected_directory_and_hardlinked_database_are_refused(tmp_path):
    db = Database(tmp_path / "test.sqlite")
    try:
        tmp_path.chmod(0o755)
        with pytest.raises(PermissionError):
            FaceStore(Repository(db), SyntheticBackend())
        tmp_path.chmod(0o700)
        link = tmp_path / "linked.sqlite"
        os.link(db.path, link)
        with pytest.raises(PermissionError):
            FaceStore(Repository(db), SyntheticBackend())
        link.unlink()
        FaceStore(Repository(db), SyntheticBackend())
    finally:
        tmp_path.chmod(0o700)
        db.close()


def test_explicit_invalidation_and_bad_person_operations(setup):
    _, store, _, add_image, _ = setup
    image = add_image("test.png")
    store.index_image(image)
    face = store.faces_for_image(image)[0]
    person = store.create_person("first")
    store.assign(face.id, person)
    store.invalidate(image)
    assert store.confirmed_faces(person) == []
    assert store.index_image(image)
    assert face.id not in {f.id for f in store.faces_for_image(image)}
    for operation in (lambda: store.rename_person("missing", "x"),
                      lambda: store.delete_person("missing"),
                      lambda: store.merge_people(person, "missing"),
                      lambda: store.create_person("  ")):
        with pytest.raises(ValueError):
            operation()
    assert store.people() == [(person, "first")]


def test_yunet_uses_local_weights_and_hashes_configuration(tmp_path, monkeypatch):
    calls = []

    class Detector:
        def setInputSize(self, size):
            calls.append(size)

        def detect(self, image):
            return None, np.array([[0, 0, 20, 20, *([0] * 10), 0.95]], dtype=np.float32)

    class Recognizer:
        def alignCrop(self, image, row):
            return image

        def feature(self, crop):
            if crop.shape[:2] == (112, 112):
                return np.ones((1, 128), dtype=np.float32)
            return np.array([[1.0, 0.0]])

    fake = SimpleNamespace(
        __version__="test", error=RuntimeError,
        FaceDetectorYN=SimpleNamespace(create=lambda *args: Detector()),
        FaceRecognizerSF=SimpleNamespace(create=lambda *args: Recognizer()),
    )
    monkeypatch.setitem(sys.modules, "cv2", fake)
    root = tmp_path / "data"
    root.mkdir(mode=0o700)
    (root / "models").mkdir(mode=0o700)

    def imported(kind, content):
        source = tmp_path / f"{kind}.onnx"
        source.write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        path = import_face_model(source, root, kind, digest)
        register_face_model(root, path, kind, digest)
        return path

    yunet = imported("yunet", b"synthetic-detector")
    sface = imported("sface", b"synthetic-recognizer")
    model = YuNetSFace(yunet, sface)
    result = model.analyze(Image.new("RGB", (40, 40)))
    assert calls == [(40, 40)]
    assert result[0].quality == pytest.approx(0.25)
    assert "array" not in repr(result[0])
    assert model.model_hash != YuNetSFace(yunet, sface, score_threshold=0.95).model_hash
    sface.write_bytes(b"changed")
    with pytest.raises(ValueError):
        YuNetSFace(yunet, sface)
    replacement = imported("sface", b"changed")
    assert model.model_hash != YuNetSFace(yunet, replacement).model_hash
    replacement.unlink()
    with pytest.raises(FileNotFoundError):
        YuNetSFace(yunet, replacement)

@pytest.mark.parametrize("reason", ["unavailable", "changed", "too_large", "invalid_image"])
def test_image_file_error_is_classified_without_committing_scan(setup, monkeypatch, reason):
    repo, store, backend, add_image, _ = setup
    image_id = add_image("fixture.png")
    path = Path(repo.get_image(image_id)["path"])
    if reason == "unavailable":
        path.unlink()
    elif reason == "changed":
        path.write_bytes(b"changed")
    elif reason == "too_large":
        monkeypatch.setattr("visual_atlas.faces._MAX_PIXELS", 4)
    elif reason == "invalid_image":
        data = b"invalid synthetic image"
        path.write_bytes(data)
        with repo.db.tx() as c:
            c.execute("UPDATE images SET sha256=? WHERE id=?", (hashlib.sha256(data).hexdigest(), image_id))
    with pytest.raises(FaceImageError) as exc:
        store.index_image(image_id)
    assert exc.value.reason == reason
    assert str(path) not in str(exc.value)
    assert repo.db.conn().execute("SELECT COUNT(*) FROM face_scans").fetchone()[0] == 0
    assert backend.calls == 0
