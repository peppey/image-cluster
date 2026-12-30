from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from visual_atlas.api import create_app
from visual_atlas.app import AppContext
from visual_atlas.auth import hash_password
from visual_atlas.config import ConfigStore
from visual_atlas.faces import (YuNetSFace, discover_face_models, import_face_model,
                                download_face_model, face_model_download_info,
                                pinned_face_model_sha256, register_face_model,
                                selected_checksum_sha256)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def cv2_mock(monkeypatch):
    class Detector:
        @staticmethod
        def create(_framework, model_bytes, *_args):
            if model_bytes != b"yunet":
                raise ValueError("unexpected model buffer")
            return Detector()

        def detect(self, _image):
            return 0, None

    class Recognizer:
        @staticmethod
        def create(_framework, model_bytes, *_args):
            if model_bytes != b"sface":
                raise ValueError("unexpected model buffer")
            return Recognizer()

        def feature(self, _image):
            return np.ones((1, 128), dtype=np.float32)

    module = SimpleNamespace(FaceDetectorYN=Detector, FaceRecognizerSF=Recognizer,
                             __version__="test", error=ValueError)
    monkeypatch.setitem(sys.modules, "cv2", module)
    return module


def test_opencv_model_factories_parse_synthetic_byte_buffers():
    cv2 = pytest.importorskip("cv2")
    models = (
        (cv2.FaceDetectorYN.create, ("onnx", b"synthetic-invalid-onnx", b"", (320, 320))),
        (cv2.FaceRecognizerSF.create, ("onnx", b"synthetic-invalid-onnx", b"")),
    )
    for factory, args in models:
        with pytest.raises(
            cv2.error,
            match="Failed to parse onnx model from in-memory byte array",
        ):
            factory(*args)


@pytest.fixture
def private_root(ctx):
    ctx.s.root.chmod(0o700)
    (ctx.s.root / "models").chmod(0o700)
    return ctx.s.root


def select(monkeypatch, path):
    if path:
        path = Path(path)
        checksum_dir = path.parent / "checksums"
        checksum_dir.mkdir(exist_ok=True)
        checksum = checksum_dir / (path.name + ".sha256")
        checksum.write_text(f"{sha(path.read_bytes())} *{path.name}\n")
    else:
        checksum = None

    def run(*args, **kwargs):
        checksum_dialog = "--checksum" in args[0] or "--pick-checksum" in args[0]
        chosen = checksum if checksum_dialog else path
        return subprocess.CompletedProcess(args[0], 0, (str(chosen) if chosen else "") + "\n", "")

    monkeypatch.setattr("visual_atlas.api.subprocess.run", run)


def body(kind="yunet"):
    return {"kind": kind, "trusted": True}


def wait_for_face_download(client):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        response = client.get("/api/faces/models/download/status")
        assert response.headers["cache-control"] == "no-store"
        if response.json()["state"] not in ("running", "cancelling", "cleaning"):
            return response.json()
        time.sleep(0.01)
    pytest.fail("model download job did not finish")


def stub_model_download(monkeypatch, data=b"yunet", *,
                        kind="yunet", advertised_length=True, extra_chunks=()):
    import visual_atlas.faces as faces

    info = dict(faces._PINNED_FACE_DOWNLOADS[kind])
    info.update(size=len(data), url=f"https://media.githubusercontent.com/test/{kind}.onnx")
    monkeypatch.setitem(faces._PINNED_FACE_DOWNLOADS, kind, info)
    monkeypatch.setitem(faces._PINNED_MODEL_SHA256[kind], info["filename"], sha(data))
    events = {"request": None, "timeout": None}

    class Response:
        def __init__(self):
            self.headers = ({"Content-Length": str(info["size"])}
                            if advertised_length else {})
            self.chunks = [data, *extra_chunks]
            self.fp = SimpleNamespace(raw=SimpleNamespace(_sock=SimpleNamespace(
                settimeout=lambda *_: None, shutdown=lambda *_: None)))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def geturl(self):
            return info["url"]

        def read1(self, _size):
            return self.chunks.pop(0) if self.chunks else b""

    class Opener:
        def open(self, request, timeout):
            events["request"] = request
            events["timeout"] = timeout
            return Response()

    monkeypatch.setattr(faces, "build_opener", lambda *args: Opener())
    return events, info


def test_verified_open_cv_zoo_lfs_pins():
    assert pinned_face_model_sha256("yunet", "face_detection_yunet_2023mar.onnx") == (
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"  # pragma: allowlist secret
    )
    assert pinned_face_model_sha256("sface", "face_recognition_sface_2021dec.onnx") == (
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"  # pragma: allowlist secret
    )
    assert pinned_face_model_sha256("yunet", "renamed.onnx") is None


def test_selected_checksum_is_bound_to_selected_filename(tmp_path):
    model = tmp_path / "trusted-model.onnx"
    model.write_bytes(b"synthetic")
    checksum_dir = tmp_path / "checksums"
    checksum_dir.mkdir()
    checksum = checksum_dir / "trusted-model.sha256"
    checksum.write_text(f"{sha(model.read_bytes())} *{model.name}\n")
    assert selected_checksum_sha256(checksum, model) == sha(b"synthetic")
    checksum.write_text(f"{sha(b'other')} *{model.name}\n")
    assert selected_checksum_sha256(checksum, model) == sha(b"other")
    checksum.write_text(f"{sha(b'other')} *different.onnx\n")
    with pytest.raises(ValueError):
        selected_checksum_sha256(checksum, model)
    checksum.write_text(f"{sha(b'other')}  {model.name}\n{sha(b'other')}  {model.name}\n")
    with pytest.raises(ValueError):
        selected_checksum_sha256(checksum, model)
    with pytest.raises(ValueError):
        selected_checksum_sha256(tmp_path / (model.name + ".sha256"), model)


def test_selected_checksum_rejects_links(tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"model")
    checksums = tmp_path / "checksums"
    checksums.mkdir()
    target = checksums / "target.sha256"
    target.write_text(f"{sha(b'model')} *model.onnx\n")
    for name, link in (("symlink", lambda path: path.symlink_to(target)),
                       ("hardlink", lambda path: os.link(target, path))):
        path = checksums / name
        link(path)
        with pytest.raises((OSError, ValueError)):
            selected_checksum_sha256(path, model)


@pytest.mark.parametrize(("kind", "digest"), [
    ("../yunet", sha(b"yunet")),
    ("yunet/../../escape", sha(b"yunet")),
    ("yunet|sface", sha(b"yunet")),
    ("yunet", "../" + "a" * 61),
    ("yunet", "a" * 63 + "\n"),
    ("yunet", "a" * 63 + "\x00"),
    ("yunet", "g" * 64),
])
def test_import_rejects_untrusted_name_components_before_creating_files(
        kind, digest, private_root, tmp_path, cv2_mock):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    with pytest.raises(ValueError):
        import_face_model(source, private_root, kind, digest)
    assert not (private_root / "models" / "faces").exists()


def test_import_uses_generated_descriptor_relative_names(
        private_root, tmp_path, monkeypatch, cv2_mock):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    real_open, real_link = os.open, os.link
    creates, links = [], []

    def recording_open(path, flags, mode=0o777, *, dir_fd=None):
        if flags & os.O_CREAT:
            creates.append((path, flags, mode, dir_fd))
        return real_open(path, flags, mode, dir_fd=dir_fd)

    def recording_link(src, dst, *, src_dir_fd=None, dst_dir_fd=None, follow_symlinks=True):
        links.append((src, dst, src_dir_fd, dst_dir_fd, follow_symlinks))
        return real_link(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd,
                         follow_symlinks=follow_symlinks)

    monkeypatch.setattr("visual_atlas.faces.os.open", recording_open)
    monkeypatch.setattr("visual_atlas.faces.os.link", recording_link)
    target = import_face_model(source, private_root, "yunet", sha(b"yunet").upper())
    assert len(creates) == len(links) == 1
    temporary, flags, mode, directory = creates[0]
    assert re.fullmatch(r"\.face-model-[0-9a-f]{32}\.onnx", temporary)
    assert flags & os.O_EXCL and flags & os.O_NOFOLLOW
    assert mode == 0o600 and directory is not None
    src, dst, src_dir, dst_dir, follow = links[0]
    assert src == temporary and src_dir == dst_dir == directory and not follow
    assert dst == target.name
    match = re.fullmatch(r"(yunet|sface)-([0-9a-f]{64})-([0-9a-f]{32})\.onnx", dst)
    assert match and match.group(1, 2) == ("yunet", sha(b"yunet"))
    assert target.parent == private_root / "models" / "faces"
    assert target.read_bytes() == b"yunet"


def test_import_destination_collision_preserves_existing_file(
        private_root, tmp_path, monkeypatch, cv2_mock):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    monkeypatch.setattr("visual_atlas.faces.uuid.uuid4", lambda: SimpleNamespace(hex="0" * 32))
    target = import_face_model(source, private_root, "yunet", sha(b"yunet"))
    with pytest.raises(FileExistsError):
        import_face_model(source, private_root, "yunet", sha(b"yunet"))
    assert target.read_bytes() == b"yunet"
    assert list(target.parent.glob(".face-model-*.onnx")) == []


def test_import_and_loader_do_not_depend_on_procfs(
        private_root, tmp_path, monkeypatch, cv2_mock):
    real_is_dir = Path.is_dir
    monkeypatch.setattr(
        Path, "is_dir",
        lambda path: False if str(path) == "/proc/self/fd" else real_is_dir(path),
    )
    models = []
    for kind, data in (("yunet", b"yunet"), ("sface", b"sface")):
        source = tmp_path / f"{kind}.onnx"
        source.write_bytes(data)
        digest = sha(data)
        imported = import_face_model(source, private_root, kind, digest)
        register_face_model(private_root, imported, kind, digest)
        models.append(imported)
    assert YuNetSFace(*models).model_hash


@pytest.mark.parametrize(("kind", "digest", "filename"), [
    ("yunet|sface", "a" * 64, "yunet-" + "a" * 64 + "-" + "0" * 32 + ".onnx"),
    ("yunet", "a" * 63 + ")", "yunet-" + "a" * 64 + "-" + "0" * 32 + ".onnx"),
    ("yunet", "a" * 64, "../yunet-" + "a" * 64 + "-" + "0" * 32 + ".onnx"),
    ("yunet", "a" * 64, "yunet-" + "a" * 64 + "-(.*).onnx"),
    ("yunet", "a" * 64, "sface-" + "a" * 64 + "-" + "0" * 32 + ".onnx"),
    ("yunet", "a" * 64, "yunet-" + "b" * 64 + "-" + "0" * 32 + ".onnx"),
])
def test_register_rejects_regex_and_path_metacharacters(
        kind, digest, filename, private_root):
    model = private_root / "models" / "faces" / filename
    with pytest.raises(ValueError):
        register_face_model(private_root, model, kind, digest)
    assert not (private_root / "models" / "faces").exists()


def test_import_replacement_and_activation_integrity(ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    client = TestClient(create_app(ctx))
    yunet = tmp_path / "chosen.onnx"
    yunet.write_bytes(b"yunet")
    select(monkeypatch, yunet)
    response = client.post("/api/faces/models/import", json=body())
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    first = Path(ctx.config.face_yunet_path)
    assert first.read_bytes() == b"yunet"
    assert first.stat().st_mode & 0o777 == 0o600
    assert first.parent.stat().st_mode & 0o777 == 0o700
    assert str(yunet) not in response.text

    sface = tmp_path / "other.onnx"
    sface.write_bytes(b"sface")
    select(monkeypatch, sface)
    assert client.post("/api/faces/models/import", json=body("sface")).status_code == 200
    second = Path(ctx.config.face_sface_path)
    YuNetSFace(first, second)
    first.write_bytes(b"altered")
    with pytest.raises(ValueError):
        YuNetSFace(first, second)
    first.write_bytes(b"yunet")

    select(monkeypatch, yunet)
    assert client.post("/api/faces/models/import", json=body()).status_code == 200
    assert Path(ctx.config.face_yunet_path) != first
    assert first.read_bytes() == b"yunet"


def test_pinned_model_import_skips_checksum_dialog(
        ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    source = tmp_path / "face_detection_yunet_2023mar.onnx"
    source.write_bytes(b"yunet")
    monkeypatch.setattr(
        "visual_atlas.faces.pinned_face_model_sha256",
        lambda kind, filename: sha(b"yunet")
        if (kind, filename) == ("yunet", source.name) else None,
    )

    def run(args, **kwargs):
        assert "--checksum" not in args and "--pick-checksum" not in args
        return subprocess.CompletedProcess(args, 0, str(source) + "\n", "")

    monkeypatch.setattr("visual_atlas.api.subprocess.run", run)
    response = TestClient(create_app(ctx)).post("/api/faces/models/import", json=body())
    assert response.status_code == 200
    assert Path(ctx.config.face_yunet_path).read_bytes() == b"yunet"


def test_failed_import_never_replaces_configured_model(ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    client = TestClient(create_app(ctx))
    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    select(monkeypatch, source)
    assert client.post("/api/faces/models/import", json=body()).status_code == 200
    previous = Path(ctx.config.face_yunet_path)
    source.write_bytes(b"sface")
    for request in (body(), body()):
        response = client.post("/api/faces/models/import", json=request)
        assert response.status_code == 400
        assert "unexpected model buffer" not in response.text and str(source) not in response.text
        assert Path(ctx.config.face_yunet_path) == previous
        assert previous.read_bytes() == b"yunet"
    source.write_bytes(b"yunet")
    monkeypatch.setattr(ctx.store, "save", lambda: (_ for _ in ()).throw(OSError("secret")))
    response = client.post("/api/faces/models/import", json=body())
    assert response.status_code == 400 and "secret" not in response.text
    assert Path(ctx.config.face_yunet_path) == previous and previous.exists()


def test_import_rejects_checksum_for_another_filename(
        ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    client = TestClient(create_app(ctx))
    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    checksum_dir = tmp_path / "checksums"
    checksum_dir.mkdir()
    checksum = checksum_dir / "source.sha256"
    checksum.write_text(f"{sha(b'yunet')} *different-model.onnx\n")
    results = [str(source) + "\n", str(checksum) + "\n"]
    monkeypatch.setattr(
        "visual_atlas.api.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, results.pop(0), ""),
    )
    response = client.post("/api/faces/models/import", json=body())
    assert response.status_code == 400
    assert "different-model" not in response.text and str(tmp_path) not in response.text
    assert ctx.config.face_yunet_path is None
    assert not (private_root / "models" / "faces").exists()


def test_cancel_invalid_body_and_native_failure(ctx, private_root, monkeypatch):
    client = TestClient(create_app(ctx))
    select(monkeypatch, "")
    assert client.post("/api/faces/models/import", json=body()).json() == {"cancelled": True}
    for request in ({**body(), "path": "/etc/passwd"}, {**body(), "trusted": False},
                    {**body(), "trusted": 1},
                    {**body(), "expected_sha256": "z" * 64}):
        response = client.post("/api/faces/models/import", json=request)
        assert response.status_code in (400, 422)
        assert response.headers["cache-control"] == "no-store"
    monkeypatch.setattr("visual_atlas.api.subprocess.run", lambda *a, **k:
                        (_ for _ in ()).throw(OSError("secret")))
    response = client.post("/api/faces/models/import", json=body())
    assert response.status_code == 400 and "secret" not in response.text
    assert ctx.config.face_yunet_path is None


def test_symlinks_hardlinks_private_directories_and_bounds(private_root, tmp_path, cv2_mock, monkeypatch):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    link = tmp_path / "link.onnx"
    link.symlink_to(source)
    with pytest.raises((OSError, ValueError)):
        import_face_model(link, private_root, "yunet", sha(b"yunet"))
    alias = tmp_path / "alias.onnx"
    os.link(source, alias)
    with pytest.raises(ValueError):
        import_face_model(source, private_root, "yunet", sha(b"yunet"))
    alias.unlink()
    parent = tmp_path / "linked-dir"
    parent.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises((OSError, ValueError)):
        import_face_model(parent / source.name, private_root, "yunet", sha(b"yunet"))
    private_root.chmod(0o755)
    with pytest.raises(ValueError):
        import_face_model(source, private_root, "yunet", sha(b"yunet"))
    private_root.chmod(0o700)
    monkeypatch.setattr("visual_atlas.faces._MAX_FILE_BYTES", 4)
    with pytest.raises(ValueError):
        import_face_model(source, private_root, "yunet", sha(b"yunet"))


def test_destination_symlink_and_tampering(ctx, private_root, tmp_path, cv2_mock):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    outside = tmp_path / "outside"
    outside.mkdir()
    (private_root / "models" / "faces").symlink_to(outside, target_is_directory=True)
    with pytest.raises((OSError, ValueError)):
        import_face_model(source, private_root, "yunet", sha(b"yunet"))
    assert not list(outside.iterdir())


def test_missing_opencv_fails_closed(private_root, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    with pytest.raises(ImportError):
        import_face_model(source, private_root, "yunet", sha(b"yunet"))
    assert not (private_root / "models" / "faces").exists()


def test_private_root_allows_readable_but_not_writable_models_dir(
        ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    models = private_root / "models"
    models.chmod(0o755)
    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    select(monkeypatch, source)
    client = TestClient(create_app(ctx))
    assert client.post("/api/faces/models/import", json=body()).status_code == 200
    assert models.stat().st_mode & 0o777 == 0o755
    assert discover_face_models(private_root)["yunet"] == ctx.config.face_yunet_path
    models.chmod(0o775)
    assert discover_face_models(private_root)["yunet"] is None
    assert client.post("/api/faces/models/import", json=body()).status_code == 400
    assert models.stat().st_mode & 0o777 == 0o775


def test_source_changed_during_copy_is_rejected(private_root, tmp_path, monkeypatch, cv2_mock):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    original_read = os.read
    modified = False

    def racing_read(fd, size):
        nonlocal modified
        data = original_read(fd, size)
        if data and not modified:
            modified = True
            source.write_bytes(b"sface")
        return data

    monkeypatch.setattr("visual_atlas.faces.os.read", racing_read)
    with pytest.raises(ValueError):
        import_face_model(source, private_root, "yunet", sha(b"yunet"))
    assert not (private_root / "models" / "faces").exists()


def test_imported_model_hardlink_rejected_on_activation(private_root, tmp_path, cv2_mock):
    yunet = tmp_path / "yunet.onnx"
    sface = tmp_path / "sface.onnx"
    yunet.write_bytes(b"yunet")
    sface.write_bytes(b"sface")
    imported_yunet = import_face_model(yunet, private_root, "yunet", sha(b"yunet"))
    imported_sface = import_face_model(sface, private_root, "sface", sha(b"sface"))
    os.link(imported_yunet, tmp_path / "extra-link")
    with pytest.raises(ValueError):
        YuNetSFace(imported_yunet, imported_sface)


def test_imported_digest_is_checked_after_restart(ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    client = TestClient(create_app(ctx))
    for kind, data in (("yunet", b"yunet"), ("sface", b"sface")):
        source = tmp_path / f"{kind}.onnx"
        source.write_bytes(data)
        select(monkeypatch, source)
        assert client.post("/api/faces/models/import", json=body(kind)).status_code == 200
    assert client.put("/api/faces/settings", json={"enabled": True}).status_code == 200
    model = Path(ctx.config.face_yunet_path)
    ctx.close()
    model.write_bytes(b"tampered")
    restarted = AppContext(ConfigStore(tmp_path / "cfg"))
    try:
        result = TestClient(create_app(restarted)).get("/api/people")
        assert result.status_code == 400
        assert str(model) not in result.text
    finally:
        restarted.close()


def test_lan_and_origin_blocked_before_dialog(ctx, private_root, monkeypatch):
    monkeypatch.setattr("visual_atlas.api.subprocess.run",
                        lambda *a, **k: pytest.fail("dialog must not run"))
    ctx.config.lan_password_hash = hash_password("synthetic LAN password")
    client = TestClient(create_app(ctx, lan_enabled=True, allowed_hosts=["atlas.test"]),
                        base_url="https://atlas.test", client=("192.168.1.25", 1234))
    response = client.post("/api/faces/models/import", json=body(),
                           headers={"origin": "https://atlas.test"})
    assert response.status_code == 403
    assert response.headers["cache-control"] == "no-store"
    local = TestClient(create_app(ctx))
    assert local.post("/api/faces/models/import", json=body(),
                      headers={"origin": "https://evil.test"}).status_code == 403


def test_all_download_endpoints_are_lan_blocked_and_start_no_network(
        ctx, private_root, monkeypatch):
    import visual_atlas.faces as faces

    ctx.config.lan_password_hash = "configured"
    remote = TestClient(create_app(ctx, lan_enabled=True, allowed_hosts=["atlas.test"]),
                        base_url="https://atlas.test",
                        client=("192.168.1.25", 1234))
    monkeypatch.setattr(faces, "build_opener",
                        lambda *_args: pytest.fail("LAN download must not start network"))
    for method, path, kwargs in (
            ("post", "/api/faces/models/download",
             {"json": {"kind": "yunet", "consent": True},
              "headers": {"origin": "https://atlas.test"}}),
            ("get", "/api/faces/models/download/status", {}),
            ("post", "/api/faces/models/download/cancel", {})):
        response = getattr(remote, method)(path, **kwargs)
        assert response.status_code == 403
        assert response.headers["cache-control"] == "no-store"


def test_settings_cannot_replace_paths_but_preserves_legacy(ctx, private_root, tmp_path, monkeypatch):
    class Backend:
        def __init__(self, *_args):
            self.model_hash = "legacy"

    monkeypatch.setattr("visual_atlas.faces.YuNetSFace", Backend)
    ctx.config.face_yunet_path = str(tmp_path / "legacy-yunet.onnx")
    ctx.config.face_sface_path = str(tmp_path / "legacy-sface.onnx")
    client = TestClient(create_app(ctx))
    response = client.put("/api/faces/settings", json={
        "enabled": True, "yunet_path": str(tmp_path / "arbitrary.onnx"),
        "sface_path": ctx.config.face_sface_path,
    })
    assert response.status_code == 400
    assert not ctx.config.face_enabled
    assert ctx.config.face_yunet_path.endswith("legacy-yunet.onnx")
    result = client.put("/api/faces/settings", json={"enabled": True})
    assert result.status_code == 400
    assert "importieren" in result.json()["error"]["message"]
    assert not ctx.config.face_enabled
    assert ctx.config.face_yunet_path.endswith("legacy-yunet.onnx")


def test_enabled_legacy_configuration_requires_and_allows_sequential_reimport(
        ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    ctx.config.face_yunet_path = str(tmp_path / "legacy-yunet.onnx")
    ctx.config.face_sface_path = str(tmp_path / "legacy-sface.onnx")
    ctx.config.face_enabled = True
    ctx.store.save()
    client = TestClient(create_app(ctx))
    result = client.get("/api/people")
    assert result.status_code == 400 and "importieren" in result.text
    assert str(tmp_path) not in result.text
    for kind in ("yunet", "sface"):
        source = tmp_path / f"{kind}.onnx"
        source.write_bytes(kind.encode())
        select(monkeypatch, source)
        assert client.post("/api/faces/models/import", json=body(kind)).status_code == 200
        assert ctx.config.face_enabled
        if kind == "yunet":
            assert ctx.config.face_sface_path.endswith("legacy-sface.onnx")
            assert client.get("/api/people").status_code == 400
    assert client.get("/api/people").status_code == 200
    saved = ConfigStore(tmp_path / "cfg").config
    assert saved.face_enabled and saved.face_yunet_path == ctx.config.face_yunet_path


@pytest.mark.parametrize("attack", ["missing", "corrupt", "symlink", "hardlink"])
def test_backend_reload_rejects_modified_registration(
        attack, ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    client = TestClient(create_app(ctx))
    for kind in ("yunet", "sface"):
        source = tmp_path / f"{kind}.onnx"
        source.write_bytes(kind.encode())
        select(monkeypatch, source)
        assert client.post("/api/faces/models/import", json=body(kind)).status_code == 200
    assert client.put("/api/faces/settings", json={"enabled": True}).status_code == 200
    paths = (Path(ctx.config.face_yunet_path), Path(ctx.config.face_sface_path))
    ctx.close()
    record = next(paths[0].parent.glob(".trust-yunet-*.json"))
    if attack == "missing":
        record.unlink()
    elif attack == "corrupt":
        record.write_text("{}")
    elif attack == "symlink":
        moved = tmp_path / "record"
        record.rename(moved)
        record.symlink_to(moved)
    else:
        os.link(record, tmp_path / "record")
    with pytest.raises((OSError, ValueError)):
        YuNetSFace(*paths)
    restarted = AppContext(ConfigStore(tmp_path / "cfg"))
    try:
        result = TestClient(create_app(restarted)).get("/api/people")
        assert result.status_code == 400
        assert "importieren" in result.text and str(tmp_path) not in result.text
        assert restarted.config.face_enabled
        assert restarted.config.face_yunet_path == str(paths[0])
    finally:
        restarted.close()


def test_unregistered_model_names_do_not_trigger_backend(
        private_root, tmp_path, monkeypatch, cv2_mock):
    models = private_root / "models" / "faces"
    models.mkdir(mode=0o700)
    paths = tuple(models / f"{kind}-{sha(kind.encode())}-{'a' * 32}.onnx"
                  for kind in ("yunet", "sface"))
    for path, data in zip(paths, (b"yunet", b"sface")):
        path.write_bytes(data)
        path.chmod(0o600)
    monkeypatch.setattr("visual_atlas.faces._check_model_type",
                        lambda *_: pytest.fail("unregistered ONNX must not be loaded"))
    with pytest.raises(ValueError):
        YuNetSFace(*paths)


def test_legacy_paths_are_checked_before_backend_constructor(
        ctx, private_root, tmp_path, monkeypatch):
    for kind in ("yunet", "sface"):
        source = tmp_path / f"legacy-{kind}.onnx"
        source.write_bytes(kind.encode())
        setattr(ctx.config, f"face_{kind}_path", str(source))
    ctx.config.face_enabled = True
    monkeypatch.setattr("visual_atlas.faces.YuNetSFace",
                        lambda *_: pytest.fail("unregistered backend must not be constructed"))
    response = TestClient(create_app(ctx)).get("/api/people")
    assert response.status_code == 400
    assert "importieren" in response.text and str(tmp_path) not in response.text
    assert ctx.config.face_enabled


def test_backend_validates_both_registrations_before_model_parsing(
        ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    select(monkeypatch, source)
    assert TestClient(create_app(ctx)).post("/api/faces/models/import", json=body()).status_code == 200
    yunet = Path(ctx.config.face_yunet_path)
    sface = yunet.parent / f"sface-{sha(b'sface')}-{'a' * 32}.onnx"
    sface.write_bytes(b"sface")
    sface.chmod(0o600)
    monkeypatch.setattr("visual_atlas.faces._check_model_type",
                        lambda *_: pytest.fail("unregistered pair must not reach OpenCV"))
    with pytest.raises(ValueError):
        YuNetSFace(yunet, sface)


@pytest.mark.parametrize("attack", ["model", "model-link", "model-symlink", "record", "permissions"])
def test_cached_backend_is_invalidated_after_model_or_trust_change(
        attack, ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    client = TestClient(create_app(ctx))
    for kind in ("yunet", "sface"):
        source = tmp_path / f"{kind}.onnx"
        source.write_bytes(kind.encode())
        select(monkeypatch, source)
        assert client.post("/api/faces/models/import", json=body(kind)).status_code == 200
    assert client.put("/api/faces/settings", json={"enabled": True}).status_code == 200
    assert client.get("/api/people").status_code == 200
    model = Path(ctx.config.face_yunet_path)
    if attack == "model":
        model.write_bytes(b"tampered")
    elif attack == "model-link":
        os.link(model, tmp_path / "model-link")
    elif attack == "model-symlink":
        moved = tmp_path / "model-moved"
        model.rename(moved)
        model.symlink_to(moved)
    elif attack == "record":
        next(model.parent.glob(".trust-yunet-*.json")).unlink()
    else:
        (private_root / "models").chmod(0o775)
    response = client.get("/api/people")
    assert response.status_code == 400
    assert "importieren" in response.text and str(tmp_path) not in response.text
    assert ctx.s._face_store is None
    assert ctx.config.face_enabled and ctx.config.face_yunet_path == str(model)


def test_registered_backend_hash_covers_model_configuration(
        ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    client = TestClient(create_app(ctx))
    for kind in ("yunet", "sface"):
        source = tmp_path / f"{kind}.onnx"
        source.write_bytes(kind.encode())
        select(monkeypatch, source)
        assert client.post("/api/faces/models/import", json=body(kind)).status_code == 200
    paths = (Path(ctx.config.face_yunet_path), Path(ctx.config.face_sface_path))
    assert YuNetSFace(*paths).model_hash != YuNetSFace(*paths, score_threshold=0.95).model_hash


def test_registered_models_are_rediscovered_after_restart_and_can_be_enabled(
        ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    client = TestClient(create_app(ctx))
    expected = {}
    for kind in ("yunet", "sface"):
        source = tmp_path / f"{kind}.onnx"
        source.write_bytes(kind.encode())
        select(monkeypatch, source)
        assert client.post("/api/faces/models/import", json=body(kind)).status_code == 200
        expected[kind] = getattr(ctx.config, f"face_{kind}_path")
    ctx.config.face_yunet_path = ctx.config.face_sface_path = None
    ctx.store.save()
    ctx.close()
    restarted = AppContext(ConfigStore(tmp_path / "cfg"))
    try:
        new_client = TestClient(create_app(restarted))
        settings = new_client.get("/api/faces/settings").json()
        assert settings["yunet_path"] == expected["yunet"]
        assert settings["sface_path"] == expected["sface"]
        assert restarted.config.face_yunet_path is None
        result = new_client.put("/api/faces/settings", json={
            "enabled": True, "yunet_path": settings["yunet_path"], "sface_path": settings["sface_path"],
        })
        assert result.status_code == 200
        assert restarted.config.face_yunet_path == expected["yunet"]
        assert restarted.config.face_sface_path == expected["sface"]
    finally:
        restarted.close()


def test_discovery_rechecks_records_model_type_integrity_and_permissions(
        ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    select(monkeypatch, source)
    assert TestClient(create_app(ctx)).post("/api/faces/models/import", json=body()).status_code == 200
    model = Path(ctx.config.face_yunet_path)
    record = next(model.parent.glob(".trust-yunet-*.json"))
    original_record = record.read_bytes()
    assert record.stat().st_mode & 0o777 == 0o600
    assert discover_face_models(private_root)["yunet"] == str(model)
    model.write_bytes(b"sface")
    assert discover_face_models(private_root)["yunet"] is None
    model.write_bytes(b"yunet")
    model.chmod(0o644)
    assert discover_face_models(private_root)["yunet"] is None
    model.chmod(0o600)
    record.chmod(0o644)
    assert discover_face_models(private_root)["yunet"] is None
    record.chmod(0o600)
    record.write_text(json.dumps({"kind": "yunet", "file": "../escape.onnx", "sha256": sha(b"yunet")}))
    assert discover_face_models(private_root)["yunet"] is None
    record.write_bytes(original_record)
    monkeypatch.setitem(sys.modules, "cv2", None)
    assert discover_face_models(private_root)["yunet"] is None


@pytest.mark.parametrize("attacked", ["record-symlink", "record-hardlink", "model-symlink", "model-hardlink"])
def test_discovery_rejects_linked_records_and_models(
        attacked, ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    select(monkeypatch, source)
    assert TestClient(create_app(ctx)).post("/api/faces/models/import", json=body()).status_code == 200
    model = Path(ctx.config.face_yunet_path)
    record = next(model.parent.glob(".trust-yunet-*.json"))
    target = record if attacked.startswith("record") else model
    alias = tmp_path / "alias"
    if attacked.endswith("symlink"):
        target.rename(alias)
        target.symlink_to(alias)
    else:
        os.link(target, alias)
    assert discover_face_models(private_root)["yunet"] is None


def test_registry_update_failure_preserves_working_configuration(
        ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    select(monkeypatch, source)
    client = TestClient(create_app(ctx))
    assert client.post("/api/faces/models/import", json=body()).status_code == 200
    previous = ctx.config.face_yunet_path
    records = set((private_root / "models" / "faces").glob(".trust-*.json"))
    original_link = os.link

    def failing_link(src, dst, *args, **kwargs):
        if str(dst).startswith(".trust-"):
            raise OSError("private error")
        return original_link(src, dst, *args, **kwargs)

    monkeypatch.setattr("visual_atlas.faces.os.link", failing_link)
    response = client.post("/api/faces/models/import", json=body())
    assert response.status_code == 400
    assert "private error" not in response.text
    assert ctx.config.face_yunet_path == previous
    assert ConfigStore(tmp_path / "cfg").config.face_yunet_path == previous
    assert set((private_root / "models" / "faces").glob(".trust-*.json")) == records
    assert discover_face_models(private_root)["yunet"] == previous


def test_config_save_failure_removes_new_registry_entry(
        ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    select(monkeypatch, source)
    client = TestClient(create_app(ctx))
    assert client.post("/api/faces/models/import", json=body()).status_code == 200
    previous = ctx.config.face_yunet_path
    records = set((private_root / "models" / "faces").glob(".trust-*.json"))
    monkeypatch.setattr(ctx.store, "save", lambda: (_ for _ in ()).throw(OSError("secret")))
    assert client.post("/api/faces/models/import", json=body()).status_code == 400
    assert ctx.config.face_yunet_path == previous
    assert ConfigStore(tmp_path / "cfg").config.face_yunet_path == previous
    assert set((private_root / "models" / "faces").glob(".trust-*.json")) == records


def test_failed_registry_cleanup_still_preserves_existing_configuration(
        ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    select(monkeypatch, source)
    client = TestClient(create_app(ctx))
    assert client.post("/api/faces/models/import", json=body()).status_code == 200
    previous = ctx.config.face_yunet_path
    monkeypatch.setattr(ctx.store, "save", lambda: (_ for _ in ()).throw(OSError("secret")))
    monkeypatch.setattr("visual_atlas.faces.discard_face_registration",
                        lambda *_: (_ for _ in ()).throw(OSError("secret")))
    assert client.post("/api/faces/models/import", json=body()).status_code == 400
    assert ctx.config.face_yunet_path == previous
    assert client.get("/api/faces/settings").json()["yunet_path"] == previous


def test_registry_fsync_failure_keeps_previous_model(
        ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    import stat

    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    select(monkeypatch, source)
    client = TestClient(create_app(ctx))
    assert client.post("/api/faces/models/import", json=body()).status_code == 200
    previous = ctx.config.face_yunet_path
    records = set((private_root / "models" / "faces").glob(".trust-*.json"))
    original_fsync = os.fsync

    def failing_directory_fsync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError("secret")
        original_fsync(fd)

    monkeypatch.setattr("visual_atlas.faces.os.fsync", failing_directory_fsync)
    assert client.post("/api/faces/models/import", json=body()).status_code == 400
    assert ctx.config.face_yunet_path == previous
    assert set((private_root / "models" / "faces").glob(".trust-*.json")) == records


def test_discovery_rejects_model_changed_during_type_check(
        ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    select(monkeypatch, source)
    assert TestClient(create_app(ctx)).post("/api/faces/models/import", json=body()).status_code == 200
    model = Path(ctx.config.face_yunet_path)
    monkeypatch.setattr("visual_atlas.faces._check_model_type",
                        lambda *_: model.write_bytes(b"sface"))
    assert discover_face_models(private_root)["yunet"] is None


def test_discovery_never_promotes_unregistered_models(
        ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    unregistered = import_face_model(source, private_root, "yunet", sha(b"yunet"))
    assert discover_face_models(private_root)["yunet"] is None
    select(monkeypatch, source)
    assert TestClient(create_app(ctx)).post("/api/faces/models/import", json=body()).status_code == 200
    assert discover_face_models(private_root)["yunet"] == ctx.config.face_yunet_path
    assert discover_face_models(private_root)["yunet"] != str(unregistered)


def test_discovery_rejects_oversized_and_duplicate_key_records(
        ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    select(monkeypatch, source)
    assert TestClient(create_app(ctx)).post("/api/faces/models/import", json=body()).status_code == 200
    record = next((private_root / "models" / "faces").glob(".trust-yunet-*.json"))
    record.write_text("x" * 2048)
    assert discover_face_models(private_root)["yunet"] is None
    record.write_text('{"kind":"yunet","kind":"sface","file":"x","sha256":"x"}')
    assert discover_face_models(private_root)["yunet"] is None


def test_registration_limit_fails_without_losing_previous_settings(
        ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    select(monkeypatch, source)
    client = TestClient(create_app(ctx))
    assert client.post("/api/faces/models/import", json=body()).status_code == 200
    previous = ctx.config.face_yunet_path
    monkeypatch.setattr("visual_atlas.faces._MAX_TRUST_RECORDS", 1)
    assert client.post("/api/faces/models/import", json=body()).status_code == 400
    assert ctx.config.face_yunet_path == previous
    assert discover_face_models(private_root)["yunet"] == previous


def test_discovery_checks_type_not_just_registered_hash(
        ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    select(monkeypatch, source)
    assert TestClient(create_app(ctx)).post("/api/faces/models/import", json=body()).status_code == 200
    directory = private_root / "models" / "faces"
    record = next(directory.glob(".trust-yunet-*.json"))
    wrong_name = f"yunet-{sha(b'sface')}-{'a' * 32}.onnx"
    wrong = directory / wrong_name
    wrong.write_bytes(b"sface")
    wrong.chmod(0o600)
    record.write_text(json.dumps({"kind": "yunet", "file": wrong_name, "sha256": sha(b"sface")}))
    assert discover_face_models(private_root)["yunet"] is None


def test_existing_configured_path_has_priority_over_discovery(
        ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    select(monkeypatch, source)
    client = TestClient(create_app(ctx))
    assert client.post("/api/faces/models/import", json=body()).status_code == 200
    legacy = str(tmp_path / "legacy.onnx")
    ctx.config.face_yunet_path = legacy
    assert client.get("/api/faces/settings").json()["yunet_path"] == legacy
    assert ctx.config.face_yunet_path == legacy


def test_pinned_download_manifest_matches_official_lfs_metadata():
    manifest = face_model_download_info()
    assert manifest["yunet"] == {
        "filename": "face_detection_yunet_2023mar.onnx",
        "version": "2023mar", "size": 232589, "license": "MIT",
        "attribution": "YuNet, Copyright 2020 Shiqi Yu",
        "commit": "48b10fa505aeb51fbd127fc60a5c660040e823b7",
    }
    assert manifest["sface"] == {
        "filename": "face_recognition_sface_2021dec.onnx",
        "version": "2021dec", "size": 38696353, "license": "Apache-2.0",
        "attribution": "SFace, contributed by Yaoyao Zhong",
        "commit": "48b10fa505aeb51fbd127fc60a5c660040e823b7",
    }


def test_download_streams_into_private_registry_and_checks_pinned_digest(
        private_root, monkeypatch, cv2_mock):
    events, _info = stub_model_download(monkeypatch)
    progress = []
    target = download_face_model(
        private_root, "yunet", cancelled=threading.Event(),
        progress=lambda received, total: progress.append((received, total)))
    assert target.read_bytes() == b"yunet"
    assert target.stat().st_mode & 0o777 == 0o600
    assert target.parent.stat().st_mode & 0o777 == 0o700
    assert progress == [(0, 5), (5, 5)]
    assert events["request"].data is None
    assert events["request"].get_header("Accept-encoding") == "identity"
    assert events["timeout"] == 10
    assert not list(target.parent.glob(".face-download-*"))
    assert discover_face_models(private_root)["yunet"] is None


@pytest.mark.parametrize("body,digest_ok,should_fail", [
    (b"yunet", True, False),
    (b"yune", True, True),
    (b"yunet", False, True),
], ids=["complete-fixed-length", "truncated-fixed-length", "wrong-digest"])
def test_download_stdlib_http_response_fixed_length_socketpair(
        private_root, monkeypatch, cv2_mock, body, digest_ok, should_fail):
    import visual_atlas.faces as faces

    expected_url = faces._PINNED_FACE_DOWNLOADS["yunet"]["url"]
    monkeypatch.setitem(faces._PINNED_FACE_DOWNLOADS, "yunet", {
        **faces._PINNED_FACE_DOWNLOADS["yunet"], "size": 5,
    })
    monkeypatch.setitem(faces._PINNED_MODEL_SHA256["yunet"],
                        faces._PINNED_FACE_DOWNLOADS["yunet"]["filename"],
                        sha(b"yunet") if digest_ok else sha(b"wrong"))
    server_socket, client_socket = socket.socketpair()
    body_to_send = b"yunet" if body == b"yunet" else body

    def serve():
        try:
            server_socket.sendall(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Length: 5\r\n"
                b"Connection: close\r\n"
                b"\r\n" + body_to_send)
        finally:
            server_socket.close()

    server_thread = threading.Thread(target=serve, daemon=True)
    server_thread.start()
    response = http.client.HTTPResponse(client_socket, method="GET")
    response.begin()
    response.geturl = lambda: expected_url
    client_socket.close()

    class Opener:
        def open(self, _request, timeout):
            assert timeout > 0
            return response

    monkeypatch.setattr(faces, "build_opener", lambda *_args: Opener())
    try:
        if should_fail:
            with pytest.raises(ValueError):
                download_face_model(private_root, "yunet",
                                    cancelled=threading.Event(),
                                    progress=lambda *_: None)
        else:
            target = download_face_model(private_root, "yunet",
                                         cancelled=threading.Event(),
                                         progress=lambda *_: None)
            assert target.read_bytes() == b"yunet"
            assert target.stat().st_mode & 0o777 == 0o600
    finally:
        response.close()
        server_thread.join(2)
    directory = private_root / "models" / "faces"
    assert not list(directory.glob(".face-download-*.onnx"))
    if should_fail:
        assert not list(directory.glob("yunet-*.onnx"))


def test_download_digest_size_and_model_type_failures_clean_temporary_files(
        private_root, monkeypatch, cv2_mock):
    import visual_atlas.faces as faces

    _events, info = stub_model_download(monkeypatch)
    monkeypatch.setitem(faces._PINNED_MODEL_SHA256["yunet"], info["filename"], sha(b"other"))
    with pytest.raises(ValueError):
        download_face_model(private_root, "yunet", cancelled=threading.Event(),
                            progress=lambda *_: None)
    directory = private_root / "models" / "faces"
    assert not list(directory.glob(".face-download-*"))
    assert not list(directory.glob("yunet-*.onnx"))

    stub_model_download(monkeypatch, extra_chunks=(b"!",))
    with pytest.raises(ValueError):
        download_face_model(private_root, "yunet", cancelled=threading.Event(),
                            progress=lambda *_: None)
    assert not list(directory.glob(".face-download-*"))

    stub_model_download(monkeypatch, data=b"sface")
    with pytest.raises(ValueError):
        download_face_model(private_root, "yunet", cancelled=threading.Event(),
                            progress=lambda *_: None)
    assert not list(directory.glob(".face-download-*"))


def test_download_timeout_and_cancel_remove_partial_files(private_root, monkeypatch, cv2_mock):
    import visual_atlas.faces as faces

    stub_model_download(monkeypatch)

    class TimeoutOpener:
        def open(self, *_args, **_kwargs):
            raise TimeoutError

    monkeypatch.setattr(faces, "build_opener", lambda *_args: TimeoutOpener())
    with pytest.raises(TimeoutError):
        download_face_model(private_root, "yunet", cancelled=threading.Event(),
                            progress=lambda *_: None)
    directory = private_root / "models" / "faces"
    assert not list(directory.glob(".face-download-*.onnx"))

    cancelled = threading.Event()

    class CancelResponse:
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def __init__(self):
            self.fp = SimpleNamespace(raw=SimpleNamespace(_sock=SimpleNamespace(
                settimeout=lambda *_: None, shutdown=lambda *_: None)))

        def geturl(self):
            return faces._PINNED_FACE_DOWNLOADS["yunet"]["url"]

        def read1(self, _size):
            cancelled.set()
            return b"yunet"

    class CancelOpener:
        def open(self, *_args, **_kwargs):
            return CancelResponse()

    monkeypatch.setattr(faces, "build_opener", lambda *_args: CancelOpener())
    with pytest.raises(faces.FaceModelDownloadCancelled):
        download_face_model(private_root, "yunet", cancelled=cancelled,
                            progress=lambda *_: None)
    assert not list(directory.glob(".face-download-*.onnx"))


@pytest.mark.parametrize("late_chunk", [b"", b"yunet"], ids=["late-eof", "late-data"])
def test_download_absolute_deadline_interrupts_slow_read(
        private_root, monkeypatch, cv2_mock, late_chunk):
    import visual_atlas.faces as faces

    stub_model_download(monkeypatch)
    monkeypatch.setattr(faces, "_FACE_DOWNLOAD_TIMEOUT", 0.05)
    entered = threading.Event()
    released = threading.Event()
    result = []

    class Socket:
        def settimeout(self, _timeout):
            pass

        def shutdown(self, _how):
            released.set()

    class SlowResponse:
        headers = {}

        def __init__(self):
            self.fp = SimpleNamespace(raw=SimpleNamespace(_sock=Socket()))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def geturl(self):
            return faces._PINNED_FACE_DOWNLOADS["yunet"]["url"]

        def read1(self, _size):
            entered.set()
            assert released.wait(2)
            return late_chunk

    class SlowOpener:
        def open(self, *_args, **_kwargs):
            return SlowResponse()

    monkeypatch.setattr(faces, "build_opener", lambda *_args: SlowOpener())

    def download():
        try:
            download_face_model(private_root, "yunet", cancelled=threading.Event(),
                                progress=lambda *_: None)
        except Exception as exc:
            result.append(exc)

    worker = threading.Thread(target=download)
    worker.start()
    assert entered.wait(2)
    worker.join(2)
    assert not worker.is_alive()
    assert len(result) == 1 and isinstance(result[0], TimeoutError)
    directory = private_root / "models" / "faces"
    assert not list(directory.glob(".face-download-*.onnx"))
    assert not list(directory.glob("yunet-*.onnx"))


def test_download_cancel_interrupts_blocked_read_before_cleanup(
        private_root, monkeypatch, cv2_mock):
    import visual_atlas.faces as faces

    stub_model_download(monkeypatch)
    entered = threading.Event()
    released = threading.Event()
    cancelled = threading.Event()
    result = []

    class Socket:
        def settimeout(self, _timeout):
            pass

        def shutdown(self, _how):
            released.set()

    class SlowResponse:
        headers = {}

        def __init__(self):
            self.fp = SimpleNamespace(raw=SimpleNamespace(_sock=Socket()))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def geturl(self):
            return faces._PINNED_FACE_DOWNLOADS["yunet"]["url"]

        def read1(self, _size):
            entered.set()
            assert released.wait(2)
            return b"yunet"

    class SlowOpener:
        def open(self, *_args, **_kwargs):
            return SlowResponse()

    monkeypatch.setattr(faces, "build_opener", lambda *_args: SlowOpener())

    def download():
        try:
            download_face_model(private_root, "yunet", cancelled=cancelled,
                                progress=lambda *_: None)
        except Exception as exc:
            result.append(exc)

    worker = threading.Thread(target=download)
    worker.start()
    assert entered.wait(2)
    cancelled.set()
    worker.join(2)
    assert not worker.is_alive()
    assert len(result) == 1 and isinstance(result[0], faces.FaceModelDownloadCancelled)
    directory = private_root / "models" / "faces"
    assert not list(directory.glob(".face-download-*.onnx"))
    assert not list(directory.glob("yunet-*.onnx"))


@pytest.mark.parametrize("interrupt", ["cancel", "deadline"])
def test_download_interrupts_slow_dns_without_network_or_temp_leak(
        private_root, monkeypatch, cv2_mock, interrupt):
    import visual_atlas.faces as faces

    if interrupt == "deadline":
        monkeypatch.setattr(faces, "_FACE_DOWNLOAD_TIMEOUT", 0.05)
    resolver_entered = threading.Event()
    resolver_release = threading.Event()
    resolver_finished = threading.Event()
    cancelled = threading.Event()
    result = []

    def slow_resolve(*_args):
        resolver_entered.set()
        assert resolver_release.wait(2)
        resolver_finished.set()
        return []

    monkeypatch.setattr(faces.socket, "getaddrinfo", slow_resolve)

    def download():
        try:
            download_face_model(private_root, "yunet", cancelled=cancelled,
                                progress=lambda *_: None)
        except Exception as exc:
            result.append(exc)

    worker = threading.Thread(target=download)
    worker.start()
    try:
        assert resolver_entered.wait(2)
        if interrupt == "cancel":
            cancelled.set()
        worker.join(2)
        assert not worker.is_alive()
        assert len(result) == 1
        if interrupt == "cancel":
            assert isinstance(result[0], faces.FaceModelDownloadCancelled)
        else:
            assert isinstance(result[0], TimeoutError)
        assert not resolver_finished.is_set()
        directory = private_root / "models" / "faces"
        assert not list(directory.glob(".face-download-*.onnx"))
        assert not list(directory.glob("yunet-*.onnx"))
    finally:
        resolver_release.set()
        worker.join(2)
    assert resolver_finished.wait(2)


def test_download_cancellation_reaches_published_tls_socket_during_handshake(monkeypatch):
    import visual_atlas.faces as faces

    cancelled = threading.Event()
    handshake_entered = threading.Event()
    handshake_release = threading.Event()
    stopped, expired = threading.Event(), threading.Event()
    errors = []

    class RawSocket:
        def settimeout(self, _timeout):
            pass

        def connect(self, _address):
            pass

        def setsockopt(self, *_args):
            pass

        def close(self):
            pass

    class TLSSocket(RawSocket):
        def do_handshake(self):
            handshake_entered.set()
            assert handshake_release.wait(2)

        def shutdown(self, _how):
            handshake_release.set()

    class TLSContext:
        check_hostname = False

        def wrap_socket(self, *_args, **kwargs):
            assert kwargs["do_handshake_on_connect"] is False
            return TLSSocket()

    monkeypatch.setattr(faces.socket, "getaddrinfo", lambda *_args: [
        (faces.socket.AF_INET, faces.socket.SOCK_STREAM, 0, "", ("127.0.0.1", 443)),
    ])
    monkeypatch.setattr(faces.socket, "socket", lambda *_args: RawSocket())
    connection_state = faces._DownloadConnection()
    connection = faces._DeadlineHTTPSConnection(
        "opencv.test", cancelled=cancelled, deadline=time.monotonic() + 2,
        context=TLSContext())
    connection_state.connection = connection
    watcher = threading.Thread(
        target=faces._watch_download,
        args=(connection_state, cancelled, stopped, expired, time.monotonic() + 2))

    def connect():
        try:
            connection.connect()
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=connect)
    watcher.start()
    worker.start()
    try:
        assert handshake_entered.wait(2)
        assert connection.sock is not None
        cancelled.set()
        worker.join(2)
        assert not worker.is_alive()
        assert len(errors) == 1 and isinstance(
            errors[0], faces.FaceModelDownloadCancelled)
    finally:
        stopped.set()
        handshake_release.set()
        worker.join(2)
        watcher.join(2)
    assert not worker.is_alive() and not watcher.is_alive()


def test_download_refuses_all_redirects():
    from visual_atlas.faces import _RejectRedirects

    assert _RejectRedirects().redirect_request(
        None, None, 302, "Found", {}, "https://attacker.invalid/model.onnx") is None


def test_download_api_requires_consent_preserves_models_and_never_activates(
        ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    client = TestClient(create_app(ctx))
    source = tmp_path / "existing-yunet.onnx"
    source.write_bytes(b"yunet")
    select(monkeypatch, source)
    assert client.post("/api/faces/models/import", json=body()).status_code == 200
    existing_yunet = ctx.config.face_yunet_path
    events, _info = stub_model_download(monkeypatch, b"sface", kind="sface")
    assert client.post("/api/faces/models/download",
                       json={"kind": "sface", "consent": False}).status_code == 400
    assert client.post("/api/faces/models/download",
                       json={"kind": "sface", "consent": True, "url": "https://bad"}).status_code == 422
    assert client.post("/api/faces/models/download",
                       json={"kind": "yunet", "consent": True}).status_code == 409
    assert events["request"] is None

    started = client.post("/api/faces/models/download",
                          json={"kind": "sface", "consent": True})
    assert started.status_code == 200
    assert started.headers["cache-control"] == "no-store"
    assert wait_for_face_download(client)["state"] == "completed"
    assert ctx.config.face_yunet_path == existing_yunet
    assert ctx.config.face_enabled is False
    assert events["request"].data is None
    assert not events["request"].has_header("Cookie")
    assert not events["request"].has_header("Authorization")
    assert client.get("/api/faces/settings").json()["sface_available"] is True


def test_download_api_cancel_stops_stream_without_changing_models(
        ctx, private_root, monkeypatch, cv2_mock):
    import visual_atlas.faces as faces

    client = TestClient(create_app(ctx))
    stub_model_download(monkeypatch, b"sface", kind="sface")
    entered = threading.Event()
    release = threading.Event()

    class Response:
        headers = {}

        def __init__(self):
            self.fp = SimpleNamespace(raw=SimpleNamespace(_sock=SimpleNamespace(
                settimeout=lambda *_: None,
                shutdown=lambda *_: release.set())))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def geturl(self):
            return faces._PINNED_FACE_DOWNLOADS["sface"]["url"]

        def read1(self, _size):
            entered.set()
            release.wait(2)
            return b"sface"

    class Opener:
        def open(self, *_args, **_kwargs):
            return Response()

    monkeypatch.setattr(faces, "build_opener", lambda *_args: Opener())
    first = client.post("/api/faces/models/download",
                        json={"kind": "sface", "consent": True})
    assert first.status_code == 200
    assert entered.wait(2)
    settings_done = threading.Event()
    settings_response = []

    def read_settings():
        try:
            settings_response.append(client.get("/api/faces/settings").status_code)
        finally:
            settings_done.set()

    settings_thread = threading.Thread(target=read_settings, daemon=True)
    settings_thread.start()
    settings_not_blocked = settings_done.wait(0.75)
    response = client.post("/api/faces/models/download/cancel",
                           json={"job_id": first.json()["id"]})
    assert response.json()["state"] == "cancelling"
    release.set()
    settings_thread.join(2)
    assert settings_not_blocked and settings_response == [200]
    result = wait_for_face_download(client)
    assert result["state"] == "cancelled", result
    assert ctx.config.face_sface_path is None and ctx.config.face_enabled is False
    assert not list((private_root / "models" / "faces").glob(".face-download-*"))
    assert not list((private_root / "models" / "faces").glob("sface-*.onnx"))


def test_download_deadline_failure_preserves_other_registered_model(
        ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    import visual_atlas.faces as faces

    client = TestClient(create_app(ctx))
    source = tmp_path / "existing-sface.onnx"
    source.write_bytes(b"sface")
    select(monkeypatch, source)
    assert client.post("/api/faces/models/import", json=body("sface")).status_code == 200
    existing_sface = ctx.config.face_sface_path
    assert existing_sface and Path(existing_sface).read_bytes() == b"sface"

    stub_model_download(monkeypatch, b"yunet", kind="yunet")
    monkeypatch.setattr(faces, "_FACE_DOWNLOAD_TIMEOUT", 0.05)
    entered = threading.Event()
    released = threading.Event()

    class Socket:
        def settimeout(self, _timeout):
            pass

        def shutdown(self, _how):
            released.set()

    class SlowResponse:
        headers = {}

        def __init__(self):
            self.fp = SimpleNamespace(raw=SimpleNamespace(_sock=Socket()))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def geturl(self):
            return faces._PINNED_FACE_DOWNLOADS["yunet"]["url"]

        def read1(self, _size):
            entered.set()
            assert released.wait(2)
            return b"yunet"

    class SlowOpener:
        def open(self, *_args, **_kwargs):
            return SlowResponse()

    monkeypatch.setattr(faces, "build_opener", lambda *_args: SlowOpener())
    started = client.post("/api/faces/models/download",
                          json={"kind": "yunet", "consent": True})
    assert started.status_code == 200
    assert entered.wait(2)
    result = wait_for_face_download(client)
    assert result["id"] == started.json()["id"]
    assert result["state"] == "failed" and result["phase"] is None
    assert result["received"] == 0 and result["total"] == 5
    assert "Zeitlimit" in result["message"]
    assert ctx.config.face_sface_path == existing_sface
    assert discover_face_models(private_root)["sface"] == existing_sface
    directory = private_root / "models" / "faces"
    assert not list(directory.glob(".face-download-*.onnx"))
    assert not list(directory.glob("yunet-*.onnx"))


def test_download_cancel_before_worker_start_is_not_overwritten(
        ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    import visual_atlas.api as api
    import visual_atlas.faces as faces

    client = TestClient(create_app(ctx))
    source = tmp_path / "existing-sface.onnx"
    source.write_bytes(b"sface")
    select(monkeypatch, source)
    assert client.post("/api/faces/models/import", json=body("sface")).status_code == 200
    existing_sface = ctx.config.face_sface_path
    stub_model_download(monkeypatch, b"yunet", kind="yunet")
    network_requests = []

    class OfflineOpener:
        def open(self, *_args, **_kwargs):
            network_requests.append(True)
            raise AssertionError("cancelled-before-start job must not open a connection")

    monkeypatch.setattr(faces, "build_opener", lambda *_args: OfflineOpener())
    queued = []

    class DeferredThread:
        def __init__(self, target, args, daemon):
            self.target, self.args, self.daemon = target, args, daemon

        def start(self):
            queued.append(self)

    monkeypatch.setattr(api, "threading", SimpleNamespace(
        Thread=DeferredThread, Event=threading.Event))
    started = client.post("/api/faces/models/download",
                          json={"kind": "yunet", "consent": True})
    assert started.status_code == 200
    assert len(queued) == 1
    cancelled = client.post("/api/faces/models/download/cancel",
                            json={"job_id": started.json()["id"]})
    assert cancelled.json()["state"] == "cancelling"

    queued[0].target(*queued[0].args)
    result = client.get("/api/faces/models/download/status").json()
    assert result["id"] == started.json()["id"]
    assert result["state"] == "cancelled" and result["phase"] is None
    assert result["received"] == 0
    assert network_requests == []
    assert ctx.config.face_sface_path == existing_sface
    assert discover_face_models(private_root)["sface"] == existing_sface
    directory = private_root / "models" / "faces"
    assert not list(directory.glob(".face-download-*.onnx"))
    assert not list(directory.glob("yunet-*.onnx"))


def test_download_api_offline_failure_is_actionable_and_preserves_existing_models(
        ctx, private_root, tmp_path, monkeypatch, cv2_mock):
    import visual_atlas.faces as faces

    client = TestClient(create_app(ctx))
    source = tmp_path / "existing-yunet.onnx"
    source.write_bytes(b"yunet")
    select(monkeypatch, source)
    assert client.post("/api/faces/models/import", json=body()).status_code == 200
    existing_yunet = ctx.config.face_yunet_path
    stub_model_download(monkeypatch, b"sface", kind="sface")

    class OfflineOpener:
        def open(self, *_args, **_kwargs):
            raise OSError("private server detail")

    monkeypatch.setattr(faces, "build_opener", lambda *_args: OfflineOpener())
    assert client.post("/api/faces/models/download",
                       json={"kind": "sface", "consent": True}).status_code == 200
    result = wait_for_face_download(client)
    assert result["state"] == "failed"
    assert "Internetverbindung" in result["message"]
    assert "private server detail" not in str(result)
    assert ctx.config.face_yunet_path == existing_yunet
    assert ctx.config.face_sface_path is None and ctx.config.face_enabled is False
    assert not list((private_root / "models" / "faces").glob(".face-download-*"))


def test_download_failure_retains_actual_received_byte_count(ctx, private_root, monkeypatch, cv2_mock):
    import visual_atlas.faces as faces

    client = TestClient(create_app(ctx))

    def interrupted(_root, _kind, *, cancelled, progress, deadline=None):
        progress(3, 5)
        raise OSError("synthetic timeout")

    monkeypatch.setattr(faces, "download_face_model", interrupted)
    started = client.post("/api/faces/models/download",
                          json={"kind": "yunet", "consent": True})
    result = wait_for_face_download(client)
    assert result["id"] == started.json()["id"]
    assert result["state"] == "failed"
    assert result["received"] == 3
    assert result["total"] == 232589


def test_stale_cancel_cannot_cancel_a_new_download(ctx, private_root, monkeypatch, cv2_mock):
    import visual_atlas.faces as faces

    client = TestClient(create_app(ctx))
    entered = threading.Event()
    release = threading.Event()
    stub_model_download(monkeypatch, b"yunet", kind="yunet")

    class Response:
        headers = {}

        def __init__(self):
            self.fp = SimpleNamespace(raw=SimpleNamespace(_sock=SimpleNamespace(
                settimeout=lambda *_: None,
                shutdown=lambda *_: release.set())))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def geturl(self):
            return faces._PINNED_FACE_DOWNLOADS["yunet"]["url"]

        def read1(self, _size):
            entered.set()
            release.wait(2)
            return b"yunet"

    class Opener:
        def open(self, *_args, **_kwargs):
            return Response()

    monkeypatch.setattr(faces, "build_opener", lambda *_args: Opener())
    first = client.post("/api/faces/models/download",
                        json={"kind": "yunet", "consent": True})
    assert entered.wait(2)
    cancel = client.post("/api/faces/models/download/cancel",
                         json={"job_id": first.json()["id"]})
    assert cancel.json()["state"] == "cancelling"
    release.set()
    assert wait_for_face_download(client)["state"] == "cancelled"

    stub_model_download(monkeypatch, b"sface", kind="sface")
    second = client.post("/api/faces/models/download",
                         json={"kind": "sface", "consent": True})
    assert second.status_code == 200
    stale = client.post("/api/faces/models/download/cancel",
                        json={"job_id": first.json()["id"]})
    assert stale.json()["id"] == second.json()["id"]
    assert stale.json()["state"] in ("running", "cleaning", "completed")
    assert wait_for_face_download(client)["state"] == "completed"


def test_rollback_preserves_model_until_trust_record_is_removed(
        private_root, tmp_path, cv2_mock):
    from visual_atlas.faces import discard_imported_face_model

    source = tmp_path / "source.onnx"
    source.write_bytes(b"yunet")
    model = import_face_model(source, private_root, "yunet", sha(b"yunet"))
    register_face_model(private_root, model, "yunet", sha(b"yunet"))
    with pytest.raises(ValueError):
        discard_imported_face_model(private_root, model)
    assert model.exists()
    assert discover_face_models(private_root)["yunet"] == str(model)


def test_cleanup_blocks_retry_and_old_job_cannot_replace_status(
        ctx, private_root, monkeypatch, cv2_mock):
    import visual_atlas.faces as faces

    client = TestClient(create_app(ctx))
    cleanup_entered = threading.Event()
    cleanup_release = threading.Event()
    real_download = faces.download_face_model
    real_register = faces.register_face_model
    real_discard = faces.discard_imported_face_model
    real_save = ctx.store.save
    fail_first_register = {"value": True}
    worker_errors = []
    monkeypatch.setitem(faces._PINNED_MODEL_SHA256["yunet"],
                        "face_detection_yunet_2023mar.onnx", sha(b"yunet"))

    def downloading(root, kind, *, cancelled, progress, deadline=None):
        if fail_first_register["value"]:
            directory = root / "models" / "faces"
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / f"{kind}-{'a' * 64}-{'b' * 32}.onnx"
            target.write_bytes(b"yunet" if kind == "yunet" else b"sface")
            target.chmod(0o600)
            progress(5, 5)
            return target
        try:
            return real_download(root, kind, cancelled=cancelled, progress=progress,
                                 deadline=deadline)
        except Exception as exc:
            worker_errors.append(f"download:{type(exc).__name__}:{exc}")
            raise

    def registration(root, target, kind, digest):
        if fail_first_register["value"]:
            return real_register(root, target, kind, digest)
        try:
            return real_register(root, target, kind, digest)
        except Exception as exc:
            worker_errors.append(f"register:{type(exc).__name__}:{exc}")
            raise

    def save():
        if fail_first_register["value"]:
            raise OSError("synthetic config save failure")
        return real_save()

    def cleanup(root, target):
        cleanup_entered.set()
        assert cleanup_release.wait(2)
        real_discard(root, target)

    monkeypatch.setattr(faces, "download_face_model", downloading)
    monkeypatch.setattr(faces, "register_face_model", registration)
    monkeypatch.setattr(faces, "discard_imported_face_model", cleanup)
    monkeypatch.setattr(ctx.store, "save", save)

    first = client.post("/api/faces/models/download",
                        json={"kind": "yunet", "consent": True})
    assert first.status_code == 200
    assert first.json()["id"]
    assert cleanup_entered.wait(2)
    first_id = first.json()["id"]
    status = client.get("/api/faces/models/download/status")
    assert status.json()["state"] == "cleaning"
    assert status.json()["id"] == first_id
    blocked = client.post("/api/faces/models/download",
                          json={"kind": "sface", "consent": True})
    assert blocked.status_code == 409

    cleanup_release.set()
    status = wait_for_face_download(client)
    assert status["state"] == "failed"
    assert status["id"] == first_id

    second = client.post("/api/faces/models/download",
                         json={"kind": "sface", "consent": True})
    assert second.status_code == 200
    assert second.json()["id"] != first_id
    completed = wait_for_face_download(client)
    assert completed["state"] in ("failed", "cancelled")
    assert completed["id"] == second.json()["id"]


def test_sequential_downloads_preserve_first_registered_model(
        ctx, private_root, monkeypatch, cv2_mock):
    import visual_atlas.faces as faces

    client = TestClient(create_app(ctx))
    stub_model_download(monkeypatch, b"yunet", kind="yunet")
    first = client.post("/api/faces/models/download",
                        json={"kind": "yunet", "consent": True})
    assert first.status_code == 200
    first_id = first.json()["id"]
    assert wait_for_face_download(client)["id"] == first_id
    yunet_path = ctx.config.face_yunet_path
    assert yunet_path is not None

    stub_model_download(monkeypatch, b"sface", kind="sface")
    second = client.post("/api/faces/models/download",
                         json={"kind": "sface", "consent": True})
    assert second.status_code == 200
    completed = wait_for_face_download(client)
    assert completed["state"] == "completed"
    assert completed["id"] != first_id
    assert ctx.config.face_yunet_path == yunet_path
    assert Path(yunet_path).read_bytes() == b"yunet"
