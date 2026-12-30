"""Desktop file manager requests: synthetic images only; never launch a real manager."""
from pathlib import Path
import os

import pytest
from fastapi.testclient import TestClient

from conftest import make_image
from visual_atlas.api import create_app
from visual_atlas import reveal


@pytest.fixture
def local_image(ctx, photos, monkeypatch):
    photo = make_image(photos / "nested" / "Bild mit Leerzeichen.jpg")
    sid = ctx.add_source(str(photos))
    ctx.s.sync.start(embed=False)
    ctx.s.sync.wait(30)
    row = ctx.s.repo.query_images()[0][0]
    launched = []
    monkeypatch.setattr(reveal, "_launch", launched.append)
    return TestClient(create_app(ctx, enable_native_reveal=True)), row["id"], sid, photo, launched


def post(client, image_id, **kwargs):
    return client.post(f"/api/images/{image_id}/reveal-location",
                       headers={"Origin": "http://testserver"}, **kwargs)


def test_native_reveals_exact_indexed_file(local_image):
    client, iid, _, photo, launched = local_image
    assert client.get("/api/session").json()["reveal_location"] is True
    assert post(client, iid).json() == {"opened": True}
    assert launched == [photo.resolve()]


def test_requires_native_same_origin_and_no_path(ctx, local_image):
    client, iid, _, _, launched = local_image
    demo = TestClient(create_app(ctx))
    assert demo.get("/api/session").json()["reveal_location"] is False
    assert post(demo, iid).status_code == 403
    assert client.post(f"/api/images/{iid}/reveal-location").status_code == 403
    assert client.post(f"/api/images/{iid}/reveal-location",
                       headers={"Origin": "https://other.invalid"}).status_code == 403
    assert post(client, iid, json={"path": "/not-an-image"}).status_code == 400
    assert post(client, iid, params={"path": "/not-an-image"}).status_code == 400
    assert post(client, 999999).status_code == 400
    assert launched == []


@pytest.mark.parametrize("change", ["missing", "replacement", "same_size_same_mtime", "symlink", "parent_symlink", "removed_source"])
def test_stale_or_unauthorized_file_not_revealed(ctx, local_image, tmp_path, change):
    client, iid, sid, photo, launched = local_image
    if change == "missing":
        photo.unlink()
    elif change == "replacement":
        photo.write_bytes(b"not the indexed image")
    elif change == "same_size_same_mtime":
        before = photo.stat()
        data = photo.read_bytes()
        photo.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        os.utime(photo, ns=(before.st_atime_ns, before.st_mtime_ns))
    elif change == "symlink":
        target = tmp_path / "outside.jpg"
        photo.rename(target)
        photo.symlink_to(target)
    elif change == "parent_symlink":
        target = tmp_path / "outside_dir"
        photo.parent.rename(target)
        photo.parent.symlink_to(target, target_is_directory=True)
    else:
        ctx.remove_source(sid)
    response = post(client, iid)
    assert response.status_code == 400
    assert str(photo) not in response.text
    assert launched == []


def test_native_failure_is_generic(local_image, monkeypatch):
    client, iid, _, photo, _ = local_image
    def fail(_path):
        raise OSError(str(photo))
    monkeypatch.setattr(reveal, "_launch", fail)
    response = post(client, iid)
    assert response.status_code == 400
    assert str(photo) not in response.text


def test_mac_command_no_shell(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(reveal.sys, "platform", "darwin")
    monkeypatch.setattr(reveal.subprocess, "run", lambda *a, **kw: calls.append((a, kw)))
    photo = tmp_path / "photo ; special.jpg"
    reveal._launch(photo)
    assert calls[0][0][0] == ["/usr/bin/open", "-R", str(photo)]
    assert not calls[0][1].get("shell", False)


def test_lan_rejected_even_when_native_enabled(ctx, local_image):
    _, iid, _, _, launched = local_image
    from visual_atlas.auth import hash_password
    ctx.config.lan_password_hash = hash_password("correct horse battery")
    app = create_app(ctx, lan_enabled=True, allowed_hosts=["atlas.home:8765"],
                     enable_native_reveal=True)
    remote = TestClient(app, base_url="https://atlas.home:8765")
    headers = {"Origin": "https://atlas.home:8765"}
    assert remote.post("/api/login", json={"password": "correct horse battery"},
                       headers=headers).status_code == 200
    assert remote.get("/api/session").json()["reveal_location"] is False
    assert remote.post(f"/api/images/{iid}/reveal-location", headers=headers).status_code == 403
    assert launched == []
