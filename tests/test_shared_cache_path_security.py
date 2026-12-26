from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from visual_atlas.api import create_app
from visual_atlas.auth import hash_password
from visual_atlas.errors import AtlasError


def test_cache_path_symlink_swap_does_not_redirect_writer(ctx, tmp_path, monkeypatch):
    cache_root = tmp_path / "chosen-cache"
    cache_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    ctx.config.shared_cache_path = str(cache_root)
    ctx.config.shared_cache_writer = True
    original_is_symlink = Path.is_symlink
    swapped = False

    def swap_after_check(path):
        nonlocal swapped
        result = original_is_symlink(path)
        if path == cache_root and not swapped:
            cache_root.rename(tmp_path / "original-cache")
            cache_root.symlink_to(outside, target_is_directory=True)
            swapped = True
        return result

    monkeypatch.setattr(Path, "is_symlink", swap_after_check)
    cache = ctx.s.shared_cache()
    assert swapped
    assert cache.root == cache_root
    with pytest.raises(OSError):
        cache.put_embedding(
            "model", "a" * 64, "b" * 64, "1", 4, "shared-id",
            "image.jpg", "c" * 64, np.asarray([1, 0, 0, 0], dtype="<f4").tobytes(),
        )
    assert list(outside.iterdir()) == []


def test_path_admin_requires_local_client_and_rejects_foreign_origin(ctx, tmp_path):
    source = tmp_path / "Foto mount ä"
    source.mkdir()
    alias = tmp_path / "mount-alias"
    alias.symlink_to(source, target_is_directory=True)
    cache = tmp_path / "Shared cache ä"
    local = TestClient(create_app(ctx))

    assert local.post("/api/sources", json={"path": str(alias)},
                      headers={"Origin": "https://evil.example"}).status_code == 403
    assert local.put("/api/settings", json={"shared_cache_path": str(cache)},
                     headers={"Origin": "https://evil.example"}).status_code == 403
    assert local.post("/api/sources", json={"path": str(alias)},
                      headers={"Origin": "http://testserver"}).status_code == 200
    assert local.put("/api/settings", json={"shared_cache_path": str(cache)},
                     headers={"Origin": "http://testserver"}).status_code == 200
    assert ctx.config.shared_cache_path == str(cache)

    ctx.config.lan_password_hash = hash_password("correct horse battery")
    remote = TestClient(create_app(ctx, lan_enabled=True, allowed_hosts=["atlas.home"]),
                        base_url="https://atlas.home")
    headers = {"Origin": "https://atlas.home"}
    assert remote.post("/api/login", json={"password": "correct horse battery"},
                       headers=headers).status_code == 200
    another_source = tmp_path / "another-source"
    another_source.mkdir()
    assert remote.post("/api/sources", json={"path": str(another_source)},
                       headers=headers).status_code == 403
    assert remote.put("/api/settings", json={"shared_cache_path": str(tmp_path / "other")},
                      headers=headers).status_code == 403
    assert ctx.config.shared_cache_path == str(cache)


def test_source_alias_to_cache_is_rejected(ctx, tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    alias = tmp_path / "cache-alias"
    alias.symlink_to(cache, target_is_directory=True)
    ctx.update_settings(None, None, None, None, shared_cache_path=str(cache))
    with pytest.raises(AtlasError):
        ctx.add_source(str(alias))


def test_source_disappearing_during_resolution_returns_atlas_error(ctx, tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    ctx.update_settings(None, None, None, None, shared_cache_path=str(cache))
    source = tmp_path / "source"
    source.mkdir()
    original_resolve = Path.resolve

    def disappearing(path, strict=False):
        if path == source and strict:
            raise FileNotFoundError("source disconnected")
        return original_resolve(path, strict=strict)

    monkeypatch.setattr(Path, "resolve", disappearing)
    with pytest.raises(AtlasError, match="Bildquellpfad"):
        ctx.add_source(str(source))
