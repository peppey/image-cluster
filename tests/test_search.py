from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from conftest import make_image
from visual_atlas.api import create_app
from visual_atlas.auth import hash_password
from visual_atlas.embeddings.base import ImageEmbedder, ModelInfo
from visual_atlas.embeddings.openclip import OpenClipEmbedder
from visual_atlas.search import Person

MODEL = "open_clip:fixture:test"


class TextModel(ImageEmbedder):
    def __init__(self):
        self.version = "test-v1"
        self.dim = 3
        self.queries = []
        self.fail = False

    @property
    def info(self):
        return ModelInfo(MODEL, "Fixture", self.version, "open_clip", self.dim, True)

    def embed_images(self, images):
        raise AssertionError("Search must not embed images")

    def embed_texts(self, texts):
        self.queries.extend(texts)
        if self.fail:
            raise RuntimeError("tokenizer failed")
        vector = [0.0, 1.0, 0.0] if "Strand" in texts[0] else [1.0, 0.0, 0.0]
        return np.array([vector], dtype=np.float32)


class People:
    def resolve_name(self, name):
        return {
            "Anna": [Person("1", "Anna")],
            "Alex": [Person("2", "Alex A"), Person("3", "Alex B")],
        }.get(name, [])

    def image_ids_for_person(self, person_id):
        return self.ids.get(person_id, set())


@pytest.fixture
def data(ctx, photos):
    for name in ("Äpfel.jpg", "baum.jpg", "strand.jpg", "missing.jpg"):
        make_image(photos / name)
    source_id = ctx.add_source(str(photos))
    ctx.s.sync.start([source_id])
    ctx.s.sync.wait(30)
    rows = ctx.s.db.conn().execute("SELECT id, filename FROM images ORDER BY id").fetchall()
    ids = {row["filename"]: row["id"] for row in rows}
    with ctx.s.db.tx() as c:
        c.execute("UPDATE images SET taken_year=2020, taken_at='2020-05-01' WHERE id=?",
                  (ids["Äpfel.jpg"],))
        c.execute("UPDATE images SET taken_year=2022, taken_at='2022-05-01' WHERE id=?",
                  (ids["baum.jpg"],))
        c.execute("UPDATE images SET status='missing' WHERE id=?", (ids["missing.jpg"],))
    ctx.config.model = MODEL
    ctx.s.repo.upsert_model(MODEL, "Fixture", "test-v1", "open_clip", 3)
    ctx.s.repo.store_embeddings(MODEL, [ids[name] for name in (
        "Äpfel.jpg", "baum.jpg", "strand.jpg", "missing.jpg")], np.array([
        [1, 0, 0], [0.8, 0.2, 0], [0, 1, 0], [1, 0, 0]], dtype=np.float32))
    ctx.s.sync.active_embedder = TextModel()
    people = People()
    people.ids = {"1": {ids["Äpfel.jpg"], ids["baum.jpg"]},
                  "2": {ids["baum.jpg"], ids["strand.jpg"]},
                  "3": {ids["strand.jpg"]}}
    return ids, people


def test_semantic_year_sort_paging_and_german(ctx, data):
    ids, people = data
    client = TestClient(create_app(ctx, person_adapter=people))
    result = client.get("/api/search", params={"q": "Äpfel", "limit": 1}).json()
    assert result["status"] == "ok" and result["total"] == 3 and result["next_offset"] == 1
    assert result["items"][0]["id"] == ids["Äpfel.jpg"]
    assert ctx.s.sync.active_embedder.queries == ["Äpfel"]
    page = client.get("/api/search", params={"q": "Äpfel", "offset": 1, "limit": 1}).json()
    assert page["items"][0]["id"] == ids["baum.jpg"]
    reverse = client.get("/api/search", params={"q": "Strand"}).json()
    assert [item["id"] for item in reverse["items"]] == [
        ids["strand.jpg"], ids["baum.jpg"], ids["Äpfel.jpg"]]
    assert reverse["items"][0]["score"] > reverse["items"][-1]["score"]
    assert client.get("/api/search", params={"q": "a", "year": 2022}).json()["total"] == 1
    assert client.get("/api/search", params={"q": "a", "unknown_year": "true"}).json()["total"] == 1
    ordered = client.get("/api/search", params={"q": "a", "sort": "date_asc"}).json()
    assert [i["id"] for i in ordered["items"]] == [
        ids["Äpfel.jpg"], ids["baum.jpg"], ids["strand.jpg"]]
    assert client.get("/api/search?limit=501").status_code == 422
    assert client.get("/api/search?offset=-1").status_code == 422
    assert client.get("/api/search", params={"q": "x" * 2049}).status_code == 422


def test_filename_and_empty_query_do_not_need_model(ctx, data):
    ids, _ = data
    ctx.s.sync.active_embedder = None
    client = TestClient(create_app(ctx))
    result = client.get("/api/search", params={"mode": "filename", "q": "äPF"}).json()
    assert [item["id"] for item in result["items"]] == [ids["Äpfel.jpg"]]
    assert client.get("/api/search", params={"mode": "filename", "q": "%"}).json()["total"] == 0
    empty = client.get("/api/search", params={"mode": "filename", "q": "unbekannt"}).json()
    assert empty == {"items": [], "total": 0, "next_offset": None, "status": "ok", "message": None}
    assert client.get("/api/search").json()["total"] == 3
    assert client.get("/api/search?q=test").json()["status"] == "unavailable"


def test_people_and_ambiguity(ctx, data):
    ids, people = data
    client = TestClient(create_app(ctx, person_adapter=people))
    params = [("mode", "filename"), ("person_id", "1"), ("person_id", "2")]
    assert [i["id"] for i in client.get("/api/search", params=params).json()["items"]] == [ids["baum.jpg"]]
    result = client.get("/api/search", params=[("person_name", "Anna"), ("person_name", "Alex")]).json()
    assert result["status"] == "ambiguous" and result["items"] == []
    assert result["people"] == [{"name": "Alex", "candidates": [
        {"id": "2", "name": "Alex A"}, {"id": "3", "name": "Alex B"}]}]
    result = client.get("/api/search", params=[
        ("person_name", "Anna"), ("person_id", "2")]).json()
    assert [i["id"] for i in result["items"]] == [ids["baum.jpg"]]
    assert TestClient(create_app(ctx)).get("/api/search?person_id=1").status_code == 409
    assert client.get("/api/search?person_name=Unknown").json()["status"] == "unavailable"


def test_mismatched_and_invalid_vectors_and_encoder_failure(ctx, data):
    ids, _ = data
    client = TestClient(create_app(ctx))
    embedder = ctx.s.sync.active_embedder
    embedder.version = "other"
    assert client.get("/api/search?q=test").json()["status"] == "unavailable"
    embedder.version = "test-v1"
    embedder.dim = 4
    assert client.get("/api/search?q=test").json()["status"] == "unavailable"
    embedder.dim = 3
    embedder.fail = True
    assert client.get("/api/search?q=test").json()["status"] == "unavailable"
    embedder.fail = False
    def changed_version(texts):
        embedder.version = "changed-during-encoding"
        return np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

    embedder.embed_texts = changed_version
    assert client.get("/api/search?q=test").json()["status"] == "unavailable"
    embedder.embed_texts = lambda texts: np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    embedder.version = "test-v1"
    with ctx.s.db.tx() as c:
        c.execute("UPDATE embeddings SET vector=?, dim=2 WHERE model_id=? AND image_id=?",
                  (np.ones(2, dtype=np.float32).tobytes(), MODEL, ids["Äpfel.jpg"]))
        c.execute("UPDATE embeddings SET vector=? WHERE model_id=? AND image_id=?",
                  (np.array([np.nan, 0, 0], dtype=np.float32).tobytes(), MODEL, ids["baum.jpg"]))
        c.execute("UPDATE embeddings SET vector=? WHERE model_id=? AND image_id=?",
                  (np.zeros(3, dtype=np.float32).tobytes(), MODEL, ids["strand.jpg"]))
    assert client.get("/api/search?q=test").json()["status"] == "unavailable"


def test_offline_loader_reuses_cached_model_after_restart(ctx, data):
    ctx.s.sync.active_embedder = None
    calls = []

    def load(model_id, device, root):
        calls.append((model_id, device, root))
        return TextModel()

    client = TestClient(create_app(ctx, text_embedder_loader=load))
    assert client.get("/api/search?q=test").json()["total"] == 3
    assert client.get("/api/search?q=again").json()["total"] == 3
    assert len(calls) == 1


def test_offline_openclip_loader_only_uses_local_weights(tmp_path, monkeypatch):
    weight = tmp_path / "weights.bin"
    weight.touch()
    calls = []

    def create_model(arch, **kwargs):
        calls.append((arch, kwargs))
        assert kwargs["pretrained"] == str(weight)
        assert kwargs["pretrained_hf"] is False
        return SimpleNamespace(eval=lambda: None), None, object()

    fake = SimpleNamespace(
        __version__="test-v1",
        get_model_config=lambda arch: {"text_cfg": {"context_length": 77}},
        get_pretrained_cfg=lambda arch, tag: {"url": "https://example.invalid/weights.bin"},
        create_model_and_transforms=create_model,
        get_tokenizer=lambda arch: object(),
    )
    monkeypatch.setitem(sys.modules, "open_clip", fake)
    monkeypatch.setattr("visual_atlas.embeddings.openclip.resolve_device", lambda _: "cpu")
    embedder = OpenClipEmbedder("fixture", "test", "cpu", tmp_path)
    embedder.load_offline()
    assert embedder.info.version == "open_clip test-v1" and len(calls) == 1
    weight.unlink()
    with pytest.raises(RuntimeError, match="nicht lokal vorhanden"):
        OpenClipEmbedder("fixture", "test", "cpu", tmp_path).load_offline()
    assert len(calls) == 1


def test_offline_loader_finds_huggingface_cache_without_download(tmp_path, monkeypatch):
    weight = tmp_path / "cached.safetensors"
    weight.touch()
    lookups = []

    def lookup(repo_id, filename, cache_dir):
        lookups.append((repo_id, filename, cache_dir))
        return str(weight) if filename == "open_clip_model.safetensors" else None

    def create_model(arch, **kwargs):
        assert kwargs["pretrained"] == str(weight) and kwargs["pretrained_hf"] is False
        return SimpleNamespace(eval=lambda: None), None, object()

    fake = SimpleNamespace(
        __version__="test",
        get_model_config=lambda arch: {"text_cfg": {"context_length": 77}},
        get_pretrained_cfg=lambda arch, tag: {"hf_hub": "owner/model/"},
        create_model_and_transforms=create_model,
        get_tokenizer=lambda arch: object(),
    )
    monkeypatch.setitem(sys.modules, "open_clip", fake)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(try_to_load_from_cache=lookup))
    monkeypatch.setattr("visual_atlas.embeddings.openclip.resolve_device", lambda _: "cpu")
    OpenClipEmbedder("fixture", "test", "cpu", tmp_path).load_offline()
    assert lookups == [("owner/model", "open_clip_model.safetensors", str(tmp_path))]


@pytest.mark.parametrize("vector", [
    [[0.0, 0.0, 0.0]], [[float("nan"), 0.0, 0.0]], [[1.0, 0.0]], [[float("inf"), 0.0, 0.0]],
])
def test_invalid_text_vectors_are_unavailable(ctx, data, vector):
    ctx.s.sync.active_embedder.embed_texts = lambda texts: np.array(vector, dtype=np.float32)
    assert TestClient(create_app(ctx)).get("/api/search?q=test").json()["status"] == "unavailable"


def test_lan_search_auth_and_sanitization(ctx, data):
    _, people = data
    ctx.config.lan_password_hash = hash_password("correct horse battery")
    client = TestClient(create_app(ctx, lan_enabled=True, allowed_hosts=["atlas.home:8765"],
                                   person_adapter=people), base_url="https://atlas.home:8765")
    assert client.get("/api/search?q=test").status_code == 401
    assert client.post("/api/login", json={"password": "correct horse battery"},
                       headers={"Origin": "https://atlas.home:8765"}).status_code == 200
    item = client.get("/api/search?q=test").json()["items"][0]
    assert "path" not in item and "sha256" not in item and "vector" not in item
    assert "imported_at" not in item
    assert "creation_at" not in item or item["taken_at"] is not None
    assert client.get("/api/search", headers={"Host": "evil.home"}).status_code == 403
