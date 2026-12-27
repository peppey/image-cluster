import hashlib
import importlib.util
from pathlib import Path
import sys
import webbrowser

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
import uvicorn

DEMO_PATH = Path(__file__).resolve().parents[1] / "scripts" / "demo.py"
SPEC = importlib.util.spec_from_file_location("fotoatlas_demo", DEMO_PATH)
demo = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = demo
SPEC.loader.exec_module(demo)

CATEGORIES = demo.CATEGORIES
MODEL_ID = demo.MODEL_ID
SAMPLES_PER_CATEGORY = demo.SAMPLES_PER_CATEGORY
create_demo = demo.create_demo
create_demo_app = demo.create_demo_app


def _fixture_manifest(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((root / "images").rglob("*.png"))
    }


def test_demo_uses_only_isolated_synthetic_paths_and_supports_cluster_and_search(tmp_path):
    root = tmp_path / "demo"
    ctx = create_demo(root)
    try:
        assert Path(ctx.store.path).is_relative_to(root)
        assert Path(ctx.config.storage_path).is_relative_to(root)
        sources = ctx.s.repo.list_sources()
        assert len(sources) == 1
        source = Path(sources[0]["path"])
        assert source == root / "images"
        assert all(path.is_relative_to(root) for path in (source, Path(ctx.s.db.path)))
        files = list(source.rglob("*.png"))
        assert len(files) == len(CATEGORIES) * SAMPLES_PER_CATEGORY
        assert all(Image.open(path).format == "PNG" for path in files)
        assert ctx.config.model == MODEL_ID
        assert ctx.s.repo.count_pending_embeddings(MODEL_ID) == 0

        client = TestClient(create_demo_app(ctx))
        notice = client.get("/")
        assert notice.status_code == 200
        assert "deterministische Fixture-Vektoren (kein ML" in notice.text
        assert '<main id="view"></main>' in notice.text
        assert "<iframe" not in notice.text
        assert notice.headers["x-frame-options"] == "DENY"

        clusters = client.get("/api/clusters").json()
        assert clusters["semantic"] is True
        assert len(clusters["clusters"]) == len(CATEGORIES)
        assert {cluster["name"] for cluster in clusters["clusters"]} == {
            "Natur und Landschaften", "Strand und Meer", "Gebäude",
        }

        result = client.get("/api/search", params={
            "q": "forest", "limit": SAMPLES_PER_CATEGORY,
        }).json()
        assert result["status"] == "ok"
        assert result["total"] == len(CATEGORIES) * SAMPLES_PER_CATEGORY
        assert len(result["items"]) == SAMPLES_PER_CATEGORY
        assert all(item["filename"].startswith("forest-") for item in result["items"])
        assert client.post("/api/faces/models/download", json={
            "kind": "yunet", "consent": True,
        }).status_code == 403
        assert client.put("/api/faces/settings", json={
            "enabled": True,
        }).status_code == 403
        assert client.post("/api/sources", json={"path": str(tmp_path)}).status_code == 403
    finally:
        ctx.close()


def test_demo_text_fixture_distinguishes_unmatched_topics_without_weakening_labels():
    embedder = demo.SyntheticFixtureEmbedder()
    vectors = embedder.embed_texts(demo._CANDIDATE_PROMPTS)
    category_indices = {name: CATEGORIES.index(name) for name in CATEGORIES}
    canonical_topics = set(demo._CATEGORY_TOPICS.values())

    for name, topic in demo._CATEGORY_TOPICS.items():
        matching = [vector for prompt, vector in zip(demo._CANDIDATE_PROMPTS, vectors)
                    if topic in prompt]
        assert matching
        assert all(np.array_equal(vector, np.eye(demo.DIMENSIONS)[category_indices[name]])
                   for vector in matching)

    unmatched = [vector for prompt, vector in zip(demo._CANDIDATE_PROMPTS, vectors)
                 if not any(topic in prompt for topic in canonical_topics)]
    assert len({tuple(vector) for vector in unmatched}) == len(unmatched)
    assert all(not vector[:len(CATEGORIES)].any() for vector in unmatched)


def test_demo_assets_and_fixture_embeddings_are_reproducible_across_starts(tmp_path):
    roots = [tmp_path / "first", tmp_path / "second"]
    contexts = [create_demo(root) for root in roots]
    try:
        assert _fixture_manifest(roots[0]) == _fixture_manifest(roots[1])
        matrices = [ctx.s.repo.load_matrix(MODEL_ID) for ctx in contexts]
        assert np.array_equal(matrices[0][0], matrices[1][0])
        assert np.array_equal(matrices[0][1], matrices[1][1])
    finally:
        for ctx in contexts:
            ctx.close()


def test_demo_refuses_to_overwrite_an_existing_directory(tmp_path):
    root = tmp_path / "occupied"
    root.mkdir()
    sentinel = root / "keep.txt"
    sentinel.write_text("unchanged", encoding="utf-8")
    with pytest.raises(ValueError, match="muss leer sein"):
        create_demo(root)
    assert sentinel.read_text(encoding="utf-8") == "unchanged"


def test_run_demo_uses_loopback_and_removes_its_temporary_tree(tmp_path, monkeypatch):
    config_override = tmp_path / "config-override"
    config_override.mkdir()
    monkeypatch.setenv("VISUAL_ATLAS_CONFIG_DIR", str(config_override))
    monkeypatch.setattr(webbrowser, "open", lambda *_args, **_kwargs: pytest.fail("browser opened"))
    captured = {}

    def fake_run(app, **options):
        captured.update(options)
        settings = TestClient(app).get("/api/settings").json()
        captured["root"] = Path(settings["storage_path"]).parent

    monkeypatch.setattr(uvicorn, "run", fake_run)
    demo.run_demo(port=9123, open_browser=False)

    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 9123
    assert captured.get("ssl_certfile") is None and captured.get("ssl_keyfile") is None
    assert not captured["root"].exists()
    assert list(config_override.iterdir()) == []
