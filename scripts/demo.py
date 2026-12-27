"""Start a disposable Fotoatlas demo with locally generated synthetic fixtures."""
from __future__ import annotations

import argparse
import hashlib
import tempfile
import threading
import webbrowser
from pathlib import Path

import numpy as np
from fastapi.responses import JSONResponse, Response
from PIL import Image, ImageDraw

from visual_atlas.api import create_app
from visual_atlas.app import AppContext
from visual_atlas.config import ConfigStore
from visual_atlas.embeddings.base import ImageEmbedder, ModelInfo, l2_normalize
from visual_atlas.semantic_labels import CANDIDATES, PROMPT_TEMPLATES

MODEL_ID = "open_clip:demo:synthetic-fixture"
MODEL_VERSION = "synthetic-1"
_CANDIDATE_PROMPTS = tuple(
    template.format(topic=topic)
    for _, topic, _ in CANDIDATES
    for template in PROMPT_TEMPLATES
)
DIMENSIONS = 3 + len(_CANDIDATE_PROMPTS)
CATEGORIES = ("forest", "ocean", "city")
SAMPLES_PER_CATEGORY = 6

_CATEGORY_TOPICS = {
    "forest": "nature, mountains, forests, or landscapes",
    "ocean": "the sea, beaches, or coastal scenery",
    "city": "buildings, architecture, or house exteriors",
}
_SEARCH_TERMS = {
    "forest": ("forest", "forests", "tree", "nature", "mountain", "landscape",
               "wald", "natur"),
    "ocean": ("ocean", "sea", "beach", "coastal", "water", "boat", "meer", "strand"),
    "city": ("city", "building", "architecture", "urban", "gebäude", "stadt"),
}


class SyntheticFixtureEmbedder(ImageEmbedder):
    """Deterministic offline vector stub; not a machine-learning model."""

    @property
    def info(self) -> ModelInfo:
        return ModelInfo(MODEL_ID, "Synthetische Demo-Fixture (kein ML)",
                         MODEL_VERSION, "open_clip", DIMENSIONS, semantic=True)

    def embed_images(self, images):
        raise RuntimeError("Demo-Bildvektoren werden als synthetische Fixtures bereitgestellt.")

    def embed_texts(self, texts):
        vectors = np.zeros((len(texts), DIMENSIONS), dtype=np.float32)
        for index, text in enumerate(texts):
            normalized = text.casefold()
            category = next((name for name, topic in _CATEGORY_TOPICS.items()
                             if topic in normalized), None)
            if category is None and text not in _CANDIDATE_PROMPTS:
                category = next(
                    (name for name, terms in _SEARCH_TERMS.items()
                     if any(term in normalized for term in terms)),
                    None,
                )
            if category is not None:
                vectors[index, CATEGORIES.index(category)] = 1
            else:
                prompt_index = (_CANDIDATE_PROMPTS.index(text) if text in _CANDIDATE_PROMPTS
                                else int(hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:8], 16)
                                % len(_CANDIDATE_PROMPTS))
                vectors[index, 3 + prompt_index] = 1
        return l2_normalize(vectors)


def _draw_fixture(category: str, variation: int) -> Image.Image:
    """Draw a small abstract illustration without external or photographic assets."""
    width, height = 480, 320
    image = Image.new("RGB", (width, height), (235, 241, 246))
    draw = ImageDraw.Draw(image)
    shift = variation * 13
    if category == "forest":
        draw.rectangle((0, 220, width, height), fill=(113, 159, 105))
        for index in range(5):
            x = 35 + index * 95 + shift % 30
            draw.polygon(((x, 70), (x - 38, 220), (x + 38, 220)),
                         fill=(37 + index * 3, 97 + variation * 2, 66))
            draw.rectangle((x - 5, 205, x + 5, 250), fill=(105, 76, 52))
    elif category == "ocean":
        draw.rectangle((0, 120, width, height), fill=(77, 164, 205))
        draw.ellipse((350 - shift % 60, 35, 410 - shift % 60, 95), fill=(244, 193, 91))
        for row in range(3):
            y = 165 + row * 48
            for x in range(-20 + shift % 35, width, 90):
                draw.arc((x, y, x + 65, y + 25), 180, 350, fill=(214, 239, 243), width=5)
    else:
        draw.rectangle((0, 265, width, height), fill=(181, 190, 194))
        for index in range(5):
            x = 30 + index * 91
            top = 75 + (index * 31 + shift) % 65
            draw.rectangle((x, top, x + 62, 265),
                           fill=(78 + index * 12, 104 + index * 8, 129 + index * 5))
            for window_y in range(top + 18, 245, 35):
                for window_x in (x + 13, x + 39):
                    draw.rectangle((window_x, window_y, window_x + 9, window_y + 13),
                                   fill=(238, 207, 132))
    draw.rectangle((8, 8, 218, 34), fill=(255, 255, 255))
    draw.text((16, 15), f"SYNTHETIC {category.upper()} {variation + 1:02}", fill=(30, 40, 50))
    return image


def _write_fixtures(images_dir: Path) -> None:
    for category in CATEGORIES:
        category_dir = images_dir / category
        category_dir.mkdir(parents=True)
        for variation in range(SAMPLES_PER_CATEGORY):
            image = _draw_fixture(category, variation)
            image.save(category_dir / f"{category}-{variation + 1:02}.png", format="PNG")


def _fixture_vector(category: str, variation: int) -> np.ndarray:
    vector = np.zeros(DIMENSIONS, dtype=np.float32)
    vector[CATEGORIES.index(category)] = 1
    vector[3 + variation % 3] = (variation - 2.5) * 0.004
    return l2_normalize(vector[None, :])[0]


def create_demo(root: Path) -> AppContext:
    """Create the app using only paths under a new, dedicated demo root."""
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("Der Demo-Ordner muss leer sein; vorhandene Dateien bleiben unverändert.")

    images_dir = root / "images"
    _write_fixtures(images_dir)
    store = ConfigStore(root / "config")
    ctx = AppContext(store)
    try:
        ctx.set_storage(str(root / "index"), "new")
        ctx.config.model = "builtin-color"
        store.save()
        source_id = ctx.add_source(str(images_dir))
        ctx.s.sync.start([source_id])
        ctx.s.sync.wait(120)
        if ctx.s.sync.job.state != "completed":
            raise RuntimeError(f"Demo-Bildimport fehlgeschlagen: {ctx.s.sync.job.state}")

        rows, _ = ctx.s.repo.query_images(limit=1000)
        rows = sorted(rows, key=lambda row: row["path"])
        vectors = []
        ids = []
        for row in rows:
            category = Path(row["path"]).parent.name
            if category not in CATEGORIES:
                continue
            variation = int(Path(row["path"]).stem.rsplit("-", 1)[1]) - 1
            ids.append(row["id"])
            vectors.append(_fixture_vector(category, variation))
        if len(ids) != len(CATEGORIES) * SAMPLES_PER_CATEGORY:
            raise RuntimeError("Die synthetischen Demo-Bilder wurden nicht vollständig indexiert.")

        ctx.s.repo.upsert_model(
            MODEL_ID, "Synthetische Demo-Fixture (kein ML)",
            MODEL_VERSION, "open_clip", DIMENSIONS,
        )
        ctx.s.repo.store_embeddings(MODEL_ID, ids, np.asarray(vectors, dtype=np.float32))
        ctx.config.model = MODEL_ID
        store.save()
        ctx.s.sync.embedder_factory = SyntheticFixtureEmbedder
        return ctx
    except BaseException:
        ctx.close()
        raise


def create_demo_app(ctx: AppContext):
    def load_text_model(model_id: str, _device: str, _root: Path) -> ImageEmbedder:
        if model_id != MODEL_ID:
            raise ValueError("Unbekanntes Demo-Fixture-Modell.")
        return SyntheticFixtureEmbedder()

    app = create_app(
        ctx,
        text_embedder_loader=load_text_model,
    )
    notice = (
        '<aside role="status" style="padding:.65rem 1rem;background:#fff3cd;color:#332701">'
        "<strong>Offline-Demo:</strong> ausschließlich synthetische Illustrationen und "
        "deterministische Fixture-Vektoren (kein ML, keine Aussage über echte Such- oder "
        "Clusterqualität). Suchbegriffe: forest, ocean, city.</aside>"
    ).encode("utf-8")
    disabled_operations = {
        ("POST", "/api/dialog/folder"),
        ("POST", "/api/dialog/file"),
        ("POST", "/api/faces/models/import"),
        ("POST", "/api/faces/models/download"),
        ("PUT", "/api/faces/settings"),
        ("POST", "/api/storage/check"),
        ("POST", "/api/storage/set"),
        ("POST", "/api/sources"),
        ("POST", "/api/sync"),
        ("POST", "/api/embeddings/rebuild"),
        ("PUT", "/api/settings"),
    }

    @app.middleware("http")
    async def demo_page(request, call_next):
        path, method = request.url.path, request.method
        disabled = ((method, path) in disabled_operations
                    or (method == "DELETE" and path.startswith("/api/sources/")))
        if disabled:
            return JSONResponse(
                {"error": {"code": "forbidden", "message": "Diese Aktion ist in der Demo deaktiviert."}},
                status_code=403,
                headers={"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY",
                         "Referrer-Policy": "no-referrer"},
            )
        response = await call_next(request)
        if (response.status_code != 200 or request.url.path not in {"/", "/index.html"}
                or not response.headers.get("content-type", "").startswith("text/html")):
            return response

        content = b"".join([chunk async for chunk in response.body_iterator])
        if b"<body>" not in content:
            return Response(content, status_code=response.status_code,
                            headers=dict(response.headers), media_type="text/html")
        content = content.replace(b"<body>", b"<body>" + notice, 1)
        headers = dict(response.headers)
        for name in ("content-length", "content-type", "etag", "last-modified"):
            headers.pop(name, None)
        headers["Cache-Control"] = "no-store"
        return Response(content, status_code=response.status_code,
                        headers=headers, media_type="text/html")

    return app


def run_demo(port: int = 8765, open_browser: bool = True) -> None:
    import uvicorn

    with tempfile.TemporaryDirectory(prefix="fotoatlas-demo-") as temporary_root:
        root = Path(temporary_root)
        ctx = create_demo(root)
        url = f"http://127.0.0.1:{port}/"
        print(f"Synthetische Fotoatlas-Demo läuft nur lokal: {url}")
        print(f"Temporäre Demo-Daten (werden beim Beenden gelöscht): {root}")
        if open_browser:
            threading.Timer(1.0, lambda: webbrowser.open(url)).start()
        try:
            uvicorn.run(create_demo_app(ctx), host="127.0.0.1", port=port,
                        log_level="warning", access_log=False)
        finally:
            ctx.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Fotoatlas mit synthetischen Offline-Beispieldaten")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port muss zwischen 1 und 65535 liegen.")
    run_demo(args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
