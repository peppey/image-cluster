"""HTTP-API (nur localhost) und Auslieferung der statischen UI."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import __version__, storage
from .app import AppContext
from .clustering import embedding_fingerprint, layout_embeddings
from .errors import AtlasError, NotFoundError

STATIC = Path(__file__).parent / "static"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]", "::1"}


class PathBody(BaseModel):
    path: str


class StorageBody(BaseModel):
    path: str
    mode: str = "new"


class SyncBody(BaseModel):
    source_ids: list[int] | None = None


class SettingsBody(BaseModel):
    device: str | None = None
    model: str | None = None
    batch_size: int | None = None
    workers: int | None = None


class RebuildBody(BaseModel):
    model_id: str | None = None
    start: bool = True


def create_app(ctx: AppContext | None = None) -> FastAPI:
    ctx = ctx or AppContext()
    app = FastAPI(title="Visual Atlas", version=__version__)
    app.state.ctx = ctx

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        # Schutz gegen DNS-Rebinding und fremde Webseiten, die localhost anfragen (CSRF)
        host = urlparse("//" + (request.headers.get("host") or "")).hostname or ""
        origin = request.headers.get("origin")
        if host not in LOCAL_HOSTS and host != "testserver":
            return JSONResponse({"error": {"code": "forbidden", "message": "Nur lokaler Zugriff erlaubt."}}, 403)
        if origin and request.method not in ("GET", "HEAD") and urlparse(origin).hostname not in (
                "localhost", "127.0.0.1", "::1", "testserver"):
            return JSONResponse({"error": {"code": "forbidden", "message": "Ungültiger Ursprung."}}, 403)
        return await call_next(request)

    @app.exception_handler(AtlasError)
    async def atlas_error(_: Request, exc: AtlasError):
        return JSONResponse({"error": {"code": exc.code, "message": exc.message}}, status_code=exc.status)

    # ---------- Zustand / Speicherort ----------
    @app.get("/api/state")
    def state():
        return {"version": __version__, "configured": ctx.configured, "storage_path": ctx.config.storage_path,
                "location_error": ctx.location_error}

    @app.post("/api/dialog/folder")
    async def pick_folder(title: str = "Ordner wählen"):
        cmd = ([sys.executable, "--pick-folder", title] if getattr(sys, "frozen", False)
               else [sys.executable, "-m", "visual_atlas.dialog", title])

        def run():
            return subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        try:
            r = await asyncio.get_running_loop().run_in_executor(None, run)
        except Exception as exc:  # noqa: BLE001
            raise AtlasError(f"Ordnerdialog nicht verfügbar: {exc}")
        if r.returncode != 0:
            raise AtlasError("Ordnerdialog nicht verfügbar (kein Display?). Bitte den Pfad manuell eingeben.")
        return {"path": r.stdout.strip() or None}

    @app.post("/api/storage/check")
    def storage_check(body: PathBody):
        return ctx.check_storage(body.path)

    @app.post("/api/storage/set")
    def storage_set(body: StorageBody):
        return ctx.set_storage(body.path, body.mode)

    @app.get("/api/storage")
    def storage_usage():
        return storage.usage(Path(ctx.config.storage_path)) if ctx.configured else {}

    # ---------- Quellen ----------
    @app.get("/api/sources")
    def sources():
        import os
        return [{**dict(s), "reachable": os.path.isdir(s["path"])} for s in ctx.s.repo.list_sources()]

    @app.post("/api/sources")
    def add_source(body: PathBody):
        return {"id": ctx.add_source(body.path)}

    @app.delete("/api/sources/{source_id}")
    def remove_source(source_id: int):
        ctx.remove_source(source_id)
        return {"ok": True}

    # ---------- Sync ----------
    @app.post("/api/sync")
    def sync_start(body: SyncBody | None = None):
        return ctx.s.sync.start(body.source_ids if body else None).snapshot()

    @app.post("/api/sync/cancel")
    def sync_cancel():
        ctx.s.sync.cancel()
        return ctx.s.sync.job.snapshot()

    @app.get("/api/sync/status")
    def sync_status():
        return ctx.s.sync.job.snapshot()

    @app.get("/api/dashboard")
    def dashboard():
        r = ctx.s.repo
        last = r.last_run()
        return {"counts": r.counts(), "model": ctx.model_status(),
                "last_run": ({"state": last["state"], "started_at": last["started_at"],
                              "finished_at": last["finished_at"],
                              "stats": json.loads(last["stats_json"] or "{}")} if last else None),
                "sync": ctx.s.sync.job.snapshot()}

    # ---------- Bilder ----------
    @app.get("/api/images")
    def images(offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=500), year: int | None = None,
               year_from: int | None = None, year_to: int | None = None, unknown_year: bool | None = None,
               source_id: int | None = None, q: str | None = None):
        rows, total = ctx.s.repo.query_images(offset=offset, limit=limit, year=year, year_from=year_from,
                                              year_to=year_to, unknown_year=unknown_year,
                                              source_id=source_id, q=q)
        return {"total": total, "items": [dict(r) for r in rows]}

    @app.get("/api/years")
    def years():
        hist, unknown = ctx.s.repo.year_histogram()
        return {"years": [{"year": y, "count": n} for y, n in hist], "unknown": unknown}

    def _cluster_data(force: bool = False, year: int | None = None,
                      year_from: int | None = None, year_to: int | None = None,
                      unknown_year: bool | None = None):
        from .embeddings import resolve_model_key

        model_id = resolve_model_key(ctx.config.model)
        if not model_id.startswith("open_clip:"):
            return {"semantic": False, "model_id": model_id, "clusters": [], "outliers": [],
                    "outlier_count": 0, "reason": "Der Farb-Fallback ermöglicht keine semantische Clusterung."}
        repo = ctx.s.repo
        model = next((m for m in repo.list_models() if m["id"] == model_id), None)
        if not model or model["backend"] != "open_clip":
            return {"semantic": True, "model_id": model_id, "clusters": [], "outliers": [],
                    "outlier_count": 0, "reason": "Für dieses Modell sind noch keine Embeddings vorhanden."}
        ids, matrix = repo.load_matrix(model_id)
        if not len(ids):
            return {"semantic": True, "model_id": model_id, "clusters": [], "outliers": [],
                    "outlier_count": 0, "computed_at": None}
        fingerprint = embedding_fingerprint(model_id, model["version"], ids, matrix)
        cached = None if force else repo.get_cluster_layout(model_id, fingerprint)
        if cached:
            clusters = json.loads(cached["clusters_json"])
            computed_at = cached["computed_at"]
        else:
            layout = layout_embeddings(ids, matrix)
            clusters = layout["clusters"]
            repo.store_cluster_layout(model_id, fingerprint, clusters, layout["points"])
            computed_at = repo.get_cluster_layout(model_id, fingerprint)["computed_at"]
        if year is not None:
            year_from = year_to = year
            unknown_year = False
        for cluster in clusters:
            _, cluster["count"] = repo.query_cluster_images(
                model_id, cluster["id"], limit=1, year_from=year_from,
                year_to=year_to, unknown_year=unknown_year)
        visible = [cluster for cluster in clusters if cluster["count"]]
        outlier_count = repo.count_cluster_outliers(
            model_id, year_from=year_from, year_to=year_to, unknown_year=unknown_year)
        outliers = [dict(row) for row in repo.cluster_outliers(
            model_id, limit=300, year_from=year_from, year_to=year_to, unknown_year=unknown_year)]
        return {"semantic": True, "model_id": model_id, "clusters": visible,
                "outliers": outliers, "outlier_count": outlier_count, "computed_at": computed_at}

    @app.get("/api/clusters")
    def clusters(year: int | None = None, year_from: int | None = None,
                 year_to: int | None = None, unknown_year: bool | None = None):
        return _cluster_data(year=year, year_from=year_from, year_to=year_to,
                             unknown_year=unknown_year)

    @app.post("/api/clusters/recalculate")
    def recalculate_clusters():
        return _cluster_data(force=True)

    @app.get("/api/clusters/{cluster_id}/images")
    def cluster_images(cluster_id: str, offset: int = Query(0, ge=0),
                       limit: int = Query(100, ge=1, le=500), year: int | None = None,
                       year_from: int | None = None, year_to: int | None = None,
                       unknown_year: bool | None = None):
        from .embeddings import resolve_model_key

        model_id = resolve_model_key(ctx.config.model)
        if year is not None:
            year_from = year_to = year
            unknown_year = False
        rows, total = ctx.s.repo.query_cluster_images(
            model_id, cluster_id, offset=offset, limit=limit, year_from=year_from,
            year_to=year_to, unknown_year=unknown_year)
        return {"total": total, "items": [dict(row) for row in rows]}

    def _image(image_id: int):
        row = ctx.s.repo.get_image(image_id)
        if not row:
            raise NotFoundError("Bild nicht gefunden.")
        return row

    @app.get("/api/images/{image_id}")
    def image_detail(image_id: int):
        return dict(_image(image_id))

    def _derived(store, image_id: int):
        row = _image(image_id)
        if not row["sha256"] or row["status"] != "available":
            raise NotFoundError("Keine Vorschau verfügbar.")
        try:
            path = store.get_or_create(row["path"], row["sha256"])
        except Exception as exc:  # noqa: BLE001
            raise NotFoundError(f"Vorschau nicht erzeugbar: {exc}")
        return FileResponse(path, media_type="image/jpeg",
                            headers={"Cache-Control": "private, max-age=31536000, immutable"})

    @app.get("/api/images/{image_id}/thumbnail")
    def thumbnail(image_id: int):
        return _derived(ctx.s.thumbs, image_id)

    @app.get("/api/images/{image_id}/preview")
    def preview(image_id: int):
        return _derived(ctx.s.previews, image_id)

    # ---------- Einstellungen / Modelle ----------
    @app.get("/api/settings")
    def settings():
        c = ctx.config
        return {"storage_path": c.storage_path, "device": c.device, "model": c.model,
                "batch_size": c.batch_size, "workers": c.workers, "model_status": ctx.model_status(),
                "usage": storage.usage(Path(c.storage_path))}

    @app.put("/api/settings")
    def put_settings(body: SettingsBody):
        ctx.update_settings(body.device, body.model, body.batch_size, body.workers)
        return settings()

    @app.post("/api/embeddings/rebuild")
    def rebuild(body: RebuildBody):
        """Löscht Embeddings eines Modells gezielt (Standard: aktuelles) und erzeugt sie neu."""
        from .embeddings import resolve_model_key
        model_id = body.model_id or resolve_model_key(ctx.config.model)
        if ctx.s.sync.running:
            from .errors import ConflictError
            raise ConflictError("Es läuft bereits eine Synchronisation.")
        deleted = ctx.s.repo.delete_embeddings_for_model(model_id)
        job = ctx.s.sync.start([], embed=True).snapshot() if body.start else None
        return {"deleted": deleted, "sync": job}

    if STATIC.is_dir():
        app.mount("/", StaticFiles(directory=STATIC, html=True), name="ui")
    return app
