"""HTTP-API (nur localhost) und Auslieferung der statischen UI."""
from __future__ import annotations

import asyncio
import ipaddress
import json
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Literal
from urllib.parse import urlparse

from fastapi import FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__, storage
from .app import AppContext
from .auth import hash_password, verify_password
from .clustering import (ASSIGNMENT_MARGIN, DEFAULT_ASSIGNMENT_THRESHOLD,
                         embedding_fingerprint, layout_embeddings)
from .embeddings import openclip
from .embeddings.base import ImageEmbedder
from .errors import AtlasError, NotFoundError
from .search import PersonAdapter, search_images
from .semantic_labels import cached_labels_are_current, label_clusters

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


class ClusterRecalculateBody(BaseModel):
    assignment_threshold: float | None = Field(
        default=DEFAULT_ASSIGNMENT_THRESHOLD, ge=0.50, le=0.98)
    assignment_mode: Literal["adaptive", "manual", "dbscan"] | None = None


class LanPasswordBody(BaseModel):
    password: str = Field(min_length=1, max_length=256)


class LoginBody(BaseModel):
    password: str = Field(max_length=256)


def create_app(ctx: AppContext | None = None, *, lan_enabled: bool = False,
               allowed_hosts: list[str] | None = None,
               person_adapter: PersonAdapter | None = None,
               text_embedder_loader: Callable[[str, str, Path], ImageEmbedder] | None = None) -> FastAPI:
    ctx = ctx or AppContext()
    configured_hosts = {host.strip().lower() for host in (allowed_hosts or []) if host.strip()}
    if lan_enabled:
        if not configured_hosts:
            raise ValueError("Der LAN-Modus benötigt mindestens einen explizit erlaubten Host.")
        if not ctx.config.lan_password_hash:
            raise ValueError("Für den LAN-Modus muss zuerst lokal ein Passwort eingerichtet werden.")
        for configured_host in configured_hosts:
            parsed = urlparse("//" + configured_host)
            try:
                valid_port = parsed.port is None or 1 <= parsed.port <= 65535
            except ValueError:
                valid_port = False
            if (not parsed.hostname or parsed.netloc != configured_host or parsed.path
                    or parsed.username or parsed.password or not valid_port):
                raise ValueError(f"Ungültiger erlaubter LAN-Host: {configured_host}")
    app = FastAPI(title="Visual Atlas", version=__version__)
    app.state.ctx = ctx
    app.state.lan_enabled = lan_enabled
    sessions: dict[str, float] = {}
    login_attempts: dict[str, list[float]] = {}
    auth_lock = threading.RLock()
    session_lifetime = 12 * 60 * 60
    search_lock = threading.Lock()
    search_model: tuple[tuple[str, str, Path], ImageEmbedder] | None = None

    def offline_text_model(model_id: str, device: str, root: Path) -> ImageEmbedder:
        if text_embedder_loader:
            return text_embedder_loader(model_id, device, root)
        if not model_id.startswith("open_clip:"):
            raise ValueError("Kein Textmodell.")
        _, arch, pretrained = model_id.split(":", 2)
        model = openclip.OpenClipEmbedder(arch, pretrained, device, root / "models")
        model.load_offline()
        return model

    def local_client(request: Request) -> bool:
        client_host = request.client.host if request.client else ""
        try:
            return ipaddress.ip_address(client_host).is_loopback
        except ValueError:
            return not lan_enabled and client_host == "testclient" and request.headers.get("host") == "testserver"

    def is_local_only(request: Request) -> bool:
        path, method = request.url.path, request.method
        return (
            path in {"/api/dialog/folder", "/api/storage", "/api/storage/check", "/api/storage/set",
                     "/api/settings", "/api/embeddings/rebuild", "/api/lan", "/api/lan/password",
                     "/api/sources", "/api/sync", "/api/sync/status", "/api/sync/cancel",
                     "/api/clusters/recalculate"}
            or (path.startswith("/api/sources/") and method == "DELETE")
        )

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        # Host allowlisting prevents rebinding; strict Origins prevent cross-site writes.
        host_header = (request.headers.get("host") or "").strip().lower()
        parsed_host = urlparse("//" + host_header)
        host = parsed_host.hostname or ""
        is_local_host = host in LOCAL_HOSTS
        is_test_host = (not lan_enabled and host_header == "testserver"
                        and request.client and request.client.host == "testclient")
        if not is_local_host and not is_test_host and host_header not in configured_hosts:
            return JSONResponse({"error": {"code": "forbidden", "message": "Nicht erlaubter Host."}}, 403)
        remote = not local_client(request)
        if remote and (not lan_enabled or request.url.scheme != "https"):
            return JSONResponse({"error": {"code": "forbidden", "message": "LAN-Zugriff benötigt den aktivierten HTTPS-Modus."}}, 403)
        origin = request.headers.get("origin")
        if origin:
            parsed_origin = urlparse(origin)
            valid_origin = (parsed_origin.netloc.lower() == host_header and not parsed_origin.path
                            and not parsed_origin.params and not parsed_origin.query and not parsed_origin.fragment)
            valid_origin = valid_origin and (
                parsed_origin.scheme == ("https" if remote else parsed_origin.scheme)
                and parsed_origin.scheme in ("http", "https")
            )
            if not valid_origin:
                return JSONResponse({"error": {"code": "forbidden", "message": "Ungültiger Ursprung."}}, 403)
        elif remote and request.method not in ("GET", "HEAD", "OPTIONS"):
            return JSONResponse({"error": {"code": "forbidden", "message": "Für Änderungen ist ein Origin erforderlich."}}, 403)
        if is_local_only(request) and not local_client(request):
            return JSONResponse({"error": {"code": "forbidden", "message": "Diese Verwaltungsfunktion ist nur lokal verfügbar."}}, 403)

        request.state.is_local = not remote
        request.state.authenticated = not remote
        public_paths = {"/", "/index.html", "/app.js", "/style.css", "/api/session", "/api/login"}
        if remote and request.url.path not in public_paths:
            token = request.cookies.get("visual_atlas_session", "")
            with auth_lock:
                expires = sessions.get(token, 0)
                if expires <= time.monotonic():
                    sessions.pop(token, None)
            if expires <= time.monotonic():
                return JSONResponse({"error": {"code": "unauthorized", "message": "Bitte anmelden."}}, 401)
            request.state.authenticated = True
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    @app.get("/api/session")
    def session_status(request: Request):
        return {"lan_enabled": lan_enabled, "authenticated": request.state.authenticated,
                "local": request.state.is_local, "admin": request.state.is_local}

    @app.post("/api/login")
    def login(body: LoginBody, request: Request):
        if not lan_enabled or request.state.is_local:
            return JSONResponse({"error": {"code": "forbidden",
                                           "message": "LAN-Anmeldung ist nicht aktiviert."}}, 403)
        remote_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        with auth_lock:
            if len(login_attempts) >= 1024:
                for address, stamps in list(login_attempts.items()):
                    recent = [stamp for stamp in stamps if now - stamp < 300]
                    if recent:
                        login_attempts[address] = recent
                    else:
                        login_attempts.pop(address, None)
            if len(login_attempts) >= 1024 and remote_ip not in login_attempts:
                return JSONResponse({"error": {"code": "rate_limited",
                                               "message": "Zu viele Anmeldeversuche. Bitte später erneut versuchen."}},
                                    429)
            attempts = [stamp for stamp in login_attempts.get(remote_ip, []) if now - stamp < 300]
            if len(attempts) >= 5:
                login_attempts[remote_ip] = attempts
                return JSONResponse({"error": {"code": "rate_limited",
                                               "message": "Zu viele Anmeldeversuche. Bitte in fünf Minuten erneut versuchen."}},
                                    429)
            attempts.append(now)
            login_attempts[remote_ip] = attempts
        if not verify_password(body.password, ctx.config.lan_password_hash):
            return JSONResponse({"error": {"code": "unauthorized", "message": "Passwort ungültig."}}, 401)
        token = secrets.token_urlsafe(32)
        with auth_lock:
            login_attempts.pop(remote_ip, None)
            for old_token, expiry in list(sessions.items()):
                if expiry <= now:
                    sessions.pop(old_token, None)
            if len(sessions) >= 128:
                sessions.pop(min(sessions, key=sessions.get), None)
            sessions[token] = now + session_lifetime
        response = JSONResponse({"ok": True})
        response.set_cookie("visual_atlas_session", token, max_age=session_lifetime, httponly=True,
                            secure=True, samesite="strict", path="/")
        return response

    @app.post("/api/logout")
    def logout(request: Request):
        with auth_lock:
            sessions.pop(request.cookies.get("visual_atlas_session", ""), None)
        response = JSONResponse({"ok": True})
        response.delete_cookie("visual_atlas_session", path="/", secure=True, httponly=True,
                               samesite="strict")
        return response

    @app.post("/api/lan/password")
    def set_lan_password(body: LanPasswordBody):
        if len(body.password) < 14 or len(body.password) > 256:
            raise AtlasError("Das LAN-Passwort muss 14 bis 256 Zeichen lang sein.")
        ctx.config.lan_password_hash = hash_password(body.password)
        ctx.store.save()
        with auth_lock:
            sessions.clear()
            login_attempts.clear()
        return {"configured": True}

    @app.delete("/api/lan/password")
    def clear_lan_password():
        ctx.config.lan_password_hash = None
        ctx.store.save()
        with auth_lock:
            sessions.clear()
            login_attempts.clear()
        return {"configured": False}

    @app.get("/api/lan")
    def lan_status():
        return {"password_configured": bool(ctx.config.lan_password_hash), "enabled": lan_enabled,
                "hosts": sorted(configured_hosts)}

    @app.exception_handler(AtlasError)
    async def atlas_error(_: Request, exc: AtlasError):
        return JSONResponse({"error": {"code": exc.code, "message": exc.message}}, status_code=exc.status)

    # ---------- Zustand / Speicherort ----------
    @app.get("/api/state")
    def state(request: Request):
        return {"version": __version__, "configured": ctx.configured,
                "storage_path": ctx.config.storage_path if request.state.is_local else None,
                "location_error": ctx.location_error if request.state.is_local else None}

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
    def dashboard(request: Request):
        r = ctx.s.repo
        last = r.last_run()
        last_stats = json.loads(last["stats_json"] or "{}") if last else {}
        if not request.state.is_local:
            last_stats = {key: value for key, value in last_stats.items()
                          if isinstance(value, (int, float)) and not isinstance(value, bool)}
            sync_snapshot = {"state": "idle", "running": False, "stats": {
                "found": 0, "new": 0, "updated": 0, "skipped": 0, "failed": 0,
                "moved": 0, "missing": 0, "embedded": 0, "unreachable": [], "warnings": []}}
        else:
            sync_snapshot = ctx.s.sync.job.snapshot()
        return {"counts": r.counts(), "model": ctx.model_status(),
                "last_run": ({"state": last["state"], "started_at": last["started_at"],
                              "finished_at": last["finished_at"],
                              "stats": last_stats} if last else None),
                "sync": sync_snapshot}

    # ---------- Bilder ----------
    @app.get("/api/images")
    def images(request: Request, offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=500), year: int | None = None,
               year_from: int | None = None, year_to: int | None = None, unknown_year: bool | None = None,
               source_id: int | None = None, q: str | None = None):
        rows, total = ctx.s.repo.query_images(offset=offset, limit=limit, year=year, year_from=year_from,
                                              year_to=year_to, unknown_year=unknown_year,
                                              source_id=source_id, q=q)
        items = [dict(r) for r in rows]
        if not request.state.is_local:
            for item in items:
                item.pop("path", None)
        return {"total": total, "items": items}

    @app.get("/api/search")
    def search(request: Request, q: str = Query("", max_length=2048),
               mode: Literal["semantic", "filename"] = "semantic",
               year: int | None = None, unknown_year: bool | None = None,
               offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=500),
               sort: Literal["relevance", "newest", "oldest", "filename"] = "relevance",
               person_id: list[str] = Query(default=[]),
               person_name: list[str] = Query(default=[])):
        from .embeddings import resolve_model_key

        nonlocal search_model
        if (len(person_id) + len(person_name) > 50
                or any(not value.strip() or len(value) > 256 for value in person_id + person_name)):
            raise AtlasError("Ungültige Personenfilter.")
        model_id = resolve_model_key(ctx.config.model)
        with search_lock:
            embedder = None
            if mode == "semantic" and q.strip() and not ctx.s.sync.running:
                active = ctx.s.sync.active_embedder
                if active and active.info.id == model_id:
                    embedder = active
                else:
                    key = (model_id, ctx.config.device, ctx.s.root)
                    if not search_model or search_model[0] != key:
                        try:
                            search_model = (key, offline_text_model(*key))
                        except Exception:
                            search_model = None
                    if search_model:
                        embedder = search_model[1]
            return search_images(
                ctx.s.repo, q=q, mode=mode, year=year, unknown_year=unknown_year,
                offset=offset, limit=limit, sort=sort, person_ids=person_id,
                person_names=person_name, person_adapter=person_adapter,
                model_id=model_id, embedder=embedder, local=request.state.is_local)

    @app.get("/api/years")
    def years():
        hist, unknown = ctx.s.repo.year_histogram()
        return {"years": [{"year": y, "count": n} for y, n in hist], "unknown": unknown}

    def _cluster_data(force: bool = False, assignment_threshold: float | None = None,
                      assignment_mode: str = "adaptive", diagnostics: bool = False,
                      year: int | None = None,
                      year_from: int | None = None, year_to: int | None = None,
                      unknown_year: bool | None = None, offset: int = 0, limit: int = 500):
        from .embeddings import resolve_model_key

        model_id = resolve_model_key(ctx.config.model)
        if not model_id.startswith("open_clip:"):
            return {"semantic": False, "model_id": model_id, "clusters": [], "outliers": [],
                    "outlier_count": 0, "initial_outlier_count": 0, "assigned_count": 0,
                    "core_count": 0, "cluster_total": 0, "next_offset": None,
                    "assignment_mode": assignment_mode,
                    "assignment_threshold": assignment_threshold,
                    "reason": "Der Farb-Fallback ermöglicht keine semantische Clusterung."}
        repo = ctx.s.repo
        model = next((m for m in repo.list_models() if m["id"] == model_id), None)
        if not model or model["backend"] != "open_clip":
            return {"semantic": True, "model_id": model_id, "clusters": [], "outliers": [],
                    "outlier_count": 0, "initial_outlier_count": 0, "assigned_count": 0,
                    "core_count": 0, "cluster_total": 0, "next_offset": None,
                    "assignment_mode": assignment_mode,
                    "assignment_threshold": assignment_threshold,
                    "reason": "Für dieses Modell sind noch keine Embeddings vorhanden."}
        ids, matrix = repo.load_matrix(model_id)
        if not len(ids):
            return {"semantic": True, "model_id": model_id, "clusters": [], "outliers": [],
                    "outlier_count": 0, "initial_outlier_count": 0, "assigned_count": 0,
                    "core_count": 0, "cluster_total": 0, "next_offset": None, "computed_at": None,
                    "assignment_mode": assignment_mode, "assignment_threshold": assignment_threshold}
        active_threshold = assignment_threshold if assignment_mode == "manual" else None
        fingerprint = embedding_fingerprint(model_id, model["version"], ids, matrix,
                                            active_threshold, ASSIGNMENT_MARGIN, assignment_mode)
        cached = None if force else repo.get_cluster_layout(model_id, fingerprint)
        cached_clusters = json.loads(cached["clusters_json"]) if cached else None
        text_encoder_available = openclip.is_available()
        if cached_clusters is not None and cached_labels_are_current(
                cached_clusters, text_encoder_available):
            clusters = cached_clusters
            layout_diagnostics = json.loads(cached["diagnostics_json"])
            computed_at = cached["computed_at"]
        else:
            previous = repo.get_latest_cluster_layout(model_id)
            previous_clusters = json.loads(previous["clusters_json"]) if previous else None
            layout = layout_embeddings(ids, matrix, previous_clusters=previous_clusters,
                                       assignment_threshold=active_threshold,
                                       assignment_mode=assignment_mode)
            clusters = layout["clusters"]
            layout_diagnostics = layout["diagnostics"]
            embedder = ctx.s.sync.embedder_factory()
            label_clusters(clusters, ids, matrix, model_id, model["version"], embedder,
                           ctx.s.root / "models")
            repo.store_cluster_layout(model_id, fingerprint, clusters, layout["points"],
                                      layout_diagnostics)
            computed_at = repo.get_cluster_layout(model_id, fingerprint)["computed_at"]
        if year is not None:
            year_from = year_to = year
            unknown_year = False
        counts = repo.cluster_image_counts(model_id, year_from=year_from, year_to=year_to,
                                           unknown_year=unknown_year)
        assigned_counts = repo.cluster_assignment_counts(
            model_id, year_from=year_from, year_to=year_to, unknown_year=unknown_year)
        for cluster in clusters:
            cluster["count"] = counts.get(cluster["id"], 0)
            cluster["assigned_count"] = assigned_counts.get(cluster["id"], 0)
            cluster["core_count"] = cluster["count"] - cluster["assigned_count"]
        visible = [cluster for cluster in clusters if cluster["count"]]
        cluster_total = len(visible)
        selected_clusters = visible[offset:offset + limit]
        map_points = repo.cluster_preview_points(
            model_id, [cluster["id"] for cluster in selected_clusters],
            year_from=year_from, year_to=year_to, unknown_year=unknown_year)
        if any(value is not None for value in (year_from, year_to, unknown_year)):
            for cluster in selected_clusters:
                representative_rows, _ = repo.query_cluster_images(
                    model_id, cluster["id"], limit=3, year_from=year_from,
                    year_to=year_to, unknown_year=unknown_year)
                cluster["representatives"] = [int(row["id"]) for row in representative_rows]
        for cluster in selected_clusters:
            cluster["map_points"] = map_points.get(cluster["id"], [])
        outlier_count = repo.count_cluster_outliers(
            model_id, year_from=year_from, year_to=year_to, unknown_year=unknown_year)
        outliers = [dict(row) for row in repo.cluster_outliers(
            model_id, limit=300, year_from=year_from, year_to=year_to, unknown_year=unknown_year)]
        assigned_count = sum(cluster["assigned_count"] for cluster in visible)
        core_count = sum(cluster["core_count"] for cluster in visible)
        next_offset = offset + len(selected_clusters) if offset + len(selected_clusters) < cluster_total else None
        response = {"semantic": True, "model_id": model_id, "clusters": selected_clusters,
                    "cluster_total": cluster_total, "next_offset": next_offset,
                    "outliers": outliers, "outlier_count": outlier_count,
                    "initial_outlier_count": outlier_count + assigned_count,
                    "assigned_count": assigned_count, "core_count": core_count,
                    "assignment_mode": assignment_mode,
                    "assignment_threshold": active_threshold,
                    "manual_assignment_threshold": assignment_threshold or DEFAULT_ASSIGNMENT_THRESHOLD,
                    "computed_at": computed_at}
        if diagnostics:
            response["diagnostics"] = layout_diagnostics
        return response

    @app.get("/api/clusters")
    def clusters(request: Request, year: int | None = None, year_from: int | None = None,
                 year_to: int | None = None, unknown_year: bool | None = None,
                 diagnostics: bool = False, offset: int = Query(0, ge=0),
                 limit: int = Query(500, ge=1, le=500)):
        mode = ctx.config.cluster_assignment_mode
        threshold = ctx.config.cluster_assignment_threshold
        return _cluster_data(assignment_threshold=threshold, assignment_mode=mode,
                             diagnostics=diagnostics and request.state.is_local,
                             year=year, year_from=year_from, year_to=year_to,
                             unknown_year=unknown_year, offset=offset, limit=limit)

    @app.post("/api/clusters/recalculate")
    def recalculate_clusters(body: ClusterRecalculateBody | None = None):
        if body is not None:
            fields_set = getattr(body, "model_fields_set", None)
            if fields_set is None:
                fields_set = getattr(body, "__fields_set__", set())
            if body.assignment_mode is not None:
                ctx.config.cluster_assignment_mode = body.assignment_mode
                if "assignment_threshold" in fields_set:
                    if body.assignment_threshold is not None:
                        ctx.config.cluster_assignment_threshold = body.assignment_threshold
                elif (body.assignment_mode == "manual"
                      and ctx.config.cluster_assignment_threshold is None):
                    ctx.config.cluster_assignment_threshold = DEFAULT_ASSIGNMENT_THRESHOLD
            else:
                if "assignment_threshold" not in fields_set:
                    ctx.config.cluster_assignment_mode = "manual"
                    ctx.config.cluster_assignment_threshold = DEFAULT_ASSIGNMENT_THRESHOLD
                elif body.assignment_threshold is None:
                    ctx.config.cluster_assignment_mode = "dbscan"
                    ctx.config.cluster_assignment_threshold = None
                else:
                    ctx.config.cluster_assignment_mode = "manual"
                    ctx.config.cluster_assignment_threshold = body.assignment_threshold
            ctx.store.save()
        mode = ctx.config.cluster_assignment_mode
        threshold = ctx.config.cluster_assignment_threshold
        return _cluster_data(force=True, assignment_threshold=threshold,
                             assignment_mode=mode)

    @app.get("/api/clusters/{cluster_id}/images")
    def cluster_images(cluster_id: str, request: Request, offset: int = Query(0, ge=0),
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
        items = [dict(row) for row in rows]
        if not request.state.is_local:
            for item in items:
                item.pop("path", None)
        return {"total": total, "items": items}

    def _image(image_id: int):
        row = ctx.s.repo.get_image(image_id)
        if not row:
            raise NotFoundError("Bild nicht gefunden.")
        return row

    @app.get("/api/images/{image_id}")
    def image_detail(image_id: int, request: Request):
        row = _image(image_id)
        if request.state.is_local:
            return dict(row)
        return {key: row[key] for key in ("id", "filename", "width", "height", "format",
                                          "taken_at", "taken_year", "size", "status")}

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
