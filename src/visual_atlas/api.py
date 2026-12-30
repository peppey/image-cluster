"""HTTP-API (nur localhost) und Auslieferung der statischen UI."""
from __future__ import annotations

import asyncio
import ipaddress
import json
import re
import secrets
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Literal
from urllib.parse import urlparse

import numpy as np
from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictBool

from . import __version__, storage
from .app import AppContext
from .auth import hash_password, verify_password
from .clustering import (ASSIGNMENT_MARGIN, DEFAULT_ASSIGNMENT_THRESHOLD,
                         embedding_fingerprint, layout_embeddings)
from .cluster_hierarchy import build_cluster_hierarchy, theme_layout, theme_radius
from .embeddings import openclip
from .embeddings.base import ImageEmbedder
from .errors import AtlasError, ConflictError, NotFoundError
from .search import ConfirmedPersonAdapter, PersonAdapter, search_images
from .semantic_labels import cached_labels_are_current, label_clusters

STATIC = Path(__file__).parent / "static"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]", "::1"}


class PathBody(BaseModel):
    path: str
    source_type: Literal["local", "shared", "nas"] = "local"
    source_id: str | None = None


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
    shared_cache_path: str | None = None
    shared_cache_writer: bool | None = None


class RebuildBody(BaseModel):
    model_id: str | None = None
    start: bool = True


class ClusterRecalculateBody(BaseModel):
    assignment_threshold: float | None = Field(
        default=DEFAULT_ASSIGNMENT_THRESHOLD, ge=0.50, le=0.98)
    assignment_mode: Literal["adaptive", "manual", "dbscan"] | None = None
    person_weight: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)


class FaceSettingsBody(BaseModel):
    enabled: bool
    yunet_path: str | None = None
    sface_path: str | None = None


class FaceModelImportBody(BaseModel):
    kind: Literal["yunet", "sface"]
    trusted: StrictBool

    class Config:
        extra = "forbid"


class FaceModelDownloadBody(BaseModel):
    kind: Literal["yunet", "sface"]
    consent: StrictBool

    class Config:
        extra = "forbid"


class FaceModelDownloadCancelBody(BaseModel):
    job_id: str = Field(min_length=1, max_length=64)

    class Config:
        extra = "forbid"


class PersonBody(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class PersonTargetBody(BaseModel):
    target_id: str = Field(min_length=1, max_length=64)


class FaceAssignmentBody(BaseModel):
    person_id: str = Field(min_length=1, max_length=64)


class FaceSuggestionDecisionBody(FaceAssignmentBody):
    accept: StrictBool
    broader: StrictBool = False


class LanPasswordBody(BaseModel):
    password: str = Field(min_length=1, max_length=256)


class LoginBody(BaseModel):
    password: str = Field(max_length=256)


def create_app(ctx: AppContext | None = None, *, lan_enabled: bool = False,
               allowed_hosts: list[str] | None = None,
               person_adapter: PersonAdapter | None = None,
               enable_native_reveal: bool = False,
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
    app = FastAPI(title="Fotoatlas", version=__version__)
    app.state.ctx = ctx
    app.state.lan_enabled = lan_enabled
    sessions: dict[str, float] = {}
    login_attempts: dict[str, list[float]] = {}
    auth_lock = threading.RLock()
    session_lifetime = 12 * 60 * 60
    search_lock = threading.Lock()
    search_model: tuple[tuple[str, str, Path], ImageEmbedder] | None = None
    face_download_lock = threading.Lock()
    face_download_cancel: threading.Event | None = None
    face_download_job: dict[str, object] = {
        "id": None, "state": "idle", "kind": None, "received": 0, "total": 0,
        "message": "", "phase": None,
    }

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

    def face_metadata_path(path: str) -> bool:
        return (path.startswith(("/api/faces", "/api/people"))
                or (path.startswith("/api/images/") and path.rstrip("/").endswith("/faces")))

    def sensitive_metadata_request(request: Request) -> bool:
        return (face_metadata_path(request.url.path)
                or request.url.path.rstrip("/") == "/api/search"
                or (request.url.path.rstrip("/") == "/api/images"
                    and "person_id" in request.query_params))

    def is_local_only(request: Request) -> bool:
        path, method = request.url.path, request.method
        return (
            face_metadata_path(path)
            or (path.startswith("/api/images/") and path.rstrip("/").endswith("/reveal-location"))
            or (path.rstrip("/") == "/api/search"
                and ("person_id" in request.query_params or "person_name" in request.query_params))
            or path in {"/api/dialog/folder", "/api/dialog/file", "/api/faces/models/import",
                     "/api/faces/models/download", "/api/faces/models/download/status",
                     "/api/faces/models/download/cancel",
                     "/api/storage", "/api/storage/check", "/api/storage/set",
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

    @app.middleware("http")
    async def no_store_sensitive_metadata(request: Request, call_next):
        response = await call_next(request)
        if sensitive_metadata_request(request):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/session")
    def session_status(request: Request):
        return {"lan_enabled": lan_enabled, "authenticated": request.state.authenticated,
                "local": request.state.is_local, "admin": request.state.is_local,
                "reveal_location": enable_native_reveal and not lan_enabled and request.state.is_local}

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

    @app.exception_handler(Exception)
    async def unhandled_error(request: Request, exc: Exception):
        # ServerErrorMiddleware erzeugt 500-Antworten außerhalb der HTTP-Middleware.
        headers = {"Cache-Control": "no-store"} if sensitive_metadata_request(request) else None
        return Response("Internal Server Error", status_code=500, media_type="text/plain", headers=headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        if (request.url.path.startswith(("/api/faces", "/api/people"))
                or request.url.path.endswith("/faces")):
            return JSONResponse({"error": {"code": "invalid_request",
                                           "message": "Ungültige Anfrage."}}, status_code=422)
        from fastapi.exception_handlers import request_validation_exception_handler
        return await request_validation_exception_handler(request, exc)

    @contextmanager
    def face_access(*, enabled: bool = True, load: bool = True):
        with ctx._lock:
            service = ctx.s
            with service.sync._lock:
                if service.sync.running:
                    raise ConflictError("Während der Synchronisation ist die Gesichtsverwaltung gesperrt.")
                if enabled and not ctx.config.face_enabled:
                    raise ConflictError("Die Gesichtsfunktion ist deaktiviert.")
                try:
                    yield service.face_store() if load else service
                except AtlasError:
                    raise
                except Exception:
                    raise AtlasError("Gesichtsverwaltung fehlgeschlagen.") from None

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
        return {"id": ctx.add_source(body.path, body.source_type, body.source_id)}

    @app.delete("/api/sources/{source_id}")
    def remove_source(source_id: int):
        ctx.remove_source(source_id)
        return {"ok": True}

    # ---------- Sync ----------
    @app.post("/api/sync")
    def sync_start(body: SyncBody | None = None):
        with ctx._lock:
            return ctx.s.sync.start(body.source_ids if body else None).snapshot()

    @app.post("/api/sync/cancel")
    def sync_cancel():
        ctx.s.sync.cancel()
        return ctx.s.sync.job.snapshot()

    @app.get("/api/sync/status")
    def sync_status():
        return ctx.s.sync.job.snapshot()

    # ---------- Gesichter (nur lokal) ----------
    def face_settings_data():
        from .faces import discover_face_models, face_model_download_info
        discovered = (discover_face_models(ctx.s.root)
                      if ctx.configured and (not ctx.config.face_yunet_path or not ctx.config.face_sface_path)
                      else {"yunet": None, "sface": None})
        yunet = ctx.config.face_yunet_path or discovered["yunet"]
        sface = ctx.config.face_sface_path or discovered["sface"]
        return {"enabled": ctx.config.face_enabled, "yunet_path": yunet,
                "sface_path": sface, "yunet_available": bool(yunet),
                "sface_available": bool(sface),
                "license": {"yunet": "OpenCV Zoo: MIT", "sface": "OpenCV Zoo: Apache-2.0",
                            "notice": "Rechte/Trainerdaten selbst prüfen; keine Gewichte gebündelt."},
                "download_models": face_model_download_info()}

    @app.get("/api/faces/settings")
    def face_settings():
        with face_access(enabled=False, load=False):
            return face_settings_data()

    @app.post("/api/faces/models/import")
    def import_face_model(body: FaceModelImportBody):
        if not body.trusted:
            raise AtlasError("Die vertrauenswürdige Modellherkunft muss bestätigt werden.")
        with face_access(enabled=False, load=False):
            pass
        title = "Vertrauenswürdiges YuNet-ONNX wählen" if body.kind == "yunet" else "Vertrauenswürdiges SFace-ONNX wählen"
        cmd = ([sys.executable, "--pick-file", title] if getattr(sys, "frozen", False)
               else [sys.executable, "-m", "visual_atlas.dialog", "--file", title])
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        except (OSError, subprocess.SubprocessError, UnicodeError):
            raise AtlasError("Dateiauswahl nicht verfügbar.") from None
        if result.returncode != 0:
            raise AtlasError("Dateiauswahl nicht verfügbar.") from None
        selected = result.stdout.rstrip("\r\n")
        if not selected:
            return {"cancelled": True}
        from .faces import (discard_face_registration, import_face_model,
                            pinned_face_model_sha256, register_face_model,
                            selected_checksum_sha256, verify_face_model)
        model_path = Path(selected)
        expected_sha256 = pinned_face_model_sha256(body.kind, model_path.name)
        if expected_sha256 is None:
            checksum_title = "Vertrauenswürdige SHA-256-Datei wählen"
            checksum_cmd = (
                [sys.executable, "--pick-checksum", checksum_title]
                if getattr(sys, "frozen", False)
                else [sys.executable, "-m", "visual_atlas.dialog", "--checksum", checksum_title]
            )
            try:
                checksum_result = subprocess.run(
                    checksum_cmd, capture_output=True, text=True, timeout=600)
            except (OSError, subprocess.SubprocessError, UnicodeError):
                raise AtlasError("Dateiauswahl der Prüfsumme nicht verfügbar.") from None
            if checksum_result.returncode != 0:
                raise AtlasError("Dateiauswahl der Prüfsumme nicht verfügbar.") from None
            checksum_path = checksum_result.stdout.rstrip("\r\n")
            if not checksum_path:
                return {"cancelled": True}
            try:
                expected_sha256 = selected_checksum_sha256(Path(checksum_path), model_path)
            except (OSError, ValueError):
                raise AtlasError("Prüfsummendatei muss unabhängig gewählt sein und exakt zum Modell passen.") from None
        with face_access(enabled=False, load=False) as service:
            try:
                target = import_face_model(model_path, service.root, body.kind, expected_sha256)
                registration = register_face_model(service.root, target, body.kind, expected_sha256)
                attribute = "face_yunet_path" if body.kind == "yunet" else "face_sface_path"
                old_path, old_store = getattr(ctx.config, attribute), service._face_store
                setattr(ctx.config, attribute, str(target))
                service._face_store = None
                try:
                    if ctx.config.face_enabled:
                        verify_face_model(service.root, body.kind, target)
                        other_kind = "sface" if body.kind == "yunet" else "yunet"
                        other_path = getattr(ctx.config, f"face_{other_kind}_path")
                        try:
                            if not other_path:
                                raise ValueError("Modell fehlt")
                            verify_face_model(service.root, other_kind, Path(other_path))
                        except Exception:
                            # Eine aktivierte Altkonfiguration kann schrittweise neu
                            # importiert werden, bleibt aber bis dahin nicht ladbar.
                            pass
                        else:
                            service.face_store()
                            service.repo.clear_cluster_layouts()
                    ctx.store.save()
                except Exception:
                    setattr(ctx.config, attribute, old_path)
                    service._face_store = old_store
                    try:
                        discard_face_registration(service.root, registration)
                    except (OSError, ValueError):
                        pass
                    raise
            except Exception:
                raise AtlasError("Modellimport fehlgeschlagen. Vertrauenswürdige Prüfsumme, "
                                 "Modelltyp, OpenCV und private Dateirechte prüfen.") from None
            return {"cancelled": False, **face_settings_data()}

    def face_download_snapshot():
        with face_download_lock:
            return dict(face_download_job)

    def update_face_download(job_id: str, **values):
        with face_download_lock:
            if face_download_job["id"] == job_id:
                face_download_job.update(values)

    def run_face_model_download(job_id: str, kind: str, cancel: threading.Event) -> None:
        from .faces import (FaceModelDownloadCancelled, discard_face_registration,
                            discard_imported_face_model, discover_face_models,
                            download_face_model,
                            _FACE_DOWNLOAD_TIMEOUT, face_model_download_info,
                            pinned_face_model_sha256,
                            register_face_model, verify_face_model)

        target = None
        target_root = None
        registration = None
        received_bytes = 0
        model_info = face_model_download_info()[kind]
        deadline = time.monotonic() + _FACE_DOWNLOAD_TIMEOUT
        outcome = "failed"
        outcome_message = "Modell konnte nicht verifiziert oder gespeichert werden."
        try:
            with face_download_lock:
                if face_download_job["id"] != job_id:
                    return
                if cancel.is_set() or face_download_job["state"] == "cancelling":
                    raise FaceModelDownloadCancelled
                if face_download_job["state"] != "running":
                    raise FaceModelDownloadCancelled
                face_download_job.update(phase="downloading", received=0,
                                         message="Verbindung zu OpenCV Zoo wird hergestellt.")
            with face_access(enabled=False, load=False) as service:
                target_root = service.root
                if (getattr(ctx.config, f"face_{kind}_path")
                        or discover_face_models(target_root)[kind]):
                    outcome = "failed"
                    outcome_message = ("Ein lokales Modell wurde inzwischen gefunden "
                                       "und bleibt unverändert.")
                    return

            def progress(received, total):
                nonlocal received_bytes
                received_bytes = received
                update_face_download(job_id, received=received, total=total)

            target = download_face_model(target_root, kind, cancelled=cancel,
                                        progress=progress, deadline=deadline)
            with face_download_lock:
                cancelled_before_verify = (
                    cancel.is_set() or face_download_job["id"] != job_id)
                deadline_before_verify = time.monotonic() >= deadline
                if not cancelled_before_verify and not deadline_before_verify:
                    face_download_job.update(
                        phase="verifying",
                        message="Modellintegrität und OpenCV-Kompatibilität geprüft.")
            if cancelled_before_verify:
                discard_imported_face_model(target_root, target)
                target = None
                raise FaceModelDownloadCancelled
            if deadline_before_verify:
                raise TimeoutError("Modell-Download-Zeitlimit erreicht")

            with face_access(enabled=False, load=False) as service:
                if service.root != target_root:
                    raise ValueError("Der Speicherort wurde während des Downloads geändert.")
                if (getattr(ctx.config, f"face_{kind}_path")
                        or discover_face_models(target_root)[kind]):
                    raise FileExistsError("Ein lokales Modell wurde inzwischen importiert.")
                with face_download_lock:
                    cancelled_before_commit = (
                        cancel.is_set() or face_download_job["id"] != job_id
                        or face_download_job["state"] != "running")
                    if not cancelled_before_commit:
                        if face_download_job["id"] == job_id:
                            face_download_job.update(
                            phase="committing",
                            message="Speichere das geprüfte Modell lokal.")
                if cancelled_before_commit:
                    discard_imported_face_model(target_root, target)
                    target = None
                    raise FaceModelDownloadCancelled
                if time.monotonic() >= deadline:
                    raise TimeoutError("Modell-Download-Zeitlimit erreicht")
                digest = pinned_face_model_sha256(kind, model_info["filename"])
                registration = register_face_model(target_root, target, kind, digest)
                attribute = f"face_{kind}_path"
                old_path, old_store = getattr(ctx.config, attribute), service._face_store
                setattr(ctx.config, attribute, str(target))
                service._face_store = None
                try:
                    if ctx.config.face_enabled:
                        verify_face_model(target_root, kind, target)
                        other_kind = "sface" if kind == "yunet" else "yunet"
                        other_path = getattr(ctx.config, f"face_{other_kind}_path")
                        try:
                            if not other_path:
                                raise ValueError("Modell fehlt")
                            verify_face_model(target_root, other_kind, Path(other_path))
                        except Exception:
                            pass
                        else:
                            service.face_store()
                            service.repo.clear_cluster_layouts()
                    ctx.store.save()
                except Exception:
                    setattr(ctx.config, attribute, old_path)
                    service._face_store = old_store
                    raise
                outcome = "completed"
                outcome_message = ("Modell geprüft und lokal gespeichert. "
                                   "Gesichtserkennung bleibt unverändert.")
                return
        except FaceModelDownloadCancelled:
            outcome = "cancelled"
            outcome_message = "Download abgebrochen; vorhandene Modelle bleiben erhalten."
        except FileExistsError:
            if cancel.is_set():
                outcome = "cancelled"
                outcome_message = "Download abgebrochen; vorhandene Modelle bleiben erhalten."
            else:
                outcome = "failed"
                outcome_message = ("Ein lokales Modell wurde inzwischen importiert "
                                   "und bleibt unverändert.")
        except (OSError, TimeoutError):
            if cancel.is_set():
                outcome = "cancelled"
                outcome_message = "Download abgebrochen; vorhandene Modelle bleiben erhalten."
            else:
                outcome = "failed"
                outcome_message = ("Download nicht möglich oder Zeitlimit erreicht. "
                                   "Internetverbindung prüfen oder Modell manuell importieren.")
        except Exception:
            if cancel.is_set():
                outcome = "cancelled"
                outcome_message = "Download abgebrochen; vorhandene Modelle bleiben erhalten."
            else:
                outcome = "failed"
                outcome_message = ("Modell konnte nicht verifiziert oder gespeichert werden. "
                                   "Vorhandene Modelle bleiben erhalten; erneut versuchen oder manuell importieren.")
        finally:
            with face_download_lock:
                if face_download_job["id"] == job_id:
                    face_download_job.update(
                        state="cleaning", phase="cleanup",
                        message="Download abschließen und temporäre Dateien bereinigen.")
            cleanup_failed = False
            if target is not None and outcome != "completed":
                cleanup_failed = False
                if target_root is not None and registration:
                    try:
                        discard_face_registration(target_root, registration)
                    except Exception:
                        cleanup_failed = True
                if target_root is not None:
                    try:
                        discard_imported_face_model(target_root, target)
                    except Exception:
                        cleanup_failed = True
                if cleanup_failed:
                    outcome = "failed"
                    outcome_message = ("Download fehlgeschlagen; ein geprüftes Modell konnte nicht sicher "
                                       "zurückgerollt werden und kann lokal vorhanden sein. Die "
                                       "Gesichtserkennung bleibt unverändert.")
            with face_download_lock:
                if face_download_job["id"] == job_id:
                    face_download_job.update(
                        state=outcome, kind=kind, phase=None,
                        received=(model_info["size"] if outcome == "completed" and
                                  "model_info" in locals() else received_bytes),
                        total=(model_info["size"] if "model_info" in locals() else
                               face_download_job["total"]),
                        message=outcome_message)

    @app.post("/api/faces/models/download")
    def start_face_model_download(body: FaceModelDownloadBody):
        nonlocal face_download_cancel
        if not body.consent:
            raise AtlasError("Der Modell-Download muss ausdrücklich bestätigt werden.")
        with face_access(enabled=False, load=False) as service:
            from .faces import discover_face_models
            if (getattr(ctx.config, f"face_{body.kind}_path")
                    or discover_face_models(service.root)[body.kind]):
                raise ConflictError("Ein lokales Modell ist bereits vorhanden und bleibt unverändert.")
        with face_download_lock:
            if face_download_job["state"] in ("running", "cancelling", "cleaning"):
                raise ConflictError("Ein Modell-Download läuft bereits.")
            cancel = threading.Event()
            face_download_cancel = cancel
            job_id = secrets.token_hex(16)
            from .faces import face_model_download_info
            model_info = face_model_download_info()[body.kind]
            face_download_job.update({
                "id": job_id, "state": "running", "kind": body.kind, "received": 0,
                "total": model_info["size"], "phase": "downloading",
                "message": "Download wird vorbereitet.",
            })
            threading.Thread(target=run_face_model_download, args=(job_id, body.kind, cancel),
                             daemon=True).start()
            return dict(face_download_job)

    @app.get("/api/faces/models/download/status")
    def face_model_download_status():
        return face_download_snapshot()

    @app.post("/api/faces/models/download/cancel")
    def cancel_face_model_download(body: FaceModelDownloadCancelBody):
        with face_download_lock:
            if (face_download_job["id"] == body.job_id
                    and face_download_job["state"] == "running"
                    and face_download_job["phase"] in ("downloading", "verifying")
                    and face_download_cancel):
                face_download_cancel.set()
                face_download_job.update(
                    state="cancelling", message="Download wird abgebrochen …")
            return dict(face_download_job)

    @app.put("/api/faces/settings")
    def put_face_settings(body: FaceSettingsBody):
        with face_access(enabled=False, load=False) as service:
            from .faces import discover_face_models
            discovered = (discover_face_models(service.root)
                          if not ctx.config.face_yunet_path or not ctx.config.face_sface_path
                          else {"yunet": None, "sface": None})
            selected_yunet = ctx.config.face_yunet_path or discovered["yunet"]
            selected_sface = ctx.config.face_sface_path or discovered["sface"]
            if ((body.yunet_path is not None and body.yunet_path != selected_yunet)
                    or (body.sface_path is not None and body.sface_path != selected_sface)):
                raise AtlasError("Modellpfade können nur über den lokalen Import geändert werden.")
            yunet_path = selected_yunet if body.enabled else ctx.config.face_yunet_path
            sface_path = selected_sface if body.enabled else ctx.config.face_sface_path
            if body.enabled and (not yunet_path or not sface_path
                                  or not Path(yunet_path or "").is_absolute()
                                  or not Path(sface_path or "").is_absolute()):
                raise AtlasError("Bitte YuNet- und SFace-ONNX-Dateien auswählen.")
            old = (ctx.config.face_enabled, ctx.config.face_yunet_path,
                   ctx.config.face_sface_path, service._face_store,
                   ctx.config.cluster_person_weight)
            ctx.config.face_enabled = body.enabled
            ctx.config.face_yunet_path = yunet_path
            ctx.config.face_sface_path = sface_path
            service._face_store = None
            try:
                if body.enabled:
                    service.face_store()
                if not body.enabled or old[:3] != (body.enabled, body.yunet_path, body.sface_path):
                    service.repo.clear_cluster_layouts()
                if not body.enabled:
                    ctx.config.cluster_person_weight = 0.0
                ctx.store.save()
            except Exception as exc:
                (ctx.config.face_enabled, ctx.config.face_yunet_path,
                 ctx.config.face_sface_path, service._face_store,
                 ctx.config.cluster_person_weight) = old
                if isinstance(exc, AtlasError):
                    raise
                raise AtlasError("Gesichtsfunktion konnte nicht aktiviert werden. "
                                 "Bitte lokale Modelle und private Dateirechte prüfen.") from None
            return face_settings_data()

    @app.delete("/api/faces/index")
    def delete_face_index():
        with face_access(enabled=False, load=False) as service:
            service.repo.clear_cluster_layouts()
            old_enabled = ctx.config.face_enabled
            old_weight = ctx.config.cluster_person_weight
            ctx.config.face_enabled = False
            ctx.config.cluster_person_weight = 0.0
            try:
                ctx.store.save()
            except Exception:
                ctx.config.face_enabled = old_enabled
                ctx.config.cluster_person_weight = old_weight
                raise
            service._face_store = None
            c = service.db.conn()
            exists = c.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='face_scans'").fetchone()
            if exists:
                with service.db.tx() as c:
                    c.execute("PRAGMA secure_delete=ON")
                    c.execute("DELETE FROM face_scans")
                    c.execute("DELETE FROM face_people")
                    if c.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                                 "AND name='face_revisions'").fetchone():
                        c.execute("DELETE FROM face_revisions")
                if service.db.conn().execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                    raise ConflictError("Index gelöscht und deaktiviert; die Bereinigung des "
                                        "Datenbankjournals ist noch blockiert. Bitte erneut versuchen.")
            return {"ok": True, "enabled": False}

    @app.get("/api/faces/images")
    def face_images(offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=500)):
        with face_access() as store:
            c = ctx.s.db.conn()
            clause = """FROM face_scans s JOIN images i ON i.id=s.image_id
                        WHERE i.status='available' AND i.sha256=s.image_sha AND s.model_hash=?"""
            total = c.execute(f"SELECT COUNT(*) {clause}", (store.model_hash,)).fetchone()[0]
            rows = c.execute(
                """SELECT s.image_id, COUNT(d.id) AS face_count,
                    COALESCE(SUM(d.state='unreviewed'), 0) AS unreviewed_count
                    FROM face_scans s JOIN images i ON i.id=s.image_id
                    LEFT JOIN face_detections d ON d.image_id=s.image_id
                    WHERE i.status='available' AND i.sha256=s.image_sha AND s.model_hash=?
                    GROUP BY s.image_id ORDER BY s.image_id LIMIT ? OFFSET ?""",
                (store.model_hash, limit, offset)).fetchall()
            return {"total": total, "items": [dict(row) for row in rows]}

    @app.get("/api/people")
    def people():
        with face_access() as store:
            return {"people": [{"id": person_id, "name": name} for person_id, name in store.people()]}

    @app.post("/api/people")
    def create_person(body: PersonBody):
        with face_access() as store:
            person_id = store.create_person(body.name)
            return {"id": person_id, "name": body.name.strip()}

    @app.patch("/api/people/{person_id}")
    def rename_person(person_id: str, body: PersonBody):
        with face_access() as store:
            store.rename_person(person_id, body.name)
            return {"ok": True}

    @app.delete("/api/people/{person_id}")
    def delete_person(person_id: str):
        with face_access() as store:
            store.delete_person(person_id)
            return {"ok": True}

    @app.post("/api/people/{source_id}/merge")
    def merge_people(source_id: str, body: PersonTargetBody):
        with face_access() as store:
            store.merge_people(source_id, body.target_id)
            return {"ok": True}

    @app.get("/api/people/{person_id}/faces")
    def person_faces(person_id: str):
        with face_access() as store:
            return {"faces": [asdict(face) for face in store.confirmed_faces(person_id)]}

    @app.get("/api/people/stacks")
    def named_person_stacks(offset: int = Query(0, ge=0), limit: int = Query(30, ge=1, le=30)):
        with face_access() as store:
            return store.named_stacks(offset=offset, limit=limit)

    @app.get("/api/faces/unnamed-stacks")
    def unnamed_face_stacks(after: str = Query("", max_length=64), limit: int = Query(100, ge=1, le=100),
                            broader: bool = False):
        with face_access() as store:
            page = store.unnamed_stacks(after=after, limit=limit, broader=broader)
            for group in page["items"]:
                group["faces"] = [{**item, "face": asdict(item["face"])} for item in group["faces"]]
            return page

    @app.get("/api/faces/unnamed-stacks/{group_id}/members")
    def unnamed_stack_members(group_id: str, offset: int = Query(0, ge=0), limit: int = Query(30, ge=1, le=50),
                              broader: bool = False):
        with face_access() as store:
            page = store.unnamed_stack_members(group_id, offset=offset, limit=limit, broader=broader)
            page["items"] = [{**item, "face": asdict(item["face"])} for item in page["items"]]
            return page

    @app.post("/api/faces/{face_id}/name")
    def name_unnamed_face(face_id: str, body: PersonBody):
        with face_access() as store:
            return {"person_id": store.name_unnamed_face(face_id, body.name)}

    @app.get("/api/people/{person_id}/suggestions")
    def person_suggestions(person_id: str, after: str = Query("", max_length=64),
                           limit: int = Query(50, ge=1, le=50), broader: bool = False):
        with face_access() as store:
            page = store.person_suggestions(person_id, after=after, limit=limit, broader=broader)
            page["items"] = [{**item, "face": asdict(item["face"])} for item in page["items"]]
            return page

    @app.post("/api/faces/{face_id}/suggestion/decision")
    def face_suggestion_decision(face_id: str, body: FaceSuggestionDecisionBody):
        with face_access() as store:
            store.decide_suggestion(face_id, body.person_id, accept=body.accept, broader=body.broader)
            return {"ok": True}

    @app.get("/api/images/{image_id}/faces")
    def image_faces(image_id: int):
        with face_access() as store:
            if not ctx.s.repo.get_image(image_id):
                raise NotFoundError("Bild nicht gefunden.")
            return {"faces": [asdict(face) for face in store.faces_for_image(image_id)]}

    @app.get("/api/faces/{face_id}/suggestion")
    def face_suggestion(face_id: str, broader: bool = False):
        with face_access() as store:
            suggestion = store.suggest(face_id, broader=broader)
            return {"suggestion": asdict(suggestion) if suggestion else None}

    @app.put("/api/faces/{face_id}/assignment")
    def assign_face(face_id: str, body: FaceAssignmentBody):
        with face_access() as store:
            store.assign(face_id, body.person_id)
            return {"ok": True}

    @app.post("/api/faces/{face_id}/unknown")
    def unknown_face(face_id: str):
        with face_access() as store:
            store.mark_unknown(face_id)
            return {"ok": True}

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
               source_id: int | None = None, q: str | None = None,
               person_id: list[str] | None = Query(None),
               person_mode: Literal["and", "or"] = "and",
               sort: Literal["date_asc", "date_desc", "added_asc", "added_desc"] = "date_desc"):
        if person_id and not request.state.is_local:
            return JSONResponse({"error": {"code": "forbidden",
                                           "message": "Personenfilter sind nur lokal verfügbar."}}, 403)
        if person_id and (len(person_id) > 100 or any(not item or len(item) > 64 for item in person_id)):
            raise AtlasError("Ungültiger Personenfilter.")
        if person_id:
            with face_access() as store:
                rows, total = ctx.s.repo.query_images(
                    offset=offset, limit=limit, year=year, year_from=year_from, year_to=year_to,
                    unknown_year=unknown_year, source_id=source_id, q=q, person_ids=person_id,
                    person_mode=person_mode, face_model_hash=store.model_hash, sort=sort)
        else:
            rows, total = ctx.s.repo.query_images(offset=offset, limit=limit, year=year, year_from=year_from,
                                                  year_to=year_to, unknown_year=unknown_year,
                                                  source_id=source_id, q=q, sort=sort,
                                                  use_mtime_fallback=request.state.is_local)
        items = [dict(r) for r in rows]
        if not request.state.is_local:
            for item in items:
                item.pop("path", None)
                if item["taken_at"] is None:
                    item.pop("creation_at", None)
        return {"total": total, "items": items}

    def search_embedder(model_id, mode, q):
        """Existing offline text model reuse; caller holds search_lock."""
        nonlocal search_model
        if mode != "semantic" or not q.strip() or ctx.s.sync.running:
            return None
        active = ctx.s.sync.active_embedder
        if active and active.info.id == model_id:
            return active
        key = (model_id, ctx.config.device, ctx.s.root)
        if not search_model or search_model[0] != key:
            try:
                search_model = (key, offline_text_model(*key))
            except Exception:
                search_model = None
        return search_model[1] if search_model else None

    @app.get("/api/faces/possible-search")
    def possible_search(q: str = Query("", max_length=2048), mode: Literal["semantic", "filename"] = "semantic",
                        year: int | None = None, unknown_year: bool | None = None,
                        after: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=50),
                        sort: Literal["relevance", "filename", "date_asc", "date_desc", "added_asc", "added_desc"] = "relevance",
                        person_id: list[str] = Query(default=[]), person_name: list[str] = Query(default=[]),
                        person_mode: Literal["and", "or"] = "and", ranked: bool = False):
        from .embeddings import resolve_model_key

        if (not person_id and not person_name or len(person_id) + len(person_name) > 50
                or any(not v.strip() or len(v) > 256 for v in person_id + person_name)):
            raise AtlasError("Ungültiger Personenfilter.")
        with search_lock, face_access() as store:
            adapter = ConfirmedPersonAdapter(store)
            selected = list(person_id)
            for name in set(person_name):
                matches = adapter.resolve_name(name)
                if len(matches) != 1:
                    raise AtlasError("Bitte Personen eindeutig auswählen.")
                selected.append(matches[0].id)
            page = (store.ranked_possible_search_ids(selected, person_mode=person_mode) if ranked else
                    store.possible_search_ids(selected, person_mode=person_mode, after=after, limit=limit))
            if page.get("status", "ok") != "ok":
                return {"items": [], "status": page["status"], "message": page["message"],
                        "examined": page["examined"], "next_after": None}
            model_id = resolve_model_key(ctx.config.model)
            result = search_images(ctx.s.repo, q=q, mode=mode, year=year, unknown_year=unknown_year,
                offset=0, limit=max(1, len(page["ids"])) if ranked else limit, sort=sort,
                person_ids=[], person_names=[], person_adapter=None,
                model_id=model_id, embedder=search_embedder(model_id, mode, q) if page["ids"] else None, local=True,
                candidate_ids=page["ids"])
            for item in result["items"]:
                item.pop("path", None)
                if ranked:
                    item.update(page["matches"][item["id"]])
            if ranked:
                result["items"].sort(key=lambda item: (-item["face_similarity"], item["id"]))
                total = len(result["items"])
                result["items"] = result["items"][after:after + limit]
                next_after = after + limit if after + limit < total else None
            else:
                next_after = page["next_after"]
            return {"items": result["items"], "status": result["status"], "message": result["message"],
                    "examined": page["examined"], "next_after": next_after if result["status"] == "ok" else None}

    @app.get("/api/search")
    def search(request: Request, q: str = Query("", max_length=2048),
               mode: Literal["semantic", "filename"] = "semantic",
               year: int | None = None, unknown_year: bool | None = None,
               offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=500),
               sort: Literal["relevance", "filename", "date_asc", "date_desc",
                             "added_asc", "added_desc"] = "relevance",
               person_id: list[str] = Query(default=[]),
               person_name: list[str] = Query(default=[]),
               person_mode: Literal["and", "or"] = "and",
               auto_person: bool = False):
        from .embeddings import resolve_model_key

        natural_person = re.search(r"(?:^|\s)mit\s+person\s+(.+?)\s*$", q, flags=re.IGNORECASE)
        if natural_person:
            person_name = [*person_name, natural_person.group(1).strip()]
            q = q[:natural_person.start()].strip()
        if (len(person_id) + len(person_name) > 50
                or any(not value.strip() or len(value) > 256 for value in person_id + person_name)):
            raise AtlasError("Ungültige Personenfilter.")
        if (person_id or person_name or auto_person) and not request.state.is_local:
            return JSONResponse({"error": {"code": "forbidden",
                                           "message": "Personensuche ist nur lokal verfügbar."}}, 403)
        model_id = resolve_model_key(ctx.config.model)
        with search_lock:
            def run(adapter: PersonAdapter | None, text: str = q, names: list[str] = person_name) -> dict:
                return search_images(
                    ctx.s.repo, q=text, mode=mode, year=year, unknown_year=unknown_year,
                    offset=offset, limit=limit, sort=sort, person_ids=person_id,
                    person_names=names, person_adapter=adapter,
                    model_id=model_id, embedder=search_embedder(model_id, mode, text),
                    local=request.state.is_local, person_mode=person_mode,
                    use_mtime_fallback=request.state.is_local)

            def exact_name(adapter: PersonAdapter) -> dict | None:
                # Match the entire name; never infer a person from a partial name or motif.
                if not adapter.resolve_name(q.strip()):
                    return None
                result = run(adapter, "", [q.strip()])
                result["person_query"] = q.strip()
                return result

            if person_id or person_name:
                if person_adapter is not None:
                    return run(person_adapter)
                with face_access() as store:
                    return run(ConfirmedPersonAdapter(store))
            if auto_person and mode == "semantic" and q.strip() and len(q.strip()) <= 256:
                # Main-search-only opt-in. If faces are disabled or temporarily unavailable,
                # ordinary motif search must still work.
                try:
                    if person_adapter is not None:
                        matched = exact_name(person_adapter)
                    elif ctx.config.face_enabled:
                        with face_access() as store:
                            matched = exact_name(ConfirmedPersonAdapter(store))
                    else:
                        matched = None
                except AtlasError:
                    matched = None
                if matched is not None:
                    return matched
            return run(None)

    @app.get("/api/years")
    def years():
        hist, unknown = ctx.s.repo.year_histogram()
        return {"years": [{"year": y, "count": n} for y, n in hist], "unknown": unknown}

    def _cluster_data(force: bool = False, assignment_threshold: float | None = None,
                      assignment_mode: str = "adaptive", diagnostics: bool = False,
                      year: int | None = None,
                      year_from: int | None = None, year_to: int | None = None,
                      unknown_year: bool | None = None, offset: int = 0, limit: int = 500,
                      person_ids: dict[int, set[str]] | None = None,
                      person_weight: float = 0.0,
                      metacluster_id: str | None = None):
        from .embeddings import resolve_model_key

        model_id = resolve_model_key(ctx.config.model)
        if not model_id.startswith("open_clip:"):
            return {"semantic": False, "model_id": model_id, "clusters": [], "metaclusters": [],
                    "outliers": [],
                    "outlier_count": 0, "initial_outlier_count": 0, "assigned_count": 0,
                    "core_count": 0, "cluster_total": 0, "next_offset": None,
                    "assignment_mode": assignment_mode,
                    "assignment_threshold": assignment_threshold,
                    "reason": "Der Farb-Fallback ermöglicht keine semantische Clusterung."}
        repo = ctx.s.repo
        model = next((m for m in repo.list_models() if m["id"] == model_id), None)
        if not model or model["backend"] != "open_clip":
            return {"semantic": True, "model_id": model_id, "clusters": [], "outliers": [],
                    "metaclusters": [],
                    "outlier_count": 0, "initial_outlier_count": 0, "assigned_count": 0,
                    "core_count": 0, "cluster_total": 0, "next_offset": None,
                    "assignment_mode": assignment_mode,
                    "assignment_threshold": assignment_threshold,
                    "reason": "Für dieses Modell sind noch keine Embeddings vorhanden."}
        ids, matrix = repo.load_matrix(model_id)
        if not len(ids):
            return {"semantic": True, "model_id": model_id, "clusters": [], "outliers": [],
                    "metaclusters": [],
                    "outlier_count": 0, "initial_outlier_count": 0, "assigned_count": 0,
                    "core_count": 0, "cluster_total": 0, "next_offset": None, "computed_at": None,
                    "assignment_mode": assignment_mode, "assignment_threshold": assignment_threshold}
        active_threshold = assignment_threshold if assignment_mode == "manual" else None
        fingerprint = embedding_fingerprint(model_id, model["version"], ids, matrix,
                                            active_threshold, ASSIGNMENT_MARGIN, assignment_mode,
                                            person_ids=person_ids, person_weight=person_weight)
        cached = None if force else repo.get_cluster_layout(model_id, fingerprint)
        cached_clusters = json.loads(cached["clusters_json"]) if cached else None
        text_encoder_available = openclip.is_available()
        def refresh_labels(groups):
            def local_encoder():
                # Read cached prompt vectors first. On a cache miss, only an
                # already local compatible text model may be opened; viewing
                # the map must not initiate a model download.
                try:
                    active = ctx.s.sync.active_embedder if not ctx.s.sync.running else None
                    embedder = active if active and active.info.id == model_id else offline_text_model(
                        model_id, ctx.config.device, ctx.s.root)
                    info = embedder.info
                    if (not info.semantic or info.id != model_id or info.version != model["version"]
                            or (info.dim is not None and info.dim != matrix.shape[1])):
                        return None
                    return embedder
                except Exception:
                    return None
            label_clusters(groups, ids, matrix, model_id, model["version"], None,
                           ctx.s.root / "models", embedder_loader=local_encoder)

        if cached_clusters is not None:
            clusters = cached_clusters
            layout_diagnostics = json.loads(cached["diagnostics_json"])
            computed_at = cached["computed_at"]
            if not cached_labels_are_current(clusters, text_encoder_available):
                members: dict[str, list[int]] = {}
                for cluster_id, image_id in repo.cluster_members(model_id):
                    members.setdefault(cluster_id, []).append(image_id)
                for cluster in clusters:
                    cluster["member_ids"] = members.get(cluster["id"], [])
                refresh_labels(clusters)
                repo.update_cluster_labels(model_id, fingerprint, clusters)
        else:
            previous = repo.get_latest_cluster_layout(model_id)
            previous_clusters = json.loads(previous["clusters_json"]) if previous else None
            layout = layout_embeddings(ids, matrix, previous_clusters=previous_clusters,
                                       assignment_threshold=active_threshold,
                                       assignment_mode=assignment_mode,
                                       person_ids=person_ids, person_weight=person_weight)
            clusters = layout["clusters"]
            layout_diagnostics = layout["diagnostics"]
            refresh_labels(clusters)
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
        assigned_count = sum(cluster["assigned_count"] for cluster in visible)
        core_count = sum(cluster["core_count"] for cluster in visible)
        image_positions = {int(image_id): index for index, image_id in enumerate(ids)}
        core_vectors: dict[str, list[np.ndarray]] = {}
        for cluster_id, image_id in repo.cluster_core_members(model_id):
            position = image_positions.get(image_id)
            if position is not None:
                core_vectors.setdefault(cluster_id, []).append(matrix[position])
        centroids = {}
        for cluster_id, vectors in core_vectors.items():
            centroid = np.asarray(vectors, dtype=np.float64).mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            if np.isfinite(centroid).all() and norm > 1e-12:
                centroids[cluster_id] = centroid / norm
        metaclusters = build_cluster_hierarchy(clusters, centroids)
        filtered = any(value is not None for value in (year_from, year_to, unknown_year))
        if filtered:
            all_time_counts = repo.cluster_image_counts(model_id)
            all_time_clusters = [
                {**cluster, "count": all_time_counts.get(cluster["id"], 0)}
                for cluster in clusters
            ]
            layout_themes = build_cluster_hierarchy(all_time_clusters, centroids)
        else:
            layout_themes = metaclusters
        theme_positions = {
            theme["id"]: index for index, theme in enumerate(layout_themes)
        }
        layout_total = len(layout_themes)
        positions = theme_layout(layout_themes, clusters)
        max_theme_count = max((theme["count"] for theme in layout_themes), default=1)
        for theme in metaclusters:
            theme["layout_index"] = theme_positions[theme["id"]]
            theme["layout_total"] = layout_total
            theme["layout_x"], theme["layout_y"] = positions[theme["id"]]
            theme["layout_radius"] = theme_radius(theme["count"], max_theme_count)
        if filtered:
            # Cached representatives are unfiltered image IDs; only paged leaf
            # geometry below receives representatives queried under this filter.
            for theme in metaclusters:
                for child in theme["children"]:
                    child["representative"] = None
        if metacluster_id is None and len(layout_themes) <= 16:
            # Small collections can show leaf image points directly in a
            # one-group theme; large collections retain the parent-only view.
            singles = [theme for theme in metaclusters if theme["cluster_count"] == 1]
            single_ids = [theme["children"][0]["id"] for theme in singles]
            previews = repo.cluster_preview_points(
                model_id, single_ids, year_from=year_from, year_to=year_to,
                unknown_year=unknown_year)
            geometry = {cluster["id"]: cluster for cluster in visible}
            for theme in singles:
                child_id = theme["children"][0]["id"]
                child = geometry[child_id]
                theme["preview"] = {
                    "x": child["x"], "y": child["y"], "radius": child["radius"],
                    "map_points": previews.get(child_id, []),
                }
        if metacluster_id is not None:
            selected_theme = next(
                (theme for theme in metaclusters if theme["id"] == metacluster_id), None)
            if selected_theme is None:
                raise NotFoundError("Themeninsel nicht gefunden.")
            child_ids = {child["id"] for child in selected_theme["children"]}
            visible = [cluster for cluster in visible if cluster["id"] in child_ids]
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
        next_offset = offset + len(selected_clusters) if offset + len(selected_clusters) < cluster_total else None
        public_clusters = [
            {key: value for key, value in cluster.items() if key not in {"member_ids", "label_reason"}}
            for cluster in selected_clusters
        ]
        label_summary = {status: sum(cluster.get("label_status") == status for cluster in visible)
                         for status in ("automatic", "tentative", "uncertain", "mixed", "unavailable")}
        response = {"semantic": True, "model_id": model_id, "clusters": public_clusters,
                    "label_summary": label_summary,
                    "metaclusters": [] if metacluster_id is not None else metaclusters,
                    "cluster_total": cluster_total, "next_offset": next_offset,
                    "outliers": outliers, "outlier_count": outlier_count,
                    "initial_outlier_count": outlier_count + assigned_count,
                    "assigned_count": assigned_count, "core_count": core_count,
                    "assignment_mode": assignment_mode,
                    "assignment_threshold": active_threshold,
                    "manual_assignment_threshold": assignment_threshold or DEFAULT_ASSIGNMENT_THRESHOLD,
                    "computed_at": computed_at}
        if diagnostics:
            reasons = {}
            for cluster in visible:
                reason = cluster.get("label_reason", "unknown")
                reasons[reason] = reasons.get(reason, 0) + 1
            response["diagnostics"] = {**layout_diagnostics, "label_reasons": reasons}
        return response

    def cluster_result(**kwargs):
        weight = ctx.config.cluster_person_weight
        if weight:
            with face_access() as store:
                people = ctx.s.repo.confirmed_person_ids(store.model_hash)
                data = _cluster_data(person_ids=people, person_weight=weight, **kwargs)
        else:
            data = _cluster_data(**kwargs)
        data["person_weight"] = weight
        return data

    @app.get("/api/clusters")
    def clusters(request: Request, year: int | None = None, year_from: int | None = None,
                 year_to: int | None = None, unknown_year: bool | None = None,
                 diagnostics: bool = False, offset: int = Query(0, ge=0),
                 limit: int = Query(500, ge=1, le=500),
                 metacluster_id: str | None = None):
        with ctx._lock:
            mode = ctx.config.cluster_assignment_mode
            threshold = ctx.config.cluster_assignment_threshold
            if ctx.config.cluster_person_weight and not request.state.is_local:
                return JSONResponse({"error": {"code": "forbidden",
                                               "message": "Personengewicht ist nur lokal verfügbar."}}, 403)
            return cluster_result(assignment_threshold=threshold, assignment_mode=mode,
                                  diagnostics=diagnostics and request.state.is_local,
                                  year=year, year_from=year_from, year_to=year_to,
                                  unknown_year=unknown_year, offset=offset, limit=limit,
                                  metacluster_id=metacluster_id)

    @app.post("/api/clusters/recalculate")
    def recalculate_clusters(body: ClusterRecalculateBody | None = None):
        with ctx._lock:
            return _recalculate_clusters(body)

    def _recalculate_clusters(body: ClusterRecalculateBody | None):
        if body is not None:
            fields_set = getattr(body, "model_fields_set", None)
            if fields_set is None:
                fields_set = getattr(body, "__fields_set__", set())
            if body.person_weight:
                with face_access():
                    pass
            if body.person_weight is not None:
                if body.person_weight != ctx.config.cluster_person_weight:
                    ctx.s.repo.clear_cluster_layouts()
                ctx.config.cluster_person_weight = body.person_weight
            if body.assignment_mode is not None:
                ctx.config.cluster_assignment_mode = body.assignment_mode
                if "assignment_threshold" in fields_set:
                    if body.assignment_threshold is not None:
                        ctx.config.cluster_assignment_threshold = body.assignment_threshold
                elif (body.assignment_mode == "manual"
                      and ctx.config.cluster_assignment_threshold is None):
                    ctx.config.cluster_assignment_threshold = DEFAULT_ASSIGNMENT_THRESHOLD
            elif "assignment_threshold" in fields_set or "person_weight" not in fields_set:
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
        return cluster_result(force=True, assignment_threshold=threshold,
                              assignment_mode=mode)

    @app.get("/api/clusters/{cluster_id}/images")
    def cluster_images(cluster_id: str, request: Request, offset: int = Query(0, ge=0),
                       limit: int = Query(100, ge=1, le=500), year: int | None = None,
                       year_from: int | None = None, year_to: int | None = None,
                       unknown_year: bool | None = None):
        with ctx._lock:
            return _cluster_images(cluster_id, request, offset, limit, year, year_from,
                                   year_to, unknown_year)

    def _cluster_images(cluster_id, request, offset, limit, year, year_from, year_to, unknown_year):
        from .embeddings import resolve_model_key

        if ctx.config.cluster_person_weight and not request.state.is_local:
            return JSONResponse({"error": {"code": "forbidden",
                                           "message": "Personengewicht ist nur lokal verfügbar."}}, 403)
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

    @app.post("/api/images/{image_id}/reveal-location")
    def reveal_location(image_id: int, request: Request):
        if (not enable_native_reveal or lan_enabled or not request.state.is_local
                or not request.state.authenticated
                or request.headers.get("origin") != str(request.base_url).rstrip("/")):
            return JSONResponse({"error": {"code": "forbidden",
                                           "message": "Speicherort öffnen ist nur in der lokalen Desktop-App verfügbar."}}, 403)
        if request.query_params or request.headers.get("content-length", "0") != "0":
            raise AtlasError("Für diese Aktion wird nur die Bild-ID benötigt.")
        from .reveal import reveal_indexed_image
        with ctx._lock:
            service = ctx.s
            with service.sync._lock:
                if service.sync.running:
                    raise ConflictError("Bitte warte, bis die Synchronisation abgeschlossen ist.")
                reveal_indexed_image(service.repo, image_id)
        return {"opened": True}

    def _derived(store, image_id: int):
        row = _image(image_id)
        if not row["sha256"] or row["status"] != "available":
            raise NotFoundError("Keine Vorschau verfügbar.")
        try:
            path = store.get_or_create(row["path"], row["sha256"])
        except Exception:  # noqa: BLE001
            raise NotFoundError("Vorschau nicht erzeugbar.") from None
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
                "shared_cache_path": c.shared_cache_path,
                "shared_cache_writer": c.shared_cache_writer,
                "usage": storage.usage(Path(c.storage_path))}

    @app.put("/api/settings")
    def put_settings(body: SettingsBody):
        ctx.update_settings(body.device, body.model, body.batch_size, body.workers,
                            body.shared_cache_path, body.shared_cache_writer)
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
