"""Application factory and background sync loops.

Run: `uvicorn --factory hub.main:create_app --host 0.0.0.0 --port 8000`
"""

from __future__ import annotations

import asyncio
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from hub import api, db, kaggle_sync, web
from hub.config import Settings, get_settings
from hub.deps import LoginRequired
from hub.kaggle_sync import KaggleClient
from hub.registry import Registry
from hub.storage import Storage, StorageNotConfigured

log = logging.getLogger("hub")


def _sync_registry(app: FastAPI) -> None:
    registry: Registry = app.state.registry
    registry.sync()
    conn = db.connect(app.state.settings.database_path)
    try:
        db.set_meta(conn, "registry_commit", registry.snapshot.commit)
        db.set_meta(conn, "registry_synced_at", db.to_iso(db.utcnow()))
    finally:
        conn.close()


def _sync_kaggle(app: FastAPI) -> None:
    settings: Settings = app.state.settings
    conn = db.connect(settings.database_path)
    try:
        try:
            kaggle_sync.sync_submissions(
                conn, app.state.kaggle, app.state.registry.snapshot, settings.kaggle_username
            )
        except Exception as exc:
            db.set_meta(conn, "kaggle_sync_error", f"{type(exc).__name__}: {exc}")
            raise
    finally:
        conn.close()


def _record_kaggle_not_configured(settings: Settings) -> None:
    conn = db.connect(settings.database_path)
    try:
        db.set_meta(conn, "kaggle_sync_error", "Kaggle is not configured on the hub (HUB_KAGGLE_USERNAME / HUB_KAGGLE_KEY).")
    finally:
        conn.close()


async def _every(seconds: int, job, app: FastAPI, name: str) -> None:
    while True:
        try:
            await asyncio.to_thread(job, app)
        except kaggle_sync.KaggleError as exc:  # expected (bad key, Kaggle down): no traceback
            log.error("%s failed: %s", name, exc)
        except Exception:
            log.exception("%s failed", name)
        await asyncio.sleep(seconds)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings: Settings = app.state.settings
    conn = db.connect(settings.database_path)
    try:
        db.init_db(conn)
    finally:
        conn.close()
    tasks = []
    if not settings.background_tasks and (settings.registry_dir / "team.yaml").exists():
        await asyncio.to_thread(app.state.registry.load)  # local dev: use the existing folder as-is
    if settings.background_tasks:
        await asyncio.to_thread(_sync_registry, app)  # pages need a snapshot before serving
        tasks = [asyncio.create_task(_every(settings.registry_sync_seconds, _sync_registry, app, "registry sync"))]
        if settings.kaggle_username and settings.kaggle_key:
            tasks.append(asyncio.create_task(_every(settings.kaggle_sync_seconds, _sync_kaggle, app, "kaggle sync")))
        else:  # say it once instead of a traceback every sync interval
            log.warning("Kaggle sync disabled: HUB_KAGGLE_USERNAME / HUB_KAGGLE_KEY are not set")
            _record_kaggle_not_configured(settings)
    yield
    for task in tasks:
        task.cancel()


def create_app(
    settings: Settings | None = None,
    *,
    registry: Registry | None = None,
    storage: Storage | None = None,
    kaggle: KaggleClient | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(
        title="Group 3 hub",
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.registry = registry or Registry(settings)
    app.state.storage = storage or Storage(settings)
    app.state.kaggle = kaggle or KaggleClient(settings)
    app.state.submit_lock = threading.Lock()  # serialises quota check + Kaggle submit

    app.add_middleware(
        SessionMiddleware,
        secret_key=settings.session_secret,
        session_cookie="g3hub",
        same_site="lax",
        https_only=settings.secure_cookies,
        max_age=14 * 24 * 3600,
    )
    allowed = settings.allowed_country_set
    if allowed:

        @app.middleware("http")
        async def _country_gate(request: Request, call_next):
            # /healthz stays open for the container healthcheck (it reveals nothing).
            country = request.headers.get("cf-ipcountry", "").upper()
            if request.url.path != "/healthz" and country not in allowed:
                return PlainTextResponse("Not available from your location.", status_code=403)
            return await call_next(request)

    app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
    app.include_router(api.router)
    app.include_router(web.router)

    @app.get("/healthz", include_in_schema=False)
    def healthz() -> dict:
        """Liveness for Docker; deliberately reveals nothing but whether a snapshot is loaded."""
        try:
            app.state.registry.snapshot
            return {"ok": True}
        except RuntimeError:
            return {"ok": False}

    @app.exception_handler(StorageNotConfigured)
    async def _storage_missing(request: Request, exc: StorageNotConfigured):
        return JSONResponse({"detail": str(exc)}, status_code=503)

    @app.exception_handler(LoginRequired)
    async def _login_redirect(request: Request, exc: LoginRequired):
        target = request.url.path + (f"?{request.url.query}" if request.url.query else "")
        return RedirectResponse(f"/login?next={quote(target)}", status_code=303)

    return app

