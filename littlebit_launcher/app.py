"""FastAPI application — backend, web UI and client API in one process."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import APP_NAME, __version__
from .config import load_settings
from .loaded import LoadedModels
from .models import ModelManager
from .routers import chat, comfy_compat, comfyui, loaded, models, strata, system, train
from .training import TrainingManager

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.settings = load_settings()
    app.state.models = ModelManager()
    app.state.loaded_models = LoadedModels()
    app.state.training = TrainingManager()
    app.state.generation_lock = asyncio.Lock()
    import threading
    app.state.model_load_lock = threading.Lock()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title=APP_NAME,
        version=__version__,
        description="LittleBoy AI — one backend for LittleBit models, Strata packs and ComfyUI workflows.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(system.router)
    app.include_router(models.router)
    app.include_router(loaded.router)
    app.include_router(chat.router)
    app.include_router(strata.router)
    app.include_router(comfyui.router)
    app.include_router(comfy_compat.router)
    app.include_router(train.router)

    if STATIC_DIR.is_dir():
        app.mount("/assets", StaticFiles(directory=STATIC_DIR), name="assets")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/ui", include_in_schema=False)
    @app.get("/ui/{path:path}", include_in_schema=False)
    def ui(path: str = "") -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/favicon.svg", include_in_schema=False)
    def favicon() -> FileResponse:
        return FileResponse(STATIC_DIR / "favicon.svg")

    @app.get("/manifest.webmanifest", include_in_schema=False)
    def manifest() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "manifest.webmanifest", media_type="application/manifest+json"
        )

    @app.get("/sw.js", include_in_schema=False)
    def service_worker() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "sw.js",
            media_type="application/javascript",
            headers={"Service-Worker-Allowed": "/", "Cache-Control": "no-cache"},
        )

    @app.exception_handler(404)
    async def not_found(request, exc):  # type: ignore[no-untyped-def]
        if request.url.path.startswith(("/api/", "/v1/")):
            return JSONResponse(status_code=404, content={"detail": "Not found"})
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
