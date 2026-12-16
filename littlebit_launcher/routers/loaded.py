"""Loaded-model registry endpoints."""

from __future__ import annotations

import threading
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from ..engines import select_engine
from ..engines.base import EngineContext, EngineUnavailable, GenerationParams, to_chat_messages
from ..platforms import request_os

router = APIRouter(tags=["loaded"])


@router.get("/api/loaded-models")
def list_loaded(request: Request) -> dict[str, Any]:
    manager = request.app.state.loaded_models
    return {"models": manager.list(), "streaming": manager.current()}


def _resolve_model(request: Request, model_ref: str, engine_hint: str = ""):
    settings = request.app.state.settings
    ref = (model_ref or settings.default_model or "").strip()
    if ref.lower() in {"default", "auto", "none"}:
        ref = ""
    remote_name = ""
    remote_engine = ""
    lowered = ref.lower()
    for prefix, engine_name in (("android:", "android"), ("strata:", "strata")):
        if lowered.startswith(prefix):
            remote_name = ref.split(":", 1)[1].strip()
            remote_engine = engine_name
            ref = ""
            engine_hint = engine_name
            break
    model = request.app.state.models.get(ref) if ref else None
    name = remote_name or ref
    ctx = EngineContext(
        settings=settings,
        model_path=str(request.app.state.models.resolve(ref)) if model else "",
        model_name=name,
        ollama_name=(remote_name or (model.ollama_name if model and model.ollama_name else name)),
        fmt=model.fmt if model else ("gguf" if remote_engine == "android" else "strata" if remote_engine == "strata" else ""),
        engine=(model.engine if model else remote_engine),
    )
    engine = select_engine(engine_hint, ctx, settings, request_os(request))
    display = f"{remote_engine.capitalize()} · {remote_name}" if remote_name else (model.name if model else (ref or engine.label))
    return ctx, engine, display, model


def _estimate_seconds(model: Any, engine_name: str) -> float:
    size_gb = float(getattr(model, "size_bytes", 0) or 0) / (1024 ** 3)
    if not size_gb and model is not None:
        try:
            from pathlib import Path
            p = Path(model.path)
            if p.exists():
                size_gb = p.stat().st_size / (1024 ** 3)
        except Exception:
            size_gb = 0
    if engine_name == "llama_cpp":
        return max(4.0, size_gb * 2.5)
    if engine_name == "mlx":
        return max(4.0, size_gb * 2.0)
    if engine_name in {"ollama", "strata", "android"}:
        return 8.0
    return 3.0


def _load_worker(request: Request, key: str, ctx: EngineContext, engine: Any, model: Any) -> None:
    manager = request.app.state.loaded_models
    settings = request.app.state.settings
    estimate = _estimate_seconds(model, engine.name)
    started = __import__("time").time()

    def bump_loading() -> None:
        while True:
            __import__("time").sleep(0.4)
            entry = manager.get(key)
            if not entry or entry.state != "loading":
                return
            elapsed = __import__("time").time() - started
            pct = min(90.0, 20.0 + (elapsed / estimate) * 70.0)
            manager.progress(key, percent=pct, message=f"Loading into memory… {int(elapsed)}s")

    try:
        manager.progress(key, percent=10.0, message=f"Preparing {engine.label}…")
        if engine.name == "llama_cpp":
            from ..engines.llama_cpp import load_model
            manager.progress(key, percent=20.0, message="Loading GGUF into memory…")
            ticker = threading.Thread(target=bump_loading, daemon=True)
            ticker.start()
            with request.app.state.generation_lock:
                load_model(ctx)
        elif engine.name == "mlx":
            from ..engines.mlx import load_model
            manager.progress(key, percent=20.0, message="Loading MLX model into memory…")
            ticker = threading.Thread(target=bump_loading, daemon=True)
            ticker.start()
            with request.app.state.generation_lock:
                load_model(ctx)
        elif engine.name == "ollama":
            from ..engines.ollama import warm_model
            manager.progress(key, percent=20.0, message="Warming Ollama model…")
            ticker = threading.Thread(target=bump_loading, daemon=True)
            ticker.start()
            warm_model(settings, ctx.ollama_name or ctx.model_name or ctx.model_path)
        elif engine.name in {"strata", "android"}:
            manager.progress(key, percent=40.0, message=f"Checking {engine.label}…")
            available, detail = engine.is_available(settings)
            if not available:
                raise EngineUnavailable(detail)
            manager.progress(key, percent=90.0, message=detail)
        else:
            manager.progress(key, percent=90.0, message="No local preload needed")
        manager.finish(key)
    except Exception as exc:  # noqa: BLE001
        manager.finish(key, error=f"{type(exc).__name__}: {exc}")


@router.post("/api/loaded-models/load")
def load_model_endpoint(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    model_ref = str(payload.get("model") or payload.get("id") or "").strip()
    engine_hint = str(payload.get("engine") or "").strip()
    if not model_ref:
        raise HTTPException(400, "model is required")
    ctx, engine, display, model = _resolve_model(request, model_ref, engine_hint)
    manager = request.app.state.loaded_models
    existing = manager.find_by_model_path(ctx.model_path) if ctx.model_path else manager.find_by_ref(engine.name, ctx.ollama_name or ctx.model_name)
    if existing and existing.state in {"loading", "loaded", "streaming"}:
        return {"ok": True, "id": existing.id, "state": existing.state, "already": True}
    key = manager.start(ctx, engine, display)
    thread = threading.Thread(target=_load_worker, args=(request, key, ctx, engine, model), daemon=True, name=f"load-{key[-12:]}")
    thread.start()
    return {"ok": True, "id": key, "state": "loading"}


@router.post("/api/loaded-models/unload")
def unload_loaded(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    key = str(payload.get("id") or "")
    manager = request.app.state.loaded_models
    entry = manager.get(key)
    if entry is None:
        raise HTTPException(404, "Model is not loaded")
    if entry.state in {"loading", "streaming"}:
        raise HTTPException(409, "Cannot unload a model while it is loading or streaming")

    settings = request.app.state.settings
    if entry.engine == "llama_cpp":
        from ..engines.llama_cpp import unload

        unload(entry.model_path)
    elif entry.engine == "mlx":
        from ..engines.mlx import unload

        unload(entry.model_path or entry.model_ref)
    elif entry.engine == "ollama":
        from ..engines.ollama import unload_model

        unload_model(settings, entry.model_ref)

    manager.remove(key)
    return {"ok": True, "id": key}
