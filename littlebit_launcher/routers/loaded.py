"""Loaded-model registry endpoints."""

from __future__ import annotations

import threading
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from ..engines import select_engine
from ..engines.base import EngineContext, EngineUnavailable, GenerationParams, friendly_error, to_chat_messages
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

    try:
        manager.progress(key, percent=0.0, message=f"Preparing {engine.label}…")
        if engine.name == "llama_cpp":
            from ..engines.llama_cpp import load_model
            manager.progress(key, percent=-1, message="Loading GGUF into memory… (real load in progress)")
            lock = getattr(request.app.state, "model_load_lock", None)
            if lock:
                with lock:
                    load_model(ctx)
            else:
                load_model(ctx)
            manager.progress(key, percent=100.0, message="Model loaded into memory")
        elif engine.name == "mlx":
            from ..engines.mlx import load_model
            manager.progress(key, percent=-1, message="Loading MLX model into memory… (real load in progress)")
            lock = getattr(request.app.state, "model_load_lock", None)
            if lock:
                with lock:
                    load_model(ctx)
            else:
                load_model(ctx)
            manager.progress(key, percent=100.0, message="Model loaded into memory")
        elif engine.name == "ollama":
            from ..engines.ollama import warm_model
            manager.progress(key, percent=-1, message="Warming Ollama model…")
            warm_model(settings, ctx.ollama_name or ctx.model_name or ctx.model_path)
            manager.progress(key, percent=100.0, message="Ollama model warmed")
        elif engine.name == "littlebit":
            from ..engines.littlebit import load_model
            manager.progress(key, percent=-1, message="Loading LittleBit model (custom loader)…")
            lock = getattr(request.app.state, "model_load_lock", None)
            if lock:
                with lock:
                    load_model(ctx)
            else:
                load_model(ctx)
            manager.progress(key, percent=100.0, message="LittleBit model loaded")
        elif engine.name == "transformers":
            from ..engines.transformers_hf import load_model
            manager.progress(key, percent=-1, message="Loading model into memory… (real load in progress)")
            lock = getattr(request.app.state, "model_load_lock", None)
            if lock:
                with lock:
                    load_model(ctx)
            else:
                load_model(ctx)
            manager.progress(key, percent=100.0, message="Model loaded into memory")
        elif engine.name in {"strata", "android"}:
            manager.progress(key, percent=-1, message=f"Checking {engine.label} connection…")
            available, detail = engine.is_available(settings)
            if not available:
                raise EngineUnavailable(detail)
            manager.progress(key, percent=100.0, message=f"Remote engine ready: {detail}")
        elif engine.name == "demo":
            raise EngineUnavailable(
                "This model can't be loaded by a real local inference engine in LittleBoy AI yet "
                "(demo/setup mode only). Use a supported GGUF/MLX/Ollama/Strata model, or a custom loader integration."
            )
        else:
            raise EngineUnavailable(f"Manual load is not supported for engine '{engine.name}'")
        manager.finish(key)
    except Exception as exc:  # noqa: BLE001
        import logging

        logging.getLogger(__name__).exception("Model load failed for %s", key)
        manager.finish(key, error=friendly_error(exc))


@router.post("/api/loaded-models/load")
def load_model_endpoint(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    model_ref = str(payload.get("model") or payload.get("id") or "").strip()
    engine_hint = str(payload.get("engine") or "").strip()
    if not model_ref:
        raise HTTPException(400, "model is required")
    ctx, engine, display, model = _resolve_model(request, model_ref, engine_hint)
    if engine.name == "demo":
        # Last-chance: LittleBit safetensors packs should route to the LittleBit engine.
        text = f"{ctx.model_name} {ctx.model_path}".lower()
        if (ctx.fmt or "").lower() == "safetensors" and ("littlebit" in text or "sub-1-bit" in text):
            from ..engines.littlebit import LittleBitEngine
            engine = LittleBitEngine()
            ctx.engine = "littlebit"
        else:
            raise HTTPException(400, "This model has no real loadable inference engine (demo/setup-only). It cannot be loaded into memory.")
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
    elif entry.engine == "littlebit":
        from ..engines.littlebit import unload

        unload(entry.model_path or entry.model_ref)
    elif entry.engine == "transformers":
        from ..engines.transformers_hf import unload

        unload(entry.model_path or entry.model_ref)

    manager.remove(key)
    # Release any cached GPU blocks regardless of engine.
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    return {"ok": True, "id": key}
