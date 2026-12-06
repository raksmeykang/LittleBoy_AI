"""Loaded-model registry endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

router = APIRouter(tags=["loaded"])


@router.get("/api/loaded-models")
def list_loaded(request: Request) -> dict[str, Any]:
    manager = request.app.state.loaded_models
    return {"models": manager.list(), "streaming": manager.current()}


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
