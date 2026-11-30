"""Launcher-side ComfyUI model management endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from .. import comfyui as comfy
from ..config import save_settings

router = APIRouter(prefix="/api/comfyui", tags=["comfyui"])


@router.get("/status")
def status(request: Request) -> dict[str, Any]:
    return comfy.status(request.app.state.settings)


@router.get("/folders")
def folders(request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    dirs = comfy.folder_dirs(settings)
    scans = comfy.scan_all(settings)
    return {
        "root": str(comfy.models_root(settings)),
        "folders": [
            {"name": name, "path": str(dirs[name]), "files": files, "count": len(files)}
            for name, files in scans.items()
        ],
    }


@router.post("/import")
def import_model(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    path = str(payload.get("path") or "").strip()
    folder = str(payload.get("folder") or "").strip().lower()
    if not path:
        raise HTTPException(400, "path is required")
    if not comfy.valid_folder(folder):
        raise HTTPException(400, f"Unknown ComfyUI folder: {folder}")
    try:
        model = request.app.state.models.import_path(
            path,
            name=payload.get("name"),
            fmt="comfyui",
            engine="comfyui",
            comfy_folder=folder,
            copy_to_comfy=True,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"model": model.to_dict()}


@router.get("/outputs")
def outputs(request: Request) -> dict[str, Any]:
    return {"images": comfy.output_images(request.app.state.settings)}


@router.get("/object_info")
def object_info(request: Request) -> dict[str, Any]:
    """Local loader schema; the /comfy/api proxy serves upstream when available."""
    return comfy.local_object_info(request.app.state.settings)


@router.patch("/settings")
def patch_settings(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    allowed = {"comfyui_enabled", "comfyui_url", "comfyui_home", "comfyui_models_dir", "comfyui_api_key"}
    for key, value in payload.items():
        if key not in allowed:
            continue
        current = getattr(settings, key)
        if isinstance(current, bool):
            value = str(value).lower() in {"1", "true", "yes", "on"}
        setattr(settings, key, str(value).strip() if isinstance(value, str) else value)
    save_settings(settings)
    return {key: getattr(settings, key) for key in allowed}


@router.post("/probe")
def probe(request: Request) -> dict[str, Any]:
    """Refresh reachability from a UI button without restarting the backend."""
    settings = request.app.state.settings
    reachable, detail = comfy.is_reachable(settings)
    return {"reachable": reachable, "detail": detail, "url": settings.comfyui_url}
