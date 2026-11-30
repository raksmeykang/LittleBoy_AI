"""Model catalog, local registry and Hugging Face downloads."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

import os
from pathlib import Path

from ..catalog import CATALOG, hf_files, hf_search
from ..config import models_dir, save_settings

router = APIRouter(prefix="/api", tags=["models"])


@router.get("/catalog")
def catalog(request: Request) -> dict[str, Any]:
    installed = request.app.state.models.list()
    installed_names = {item["name"].lower() for item in installed}
    selected = request.app.state.settings.default_model
    return {
        "items": [
            item.to_dict(
                installed=item.name.lower() in installed_names
                or any(m.get("filename") == item.filename and m.get("repo_id") == item.repo_id for m in installed),
                selected=any(m.get("id") == selected and m.get("filename") == item.filename for m in installed),
            )
            for item in CATALOG
        ]
    }


@router.get("/models")
def list_models(request: Request) -> dict[str, Any]:
    return {"models": request.app.state.models.list(), "default": request.app.state.settings.default_model}


@router.post("/models/import")
def import_model(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    path = str(payload.get("path") or "").strip()
    if not path:
        raise HTTPException(400, "path is required")
    try:
        model = request.app.state.models.import_path(
            path,
            name=payload.get("name"),
            fmt=payload.get("format"),
            engine=payload.get("engine"),
            ollama_name=str(payload.get("ollama_name") or ""),
            comfy_folder=str(payload.get("comfy_folder") or ""),
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"model": model.to_dict()}


@router.post("/models/download")
def download_model(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    repo_id = str(payload.get("repo_id") or "").strip()
    filename = str(payload.get("filename") or "").strip()
    raw_files = payload.get("files")
    files = [str(item).strip() for item in raw_files if str(item).strip()] if isinstance(raw_files, list) else []
    if not repo_id or (not filename and not files):
        raise HTTPException(400, "repo_id and filename or files are required")
    try:
        job_id = request.app.state.models.download(
            repo_id,
            filename,
            files=files,
            name=payload.get("name"),
            fmt=payload.get("format"),
            engine=payload.get("engine"),
            ollama_name=str(payload.get("ollama_name") or ""),
            comfy_folder=str(payload.get("comfy_folder") or ""),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"job_id": job_id}


@router.get("/downloads")
def downloads(request: Request) -> dict[str, Any]:
    return {"jobs": request.app.state.models.jobs()}


@router.post("/downloads/{job_id}/cancel")
def cancel_download(job_id: str, request: Request) -> dict[str, Any]:
    if not request.app.state.models.cancel_download(job_id):
        raise HTTPException(404, "Download job not found or already finished")
    return {"ok": True}


@router.get("/models/storage")
def model_storage(request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    root = models_dir(settings)
    return {
        "path": str(root),
        "configured": str(settings.llm_models_dir or ""),
        "host_path": os.environ.get("LITTLEBIT_LLM_MODELS_HOST_DIR", ""),
        "exists": root.is_dir(),
        "model_count": len(request.app.state.models.list()),
    }


@router.post("/models/scan")
def scan_models(request: Request, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = payload or {}
    raw = str(payload.get("path") or "").strip()
    try:
        return request.app.state.models.scan_library(raw, request.app.state.settings)
    except (FileNotFoundError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.delete("/models/{model_id}")
def delete_model(model_id: str, request: Request, remove_file: bool | None = None) -> dict[str, Any]:
    ok = request.app.state.models.delete(model_id, remove_file=remove_file)
    if not ok:
        raise HTTPException(404, "Model not found")
    settings = request.app.state.settings
    if settings.default_model == model_id:
        settings.default_model = ""
        save_settings(settings)
    return {"ok": True}


@router.patch("/models/{model_id}")
def patch_model(model_id: str, payload: dict[str, Any], request: Request) -> dict[str, Any]:
    try:
        model = request.app.state.models.update(model_id, **payload)
    except KeyError as exc:
        raise HTTPException(404, "Model not found") from exc
    return {"model": model.to_dict()}


@router.post("/models/{model_id}/select")
def select_model(model_id: str, request: Request) -> dict[str, Any]:
    if not request.app.state.models.get(model_id):
        raise HTTPException(404, "Model not found")
    settings = request.app.state.settings
    settings.default_model = model_id
    save_settings(settings)
    return {"ok": True, "default_model": model_id}


@router.get("/hf/search")
def search_hf(q: str = "", limit: int = 12) -> dict[str, Any]:
    try:
        return {"models": hf_search(q, limit)}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(502, f"Hugging Face search failed: {exc}") from exc


@router.get("/hf/files")
def files_hf(repo_id: str) -> dict[str, Any]:
    try:
        return {"files": hf_files(repo_id)}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(502, f"Could not list repository files: {exc}") from exc
