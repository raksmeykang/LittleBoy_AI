"""Training preset + job management API."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

router = APIRouter(prefix="/api/train", tags=["training"])


@router.get("/presets")
def presets(request: Request) -> dict[str, Any]:
    return {"presets": request.app.state.training.presets()}


@router.get("/jobs")
def jobs(request: Request) -> dict[str, Any]:
    return {"jobs": request.app.state.training.list()}


@router.post("/jobs")
def create_job(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    preset = str(payload.get("preset") or "").strip()
    if not preset:
        raise HTTPException(400, "preset is required")
    try:
        job = request.app.state.training.create(preset, payload.get("config") or {}, str(payload.get("name") or ""))
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"job": job.to_dict()}


@router.get("/jobs/{job_id}")
def get_job(job_id: str, request: Request) -> dict[str, Any]:
    job = request.app.state.training.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return {"job": job.to_dict()}


@router.get("/jobs/{job_id}/log")
def job_log(job_id: str, request: Request, offset: int = 0) -> dict[str, Any]:
    try:
        return request.app.state.training.logs(job_id, offset)
    except KeyError as exc:
        raise HTTPException(404, "Job not found") from exc


@router.get("/jobs/{job_id}/stream")
def job_stream(job_id: str, request: Request) -> StreamingResponse:
    if not request.app.state.training.get(job_id):
        raise HTTPException(404, "Job not found")
    return StreamingResponse(
        request.app.state.training.stream(job_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/jobs/{job_id}/stop")
def stop_job(job_id: str, request: Request) -> dict[str, Any]:
    if not request.app.state.training.stop(job_id):
        raise HTTPException(404, "Running job not found")
    return {"ok": True}


@router.delete("/jobs/{job_id}")
def delete_job(job_id: str, request: Request) -> dict[str, Any]:
    if not request.app.state.training.delete(job_id):
        raise HTTPException(404, "Job not found")
    return {"ok": True}
