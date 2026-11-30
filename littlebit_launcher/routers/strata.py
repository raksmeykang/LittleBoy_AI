"""Strata server status and launch control."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from ..engines.strata import list_models as strata_models
from ..strata_control import launch as control_launch
from ..strata_control import notes as control_notes
from ..strata_control import server_port, status as control_status
from ..strata_control import stop as control_stop

router = APIRouter(prefix="/api", tags=["strata"])


@router.get("/strata")
def strata_status(request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    return {
        "enabled": settings.strata_enabled,
        "url": settings.strata_url,
        "port": server_port(settings),
        "api_key_set": bool(settings.strata_api_key.strip()),
        "cli": settings.strata_cli,
        "models": strata_models(settings),
        "status": control_status(settings),
        "notes": control_notes(settings),
    }


@router.post("/strata/launch")
def strata_launch(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    try:
        return control_launch(settings, payload)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/strata/stop")
def strata_stop(request: Request) -> dict[str, Any]:
    try:
        return control_stop(request.app.state.settings)
    except RuntimeError as exc:
        raise HTTPException(400, str(exc)) from exc
