"""Health, settings and engine discovery."""

from __future__ import annotations

import os
from pathlib import Path
import webbrowser
from typing import Any

from fastapi import APIRouter, Request

from .. import __version__
from .. import comfyui as comfy
from ..config import models_dir, save_settings, system_info
from ..engines import availability
from ..engines.android import list_models as sidecar_models
from ..hardware import detect as detect_hardware
from ..platforms import label as platform_label, request_os

router = APIRouter(tags=["system"])


@router.get("/api/health")
def health(request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    info = system_info()
    hardware = detect_hardware()
    info.update(
        {
            "version": __version__,
            "status": "ok",
            "hardware": {
                "is_android": hardware["is_android"],
                "gpu": hardware["gpu"]["name"],
                "npu": hardware["npu"]["name"],
            },
            "settings": {
                "host": settings.host,
                "port": settings.port,
                "engine": settings.engine,
                "default_model": settings.default_model,
                "theme": settings.theme,
            },
            "storage": {
                "llm_models_dir": str(models_dir(settings)),
                "llm_models_host_dir": os.environ.get("LITTLEBIT_LLM_MODELS_HOST_DIR", ""),
                "comfyui_models_dir": str(comfy.models_root(settings)),
                "comfyui_models_host_dir": os.environ.get("LITTLEBIT_COMFY_MODELS_HOST_DIR", ""),
            },
            "model_count": len(request.app.state.models.list()),
            "download_jobs": len(request.app.state.models.jobs()),
            "training_jobs": len(request.app.state.training.list()),
        }
    )
    return info


@router.get("/api/settings")
def get_settings(request: Request) -> dict[str, Any]:
    return request.app.state.settings.to_dict()


@router.patch("/api/settings")
def patch_settings(payload: dict[str, Any], request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    for key, value in payload.items():
        if not hasattr(settings, key):
            continue
        current = getattr(settings, key)
        if isinstance(current, bool):
            value = str(value).lower() in {"1", "true", "yes", "on"}
        elif isinstance(current, int):
            value = int(value)
        elif isinstance(current, float):
            value = float(value)
        setattr(settings, key, value)
    save_settings(settings)
    return settings.to_dict()


@router.get("/api/engines")
def engines(request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    host_os = request_os(request)
    return {
        "selected": settings.engine,
        "platform": host_os,
        "engines": availability(settings, host_os),
        "note": (
            f"Engines for {platform_label(host_os)} only. "
            "Availability is checked live (Ollama is pinged over HTTP)."
        ),
    }


_last_cpu_sample: dict[str, tuple[float, float]] = {}


def _cpu_percent() -> float | None:
    try:
        fields = Path("/proc/stat").read_text().splitlines()[0].split()
        values = [float(v) for v in fields[1:]]
        idle = values[3] + (values[4] if len(values) > 4 else 0.0)
        total = sum(values)
    except Exception:  # noqa: BLE001
        return None
    previous = _last_cpu_sample.get("sample")
    _last_cpu_sample["sample"] = (total, idle)
    if not previous:
        return None
    total_delta = total - previous[0]
    idle_delta = idle - previous[1]
    if total_delta <= 0:
        return None
    return round(100.0 * (1.0 - idle_delta / total_delta), 1)


def _memory() -> dict[str, float]:
    info: dict[str, float] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            name, _, rest = line.partition(":")
            parts = rest.strip().split()
            if parts:
                info[name] = float(parts[0]) / 1024 / 1024  # GiB
    except Exception:  # noqa: BLE001
        return {}
    total = info.get("MemTotal", 0.0)
    available = info.get("MemAvailable", 0.0)
    return {"total_gb": round(total, 1), "used_gb": round(max(0.0, total - available), 1)}


def _gpu_status() -> dict[str, Any] | None:
    """Report GPU memory only when CUDA is already initialized (never force it)."""
    try:
        import sys

        torch = sys.modules.get("torch")
        if torch is None or not torch.cuda.is_available() or not torch.cuda.is_initialized():
            return None
        free, total = torch.cuda.mem_get_info()
        return {
            "name": torch.cuda.get_device_name(0),
            "used_gb": round((total - free) / 2**30, 1),
            "total_gb": round(total / 2**30, 1),
            "allocated_gb": round(torch.cuda.memory_allocated() / 2**30, 2),
            "reserved_gb": round(torch.cuda.memory_reserved() / 2**30, 2),
        }
    except Exception:  # noqa: BLE001
        return None


@router.get("/api/system")
def live_system() -> dict[str, Any]:
    """Live CPU, RAM and (when active) GPU figures for the footer."""
    load: list[float] = []
    try:
        load = [round(value, 2) for value in os.getloadavg()]
    except (OSError, AttributeError):
        pass
    return {"cpu_percent": _cpu_percent(), "memory": _memory(), "gpu": _gpu_status(), "load": load}


@router.get("/api/hardware")
def hardware(request: Request) -> dict[str, Any]:
    """Android chip/GPU/NPU detection plus native sidecar status."""
    settings = request.app.state.settings
    info = detect_hardware()
    info["sidecar"] = {
        "url": settings.android_sidecar_url,
        "enabled": settings.android_sidecar_enabled,
        "runtime": settings.android_runtime,
        "models": sidecar_models(settings),
        "binary": info["sidecar_binary"],
    }
    return info


@router.post("/api/system/open-browser")
def open_browser(request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    url = f"http://127.0.0.1:{settings.port}/"
    opened = webbrowser.open(url)
    return {"url": url, "opened": opened}
