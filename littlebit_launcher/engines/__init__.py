"""Engine registry and automatic selection."""

from __future__ import annotations

from typing import Any

from ..config import Settings
from ..hardware import detect
from ..platforms import supported
from .android import AndroidEngine
from .base import ChatMessage, Engine, EngineContext, EngineUnavailable, GenerationParams, to_chat_messages
from .comfyui import ComfyUIEngine
from .demo import DemoEngine
from .littlebit import LittleBitEngine
from .llama_cpp import LlamaCppEngine
from .mlx import MlxEngine
from .ollama import OllamaEngine
from .strata import StrataEngine
from .transformers_hf import TransformersEngine

ENGINES: dict[str, Engine] = {
    engine.name: engine
    for engine in (
        LlamaCppEngine(), OllamaEngine(), MlxEngine(), AndroidEngine(), StrataEngine(),
        LittleBitEngine(), TransformersEngine(), ComfyUIEngine(), DemoEngine(),
    )
}


def availability(settings: Settings, host_os: str | None = None) -> dict[str, dict[str, Any]]:
    """Report engines supported by the calling OS, with live availability."""
    allowed = supported(host_os)
    return {
        name: {"name": name, "label": engine.label, "available": available, "detail": detail}
        for name, engine in ENGINES.items()
        if allowed is None or name in allowed
        for available, detail in [engine.is_available(settings)]
    }


def select_engine(
    requested: str, ctx: EngineContext, settings: Settings, host_os: str | None = None
) -> Engine:
    """Choose the engine, with a sensible 'auto' policy by model format."""
    allowed = supported(host_os)

    def usable(name: str) -> bool:
        return (allowed is None or name in allowed) and ENGINES[name].is_available(settings)[0]

    name = requested or settings.engine or "auto"
    if name in ENGINES and name != "auto" and (allowed is None or name in allowed):
        return ENGINES[name]

    # Image models must never fall through to a text engine.
    if (ctx.fmt or "").lower() == "comfyui" and (allowed is None or "comfyui" in allowed):
        return ENGINES["comfyui"]

    preferred = (ctx.engine or "").lower()
    fmt = (ctx.fmt or "").lower()
    text = f"{ctx.model_name} {ctx.model_path}".lower()
    looks_littlebit = "littlebit" in text or "sub-1-bit" in text
    # Don't let stale "demo" preference block real LittleBit loader selection.
    if preferred == "demo" and fmt == "safetensors" and looks_littlebit:
        preferred = "littlebit"
    if preferred == "custom" and fmt == "safetensors":
        preferred = "transformers"
    if preferred in ENGINES and preferred != "auto" and usable(preferred):
        return ENGINES[preferred]

    llama_ok = usable("llama_cpp")
    ollama_ok = usable("ollama")
    mlx_ok = usable("mlx")
    android_ok = usable("android")
    strata_ok = usable("strata")
    littlebit_ok = usable("littlebit")

    # LittleBit custom safetensors (e.g. Haverbex conversions) need the custom loader.
    if fmt == "safetensors" and looks_littlebit and (allowed is None or "littlebit" in allowed):
        return ENGINES["littlebit"]

    # Strata packs are only meaningful to a running Strata server.
    if fmt == "strata" and strata_ok:
        return ENGINES["strata"]

    # On Android, prefer the native GPU/NPU sidecar when it is reachable.
    if detect()["is_android"] and (allowed is None or "android" in allowed) and android_ok:
        return ENGINES["android"]

    if fmt == "gguf":
        if llama_ok and ctx.model_path:
            return ENGINES["llama_cpp"]
        if ollama_ok:
            return ENGINES["ollama"]
    if fmt == "mlx" and mlx_ok:
        return ENGINES["mlx"]
    if fmt == "safetensors":
        if looks_littlebit and (allowed is None or "littlebit" in allowed):
            return ENGINES["littlebit"]
        if usable("transformers"):
            return ENGINES["transformers"]
        return ENGINES["demo"]
    # A reachable Strata server can serve custom packs that llama.cpp cannot.
    if strata_ok and (ctx.model_path or ctx.model_name):
        return ENGINES["strata"]
    if llama_ok and ctx.model_path:
        return ENGINES["llama_cpp"]
    if ollama_ok:
        return ENGINES["ollama"]
    return ENGINES["demo"]


__all__ = [
    "ENGINES",
    "Engine",
    "EngineContext",
    "EngineUnavailable",
    "GenerationParams",
    "availability",
    "select_engine",
    "to_chat_messages",
    "ChatMessage",
]
