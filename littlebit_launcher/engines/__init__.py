"""Engine registry and automatic selection."""

from __future__ import annotations

from typing import Any

from ..config import Settings
from ..hardware import detect
from .android import AndroidEngine
from .base import ChatMessage, Engine, EngineContext, EngineUnavailable, GenerationParams, to_chat_messages
from .comfyui import ComfyUIEngine
from .demo import DemoEngine
from .llama_cpp import LlamaCppEngine
from .mlx import MlxEngine
from .ollama import OllamaEngine
from .strata import StrataEngine

ENGINES: dict[str, Engine] = {
    engine.name: engine
    for engine in (
        LlamaCppEngine(), OllamaEngine(), MlxEngine(), AndroidEngine(), StrataEngine(),
        ComfyUIEngine(), DemoEngine(),
    )
}


def availability(settings: Settings) -> dict[str, dict[str, Any]]:
    return {
        name: {"name": name, "label": engine.label, "available": available, "detail": detail}
        for name, engine in ENGINES.items()
        for available, detail in [engine.is_available(settings)]
    }


def select_engine(requested: str, ctx: EngineContext, settings: Settings) -> Engine:
    """Choose the engine, with a sensible 'auto' policy by model format."""
    name = requested or settings.engine or "auto"
    if name in ENGINES and name != "auto":
        return ENGINES[name]

    # Image models must never fall through to a text engine.
    if (ctx.fmt or "").lower() == "comfyui":
        return ENGINES["comfyui"]

    preferred = (ctx.engine or "").lower()
    if preferred in ENGINES and preferred != "auto" and ENGINES[preferred].is_available(settings)[0]:
        return ENGINES[preferred]

    fmt = (ctx.fmt or "").lower()
    llama_ok = ENGINES["llama_cpp"].is_available(settings)[0]
    ollama_ok = ENGINES["ollama"].is_available(settings)[0]
    mlx_ok = ENGINES["mlx"].is_available(settings)[0]
    android_ok = ENGINES["android"].is_available(settings)[0]
    strata_ok = ENGINES["strata"].is_available(settings)[0]

    # Strata packs are only meaningful to a running Strata server.
    if fmt == "strata" and strata_ok:
        return ENGINES["strata"]

    # On Android, prefer the native GPU/NPU sidecar when it is reachable.
    if detect()["is_android"] and android_ok:
        return ENGINES["android"]

    if fmt == "gguf":
        if llama_ok and ctx.model_path:
            return ENGINES["llama_cpp"]
        if ollama_ok:
            return ENGINES["ollama"]
    if fmt == "mlx" and mlx_ok:
        return ENGINES["mlx"]
    if fmt == "safetensors":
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
