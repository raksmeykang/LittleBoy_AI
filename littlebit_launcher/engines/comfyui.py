"""Truthful chat adapter for ComfyUI model records.

ComfyUI is an image-generation workflow engine, not a chat backend. Keeping a
small adapter lets the launcher report that clearly instead of silently
handing a `.safetensors` checkpoint to llama.cpp or the demo helper. Workflow
execution is exposed separately at ``/comfy/api/prompt``.
"""

from __future__ import annotations

from typing import Iterator

from .. import comfyui as comfy
from ..config import Settings
from .base import ChatMessage, Engine, EngineContext, GenerationParams


class ComfyUIEngine(Engine):
    name = "comfyui"
    label = "ComfyUI · workflows only (no chat)"

    def is_available(self, settings: Settings) -> tuple[bool, str]:
        if not settings.comfyui_enabled:
            return False, "ComfyUI bridge disabled in settings"
        reachable, detail = comfy.is_reachable(settings)
        if reachable:
            return True, f"{detail}; use /comfy/api/prompt for workflows (not chat)"
        return False, f"{detail}; model folders remain available at /comfy/api/models"

    def stream(
        self,
        ctx: EngineContext,
        messages: list[ChatMessage],
        params: GenerationParams,
    ) -> Iterator[str]:
        yield (
            "This is a ComfyUI image model, so it cannot answer chat requests. "
            "Open /comfy/ to manage models and queue workflows, or POST a workflow "
            "to /comfy/api/prompt. Chat requires a text model and a text engine "
            "(llama.cpp, Ollama, MLX, Android or Strata)."
        )
