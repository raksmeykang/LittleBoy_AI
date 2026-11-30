"""A truthful fallback so the UI and API are usable before an engine is set up."""

from __future__ import annotations

from typing import Iterator

from ..config import Settings
from .base import ChatMessage, Engine, EngineContext, GenerationParams


class DemoEngine(Engine):
    name = "demo"
    label = "Setup helper (no inference)"

    def is_available(self, settings: Settings) -> tuple[bool, str]:
        return True, "Always available — explains how to enable a real engine"

    def stream(self, ctx: EngineContext, messages: list[ChatMessage], params: GenerationParams) -> Iterator[str]:
        fmt = (ctx.fmt or "unknown").lower()
        if fmt == "safetensors":
            text = (
                "This is an experimental sub-1-bit LittleBit checkpoint in safetensors format. "
                "It needs the LittleBit custom loader from SamsungLabs/LittleBit and is not supported "
                "by llama.cpp, Ollama or MLX directly. Use the Train tab to run the distillation recipe, "
                "or download the 4B GGUF build for everyday local chat."
            )
        else:
            text = (
                "No inference engine is active yet. To enable chat: install 'llama-cpp-python' for local "
                "GGUF models, start Ollama and pull a model, or install 'mlx-lm' on Apple Silicon. "
                "You can also download the LittleBit 4B GGUF model from the Models tab. "
                "The backend, web UI and API are already running."
            )
        for word in text.split(" "):
            yield word + " "
