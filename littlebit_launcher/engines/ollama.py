"""Remote/HTTP inference through an Ollama-compatible server."""

from __future__ import annotations

import json
from typing import Iterator

import httpx

from ..config import Settings
from .base import ChatMessage, Engine, EngineContext, EngineUnavailable, GenerationParams


def _host(settings: Settings) -> str:
    return settings.ollama_host.rstrip("/")


class OllamaEngine(Engine):
    name = "ollama"
    label = "Ollama / OpenAI-compatible host"

    def is_available(self, settings: Settings) -> tuple[bool, str]:
        try:
            response = httpx.get(f"{_host(settings)}/api/tags", timeout=1.5)
            response.raise_for_status()
            count = len((response.json().get("models") or []))
            return True, f"Reachable at {_host(settings)} · {count} models"
        except Exception as exc:  # noqa: BLE001
            return False, f"Not reachable at {_host(settings)} ({type(exc).__name__})"

    def stream(self, ctx: EngineContext, messages: list[ChatMessage], params: GenerationParams) -> Iterator[str]:
        model = ctx.ollama_name or ctx.model_name or ctx.model_path
        if not model:
            raise EngineUnavailable("Select a model that has an Ollama model name, or set a default model.")
        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "options": {
                "temperature": params.temperature,
                "top_p": params.top_p,
                "num_predict": params.max_tokens,
            },
        }
        try:
            with httpx.Client(timeout=httpx.Timeout(30.0, read=None)) as client:
                with client.stream("POST", f"{_host(ctx.settings)}/api/chat", json=payload) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line.strip():
                            continue
                        data = json.loads(line)
                        if data.get("error"):
                            raise EngineUnavailable(str(data["error"]))
                        content = (data.get("message") or {}).get("content") or ""
                        if content:
                            yield content
                        if data.get("done"):
                            break
        except EngineUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            raise EngineUnavailable(f"Ollama request failed: {exc}") from exc


def warm_model(settings: Settings, model: str) -> bool:
    """Ask Ollama to load a model into memory without generating output."""
    if not model:
        return False
    with httpx.Client(timeout=httpx.Timeout(10.0, read=120.0)) as client:
        response = client.post(
            f"{_host(settings)}/api/chat",
            json={"model": model, "messages": [{"role": "user", "content": "ping"}], "stream": False, "options": {"num_predict": 1}},
        )
        response.raise_for_status()
    return True


def unload_model(settings: Settings, model: str) -> bool:
    """Ask an Ollama-compatible server to release a model immediately."""
    if not model:
        return False
    try:
        httpx.post(
            f"{_host(settings)}/api/generate",
            json={"model": model, "prompt": "", "keep_alive": 0},
            timeout=3.0,
        )
        return True
    except Exception:  # noqa: BLE001 - remote unload is best-effort
        return False
