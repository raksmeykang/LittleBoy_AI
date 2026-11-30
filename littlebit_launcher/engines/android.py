"""Android native acceleration bridge.

The Python backend does not call vendor NPU SDKs directly. It talks to a local
native sidecar (llama.cpp with Vulkan, QNN/Genie, NeuroPilot, LiteRT or
ExecuTorch) through an OpenAI-compatible HTTP endpoint. The sidecar owns the
NPU/GPU kernels; this adapter owns streaming, model selection and the UI.
"""

from __future__ import annotations

import json
from typing import Iterator

import httpx

from ..config import Settings
from ..hardware import detect
from .base import ChatMessage, Engine, EngineContext, EngineUnavailable, GenerationParams


def _base(settings: Settings) -> str:
    return settings.android_sidecar_url.strip().rstrip("/")


def _chat_url(settings: Settings) -> str:
    base = _base(settings)
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def _models_url(settings: Settings) -> str:
    base = _base(settings)
    if base.endswith("/models"):
        return base
    if base.endswith("/v1"):
        return base + "/models"
    return base + "/v1/models"


def list_models(settings: Settings) -> list[str]:
    """Return model IDs exposed by the native sidecar (empty on failure)."""
    if not settings.android_sidecar_enabled:
        return []
    try:
        response = httpx.get(_models_url(settings), timeout=2.0)
        response.raise_for_status()
        payload = response.json()
    except Exception:  # noqa: BLE001 - sidecar is optional
        return []
    return [str(item.get("id")) for item in payload.get("data", []) if isinstance(item, dict) and item.get("id")]


class AndroidEngine(Engine):
    name = "android"
    label = "Android native (Vulkan / NPU sidecar)"

    def is_available(self, settings: Settings) -> tuple[bool, str]:
        if not settings.android_sidecar_enabled:
            return False, "Android sidecar disabled in settings"
        try:
            response = httpx.get(_models_url(settings), timeout=1.5)
            response.raise_for_status()
            count = len((response.json().get("data") or []))
        except Exception as exc:  # noqa: BLE001
            return False, f"Native sidecar not reachable ({_base(settings)}): {type(exc).__name__}"
        hardware = detect()
        npu = hardware["npu"]["name"] if hardware["is_android"] else "host machine"
        runtime = settings.android_runtime
        return True, f"Reachable · {count} model(s) · {npu} · runtime={runtime}"

    def stream(self, ctx: EngineContext, messages: list[ChatMessage], params: GenerationParams) -> Iterator[str]:
        if not ctx.settings.android_sidecar_enabled:
            raise EngineUnavailable("Android sidecar is disabled in settings.")
        model = ctx.ollama_name or ctx.model_name or ctx.model_path or "default"
        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "max_tokens": params.max_tokens,
        }
        try:
            with httpx.Client(timeout=httpx.Timeout(30.0, read=None)) as client:
                with client.stream("POST", _chat_url(ctx.settings), json=payload) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if not line.strip() or line.strip().startswith(":"):
                            continue
                        raw = line[5:].strip() if line.startswith("data:") else line.strip()
                        if raw == "[DONE]":
                            break
                        data = json.loads(raw)
                        if data.get("error"):
                            raise EngineUnavailable(str(data["error"]))
                        choices = data.get("choices") or []
                        if choices:
                            delta = choices[0].get("delta") or {}
                            text = delta.get("content") or ""
                        else:
                            # llama.cpp-style sidecars may emit plain token events.
                            text = data.get("content") or data.get("token") or ""
                        if text:
                            yield text
        except EngineUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            raise EngineUnavailable(f"Android sidecar request failed: {exc}") from exc
