"""Strata engine bridge.

Strata is a native inference engine with an OpenAI-compatible HTTP server. The
launcher never reimplements its kernels: it discovers the running Strata
server, lists its models and forwards chat requests with streaming intact.

Addresses use the form ``strata:<model-name>`` in the API and UI. Setting the
engine to ``strata`` also lets a registered local model address the Strata
server using its configured API model name.
"""

from __future__ import annotations

import json
import os
import shutil
from typing import Iterator

import httpx

from ..config import Settings
from .base import ChatMessage, Engine, EngineContext, EngineUnavailable, GenerationParams


def _base(settings: Settings) -> str:
    return settings.strata_url.strip().rstrip("/")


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


def _headers(settings: Settings) -> dict[str, str]:
    key = settings.strata_api_key.strip()
    return {"Authorization": f"Bearer {key}"} if key else {}


def list_models(settings: Settings) -> list[str]:
    """Return model IDs exposed by the running Strata server (empty on failure)."""
    if not settings.strata_enabled:
        return []
    try:
        response = httpx.get(_models_url(settings), headers=_headers(settings), timeout=2.0)
        response.raise_for_status()
        payload = response.json()
    except Exception:  # noqa: BLE001 - Strata is optional
        return []
    return [
        str(item.get("id"))
        for item in payload.get("data", [])
        if isinstance(item, dict) and item.get("id")
    ]


class StrataEngine(Engine):
    name = "strata"
    label = "Strata · native CUDA/HIP/SYCL/Metal engine"

    def is_available(self, settings: Settings) -> tuple[bool, str]:
        if not settings.strata_enabled:
            return False, "Strata bridge disabled in settings"
        server_detail = ""
        try:
            response = httpx.get(_models_url(settings), headers=_headers(settings), timeout=1.5)
            if response.status_code in {401, 403}:
                return False, "Strata requires an API key (set strata_api_key)"
            response.raise_for_status()
            count = len(response.json().get("data") or [])
            key = "with API key" if settings.strata_api_key.strip() else "local access"
            return True, f"Reachable · {count} model(s) · {key} · {settings.strata_cli}"
        except Exception as exc:  # noqa: BLE001
            server_detail = f"Server not reachable ({_base(settings)}): {type(exc).__name__}"

        cli = shutil.which(settings.strata_cli)
        if not cli and os.path.isfile(settings.strata_cli) and os.access(settings.strata_cli, os.X_OK):
            cli = settings.strata_cli
        if cli:
            return True, f"CLI ready at {cli}; launch a pack to start the server"
        return False, f"{server_detail}; CLI '{settings.strata_cli}' not installed"

    def stream(self, ctx: EngineContext, messages: list[ChatMessage], params: GenerationParams) -> Iterator[str]:
        if not ctx.settings.strata_enabled:
            raise EngineUnavailable("Strata bridge is disabled in settings.")
        model = ctx.ollama_name or ctx.model_name or ctx.model_path or "default"
        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "max_tokens": params.max_tokens,
        }
        headers = _headers(ctx.settings)
        headers["Content-Type"] = "application/json"
        try:
            with httpx.Client(timeout=httpx.Timeout(30.0, read=None)) as client:
                with client.stream("POST", _chat_url(ctx.settings), json=payload, headers=headers) as response:
                    if response.status_code in {401, 403}:
                        raise EngineUnavailable("Strata rejected the API key. Update strata_api_key in Settings.")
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
                            text = data.get("content") or data.get("token") or ""
                        if text:
                            yield text
        except EngineUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            raise EngineUnavailable(f"Strata request failed: {exc}") from exc
