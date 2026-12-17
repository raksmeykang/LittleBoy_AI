"""Chat API — native SSE endpoint plus OpenAI-compatible /v1 endpoints."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, AsyncIterator

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from ..engines import Engine, EngineContext, GenerationParams, select_engine, to_chat_messages
from ..engines.base import friendly_error
from ..platforms import request_os

router = APIRouter(tags=["chat"])

_END = object()


def _next_token(iterator: Any) -> Any:
    """next() wrapper safe for asyncio.to_thread (StopIteration cannot cross threads)."""
    try:
        return next(iterator)
    except StopIteration:
        return _END


def _resolve(
    request: Request, model_ref: str = "", engine_hint: str = ""
) -> tuple[EngineContext, Engine, str, str]:
    settings = request.app.state.settings
    ref = (model_ref or settings.default_model or "").strip()
    if ref.lower() in {"default", "auto", "none"}:
        ref = ""

    # "android:<model>" and "strata:<model>" address models hosted by external
    # native servers. The prefix always wins over the global engine preference.
    remote_name = ""
    remote_engine = ""
    lowered = ref.lower()
    for prefix, engine_name in (("android:", "android"), ("strata:", "strata")):
        if lowered.startswith(prefix):
            remote_name = ref.split(":", 1)[1].strip()
            remote_engine = engine_name
            ref = ""
            engine_hint = engine_name
            break

    model = request.app.state.models.get(ref) if ref else None
    name = remote_name or ref

    ctx = EngineContext(
        settings=settings,
        model_path=str(request.app.state.models.resolve(ref)) if model else "",
        model_name=name,
        ollama_name=(remote_name or (model.ollama_name if model and model.ollama_name else name)),
        fmt=model.fmt if model else (
            "gguf" if remote_engine == "android" else "strata" if remote_engine == "strata" else ""
        ),
        engine=(model.engine if model else remote_engine),
    )
    engine = select_engine(engine_hint, ctx, settings, request_os(request))
    if remote_name:
        display = f"{remote_engine.capitalize()} · {remote_name}"
    else:
        display = model.name if model else (ref or engine.label)
    loaded_key = request.app.state.loaded_models.start(ctx, engine, display)
    return ctx, engine, display, loaded_key


def _header(value: str) -> str:
    text = " ".join(str(value).split())[:200]
    return text.encode("latin-1", "replace").decode("latin-1")


def _params(payload: dict[str, Any], settings: Any) -> GenerationParams:
    max_tokens = int(payload.get("max_tokens") or payload.get("n_predict") or settings.max_tokens)
    temperature = float(payload.get("temperature") if payload.get("temperature") is not None else settings.temperature)
    top_p = float(payload.get("top_p") if payload.get("top_p") is not None else settings.top_p)
    return GenerationParams(
        max_tokens=max(1, min(max_tokens, 32000)),
        temperature=max(0.0, min(temperature, 2.0)),
        top_p=max(0.0, min(top_p, 1.0)),
    )


async def _events(
    request: Request,
    ctx: EngineContext,
    engine: Engine,
    messages: list[Any],
    params: GenerationParams,
    loaded_key: str,
) -> AsyncIterator[dict[str, Any]]:
    loaded = request.app.state.loaded_models
    error = ""
    try:
        async with request.app.state.generation_lock:
            iterator = engine.stream(ctx, messages, params)
            streaming = False
            loaded.phase(loaded_key, "reading")
            first_at: float | None = None
            while True:
                wait_started = time.time()
                text = await asyncio.to_thread(_next_token, iterator)
                if text is _END:
                    break
                if text:
                    if not streaming:
                        first_at = time.time()
                        loaded.streaming(loaded_key)
                        loaded.phase(
                            loaded_key,
                            "generating",
                            prompt_tokens=getattr(ctx, "prompt_tokens", None),
                            prefill_s=max(0.0, first_at - wait_started),
                        )
                        streaming = True
                    loaded.chunk(loaded_key)
                    yield {"type": "delta", "text": text}
    except Exception as exc:  # noqa: BLE001 - surfaced to the client
        import logging

        logging.getLogger(__name__).exception("Chat stream failed")
        error = friendly_error(exc)
        yield {"type": "error", "message": error}
    finally:
        loaded.finish(loaded_key, error=error)
    yield {"type": "done"}


@router.post("/api/chat")
async def chat(payload: dict[str, Any], request: Request) -> Any:
    raw_messages = payload.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise HTTPException(400, "messages must be a non-empty array")
    messages = to_chat_messages(raw_messages)
    if not messages:
        raise HTTPException(400, "No usable messages found")
    ctx, engine, display, loaded_key = _resolve(
        request, str(payload.get("model") or ""), str(payload.get("engine") or "")
    )
    params = _params(payload, request.app.state.settings)
    stream = bool(payload.get("stream", True))

    if not stream:
        text = ""
        error = ""
        async for event in _events(request, ctx, engine, messages, params, loaded_key):
            if event["type"] == "delta":
                text += event["text"]
            elif event["type"] == "error":
                error = event["message"]
        if error:
            raise HTTPException(500, error)
        return {"text": text, "model": display, "engine": engine.name}

    async def sse() -> AsyncIterator[str]:
        yield "data: " + json.dumps({"event": "start", "model": display, "engine": engine.name}) + "\n\n"
        async for event in _events(request, ctx, engine, messages, params, loaded_key):
            if event["type"] == "delta":
                yield "data: " + json.dumps({"delta": event["text"]}) + "\n\n"
            elif event["type"] == "error":
                yield "data: " + json.dumps({"error": event["message"]}) + "\n\n"
        yield "data: " + json.dumps({"done": True}) + "\n\n"

    return StreamingResponse(
        sse(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-LittleBoy-Model": _header(display),
            "X-LittleBoy-Engine": _header(engine.name),
        },
    )


@router.get("/v1/models")
def openai_models(request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    data = [
        {
            "id": model["id"],
            "object": "model",
            "created": int(time.time()),
            "owned_by": model.get("source", "local"),
        }
        for model in request.app.state.models.list()
    ]
    if settings.engine in {"auto", "ollama"}:
        try:
            response = httpx.get(f"{settings.ollama_host.rstrip('/')}/api/tags", timeout=1.5)
            for entry in response.json().get("models") or []:
                name = entry.get("name")
                if name:
                    data.append(
                        {"id": name, "object": "model", "created": int(time.time()), "owned_by": "ollama"}
                    )
        except Exception:  # noqa: BLE001 - Ollama is optional
            pass
    if settings.android_sidecar_enabled:
        try:
            from ..engines.android import list_models as sidecar_models

            for name in sidecar_models(settings):
                data.append(
                    {
                        "id": f"android:{name}",
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "android-native",
                    }
                )
        except Exception:  # noqa: BLE001 - sidecar is optional
            pass
    if settings.strata_enabled:
        try:
            from ..engines.strata import list_models as strata_models

            for name in strata_models(settings):
                data.append(
                    {
                        "id": f"strata:{name}",
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "strata-native",
                    }
                )
        except Exception:  # noqa: BLE001 - Strata is optional
            pass
    return {"object": "list", "data": data}


@router.post("/v1/chat/completions")
async def openai_chat(payload: dict[str, Any], request: Request) -> Any:
    raw_messages = payload.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise HTTPException(400, "messages must be a non-empty array")
    messages = to_chat_messages(raw_messages)
    if not messages:
        raise HTTPException(400, "No usable messages found")

    ctx, engine, display, loaded_key = _resolve(
        request, str(payload.get("model") or ""), str(payload.get("engine") or "")
    )
    params = _params(payload, request.app.state.settings)
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    stream = bool(payload.get("stream", False))

    def chunk(delta: dict[str, Any], finish: str | None = None) -> str:
        return "data: " + json.dumps(
            {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": payload.get("model") or display,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
        ) + "\n\n"

    if not stream:
        text = ""
        error = ""
        async for event in _events(request, ctx, engine, messages, params, loaded_key):
            if event["type"] == "delta":
                text += event["text"]
            elif event["type"] == "error":
                error = event["message"]
        if error:
            raise HTTPException(500, error)
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": payload.get("model") or display,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    async def sse() -> AsyncIterator[str]:
        yield chunk({"role": "assistant", "content": ""})
        async for event in _events(request, ctx, engine, messages, params, loaded_key):
            if event["type"] == "delta":
                yield chunk({"content": event["text"]})
            elif event["type"] == "error":
                yield "data: " + json.dumps({"error": event["message"]}) + "\n\n"
        yield chunk({}, "stop")
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        sse(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-LittleBoy-Model": _header(display),
            "X-LittleBoy-Engine": _header(engine.name),
        },
    )
