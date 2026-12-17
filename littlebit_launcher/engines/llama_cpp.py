"""Local GGUF inference through llama-cpp-python."""

from __future__ import annotations

import gc
import importlib.util
import threading
from typing import Any, Iterator

from ..config import Settings
from .base import ChatMessage, Engine, EngineContext, EngineUnavailable, GenerationParams

_cache: dict[tuple[str, int, int], Any] = {}
_cache_lock = threading.Lock()


class LlamaCppEngine(Engine):
    name = "llama_cpp"
    label = "llama.cpp (local GGUF)"

    def is_available(self, settings: Settings) -> tuple[bool, str]:
        if importlib.util.find_spec("llama_cpp") is None:
            return False, "pip install llama-cpp-python"
        return True, "llama-cpp-python installed"

    def _model(self, ctx: EngineContext):
        if not ctx.model_path:
            raise EngineUnavailable(
                "No local GGUF model selected. Download one from the Models tab or import a .gguf file."
            )
        key = (ctx.model_path, ctx.settings.context_size, ctx.settings.gpu_layers)
        with _cache_lock:
            existing = _cache.get(key)
            if existing is not None:
                return existing
            try:
                from llama_cpp import Llama
            except ImportError as exc:  # pragma: no cover - guarded by is_available
                raise EngineUnavailable("pip install llama-cpp-python") from exc
            try:
                llm = Llama(
                    model_path=ctx.model_path,
                    n_ctx=ctx.settings.context_size,
                    n_gpu_layers=ctx.settings.gpu_layers,
                    n_batch=max(1, int(ctx.settings.batch_size)),
                    n_ubatch=max(1, int(ctx.settings.ubatch_size)),
                    verbose=False,
                )
            except Exception as exc:  # noqa: BLE001
                raise EngineUnavailable(f"Could not load GGUF model: {exc}") from exc
            _cache[key] = llm
            return llm

    def load(self, ctx: EngineContext) -> None:
        self._model(ctx)

    def stream(self, ctx: EngineContext, messages: list[ChatMessage], params: GenerationParams) -> Iterator[str]:
        llm = self._model(ctx)
        payload = [{"role": m.role, "content": m.content} for m in messages]
        try:
            chunks = llm.create_chat_completion(
                messages=payload,
                max_tokens=params.max_tokens,
                temperature=params.temperature,
                top_p=params.top_p,
                stream=True,
            )
            for chunk in chunks:
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                text = delta.get("content") or ""
                if text:
                    yield text
        except Exception as exc:  # noqa: BLE001
            raise EngineUnavailable(f"llama.cpp inference failed: {exc}") from exc


def load_model(ctx: EngineContext) -> None:
    LlamaCppEngine().load(ctx)


def unload(model_path: str = "") -> int:
    """Evict cached llama.cpp models; return the number removed."""
    with _cache_lock:
        if model_path:
            keys = [key for key in _cache if key[0] == model_path]
        else:
            keys = list(_cache)
        removed: list[Any] = [_cache.pop(key) for key in keys]
    for llm in removed:
        close = getattr(llm, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001 - best-effort native cleanup
                pass
    if removed:
        gc.collect()
    return len(keys)
