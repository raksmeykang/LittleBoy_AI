"""Apple Silicon inference through mlx-lm."""

from __future__ import annotations

import gc
import importlib.util
import platform
import threading
from typing import Iterator

from ..config import Settings
from .base import ChatMessage, Engine, EngineContext, EngineUnavailable, GenerationParams

_cache: dict[str, tuple[object, object]] = {}
_cache_lock = threading.Lock()


class MlxEngine(Engine):
    name = "mlx"
    label = "MLX (Apple Silicon)"

    def is_available(self, settings: Settings) -> tuple[bool, str]:
        if platform.system() != "Darwin":
            return False, "MLX requires macOS on Apple Silicon"
        if importlib.util.find_spec("mlx_lm") is None:
            return False, "pip install mlx-lm"
        return True, "mlx-lm installed"

    def _load(self, source: str):
        with _cache_lock:
            cached = _cache.get(source)
            if cached:
                return cached
            try:
                from mlx_lm import load
            except ImportError as exc:  # pragma: no cover
                raise EngineUnavailable("pip install mlx-lm") from exc
            try:
                loaded = load(source)
            except Exception as exc:  # noqa: BLE001
                raise EngineUnavailable(f"Could not load MLX model: {exc}") from exc
            _cache[source] = loaded
            return loaded

    def load(self, ctx: EngineContext) -> None:
        source = ctx.model_path or ctx.model_name
        if not source:
            raise EngineUnavailable("No MLX model selected.")
        self._load(source)

    def stream(self, ctx: EngineContext, messages: list[ChatMessage], params: GenerationParams) -> Iterator[str]:
        source = ctx.model_path or ctx.model_name
        if not source:
            raise EngineUnavailable("No MLX model selected.")
        model, tokenizer = self._load(source)
        try:
            prompt = tokenizer.apply_chat_template(
                [{"role": m.role, "content": m.content} for m in messages],
                tokenize=False,
                add_generation_prompt=True,
            )
            from mlx_lm import stream_generate

            previous = ""
            for result in stream_generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=params.max_tokens,
                temp=params.temperature,
            ):
                text = getattr(result, "text", "")
                delta = text[len(previous) :] if text.startswith(previous) else text
                previous = text
                if delta:
                    yield delta
        except EngineUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            raise EngineUnavailable(f"MLX inference failed: {exc}") from exc


def load_model(ctx: EngineContext) -> None:
    MlxEngine().load(ctx)


def unload(source: str = "") -> int:
    """Evict cached MLX models; return the number removed."""
    with _cache_lock:
        if source:
            keys = [key for key in _cache if key == source or key.startswith(f"{source}:")]
        else:
            keys = list(_cache)
        for key in keys:
            _cache.pop(key, None)
    if keys:
        gc.collect()
    return len(keys)
