"""Track models currently held by the inference engines.

A chat request is the point where a model becomes "loaded" in this app: the
engine creates or reuses its in-memory model object while streaming. This
manager records that state so the UI can show a loading animation, identify
which model a stream is coming from, and offer an explicit unload action.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .engines.base import Engine, EngineContext

_REMOTE_ENGINES = {"ollama", "strata", "android"}


def _stamp(value: float) -> str:
    return datetime.fromtimestamp(value, tz=timezone.utc).isoformat(timespec="seconds")


@dataclass
class LoadedModel:
    id: str
    name: str
    engine: str
    engine_label: str
    model_ref: str
    model_path: str = ""
    state: str = "loaded"
    chunks: int = 0
    remote: bool = False
    started_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    error: str = ""
    progress: float = 0.0
    message: str = ""
    phase: str = ""
    prompt_tokens: int = 0
    prefill_s: float = 0.0

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "engine": self.engine,
            "engine_label": self.engine_label,
            "model_ref": self.model_ref,
            "model_path": self.model_path,
            "state": self.state,
            "chunks": self.chunks,
            "remote": self.remote,
            "started_at": _stamp(self.started_at),
            "last_used": _stamp(self.last_used),
            "error": self.error,
            "progress": round(self.progress, 1),
            "message": self.message,
            "phase": self.phase,
            "prompt_tokens": self.prompt_tokens,
            "prefill_s": round(self.prefill_s, 2),
        }


class LoadedModels:
    """Thread-safe registry of in-memory models and the active stream."""

    def __init__(self) -> None:
        self._models: dict[str, LoadedModel] = {}
        self._current = ""
        self._lock = threading.RLock()

    def key(self, ctx: EngineContext, engine: Engine, display: str) -> str:
        if ctx.model_path:
            return f"path:{ctx.model_path}"
        if ctx.ollama_name:
            return f"ollama:{ctx.ollama_name}"
        if ctx.model_name:
            return f"{engine.name}:{ctx.model_name}"
        return f"{engine.name}:{display or 'default'}"

    def start(self, ctx: EngineContext, engine: Engine, display: str) -> str:
        key = self.key(ctx, engine, display)
        now = time.time()
        with self._lock:
            entry = self._models.get(key)
            if entry is None:
                entry = LoadedModel(
                    id=key,
                    name=display or ctx.model_name or engine.label,
                    engine=engine.name,
                    engine_label=engine.label,
                    model_ref=ctx.ollama_name or ctx.model_name or ctx.model_path or display,
                    model_path=ctx.model_path,
                    remote=engine.name in _REMOTE_ENGINES,
                )
                self._models[key] = entry
            else:
                entry.name = display or entry.name
                entry.engine_label = engine.label
                if entry.state in {"loaded", "streaming"}:
                    # The model is already in memory: a new request reuses it and
                    # must not reset the entry back to "loading".
                    entry.last_used = now
                    self._current = key
                    return key
            entry.state = "loading"
            entry.chunks = 0
            entry.error = ""
            entry.progress = 0.0
            entry.message = "Starting model load…"
            entry.started_at = now
            entry.last_used = now
            self._current = key
        return key

    def progress(self, key: str, percent: float | None = None, message: str = "") -> None:
        with self._lock:
            entry = self._models.get(key)
            if not entry:
                return
            if percent is not None:
                value = float(percent)
                if value < 0:
                    entry.progress = -1.0
                else:
                    entry.progress = max(entry.progress, min(100.0, value))
            if message:
                entry.message = message
            entry.last_used = time.time()

    def streaming(self, key: str) -> None:
        with self._lock:
            entry = self._models.get(key)
            if entry:
                entry.state = "streaming"
                # Per-request counters: reset when this request's stream starts.
                entry.chunks = 0
                entry.phase = "reading"
                entry.prompt_tokens = 0
                entry.prefill_s = 0.0
                entry.started_at = time.time()
                entry.progress = max(entry.progress, 95.0)
                entry.message = "Streaming response…"
                entry.last_used = time.time()

    def phase(self, key: str, name: str, prompt_tokens: int | None = None, prefill_s: float | None = None) -> None:
        with self._lock:
            entry = self._models.get(key)
            if not entry:
                return
            entry.phase = name
            if prompt_tokens:
                entry.prompt_tokens = int(prompt_tokens)
            if prefill_s is not None:
                entry.prefill_s = float(prefill_s)
            entry.last_used = time.time()

    def chunk(self, key: str) -> None:
        with self._lock:
            entry = self._models.get(key)
            if entry:
                entry.chunks += 1
                entry.last_used = time.time()

    def finish(self, key: str, error: str = "") -> None:
        with self._lock:
            entry = self._models.get(key)
            if entry:
                entry.state = "failed" if error else "loaded"
                entry.error = error
                if error:
                    entry.message = error
                else:
                    entry.progress = 100.0
                    if not entry.message or entry.message == "Starting model load…" or entry.message.startswith("Streaming response"):
                        entry.message = "Model ready"
                entry.last_used = time.time()
            if self._current == key:
                self._current = ""

    def get(self, key: str) -> LoadedModel | None:
        with self._lock:
            return self._models.get(key)

    def find_by_model_path(self, model_path: str) -> LoadedModel | None:
        if not model_path:
            return None
        with self._lock:
            for entry in self._models.values():
                if entry.model_path == model_path:
                    return entry
        return None

    def find_by_ref(self, engine: str, ref: str) -> LoadedModel | None:
        if not ref:
            return None
        with self._lock:
            for entry in self._models.values():
                if entry.engine == engine and entry.model_ref == ref:
                    return entry
        return None

    def remove(self, key: str) -> LoadedModel | None:
        with self._lock:
            entry = self._models.pop(key, None)
            if self._current == key:
                self._current = ""
            return entry

    def current(self) -> dict[str, Any] | None:
        with self._lock:
            entry = self._models.get(self._current) if self._current else None
            return entry.public() if entry else None

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            entries = sorted(self._models.values(), key=lambda item: item.last_used, reverse=True)
            return [entry.public() for entry in entries]


__all__ = ["LoadedModel", "LoadedModels"]
