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
            entry.state = "loading"
            entry.chunks = 0
            entry.error = ""
            entry.started_at = now
            entry.last_used = now
            self._current = key
        return key

    def streaming(self, key: str) -> None:
        with self._lock:
            entry = self._models.get(key)
            if entry:
                entry.state = "streaming"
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
                entry.last_used = time.time()
            if self._current == key:
                self._current = ""

    def get(self, key: str) -> LoadedModel | None:
        with self._lock:
            return self._models.get(key)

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
