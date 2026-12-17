"""Shared engine interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterator

from ..config import Settings


@dataclass
class ChatMessage:
    role: str
    content: str


@dataclass
class GenerationParams:
    max_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.9


@dataclass
class EngineContext:
    """Everything an engine needs to answer one request."""

    settings: Settings = field(default_factory=Settings)
    model_path: str = ""
    model_name: str = ""
    ollama_name: str = ""
    fmt: str = ""
    engine: str = ""  # preferred engine hint stored on the model record


def friendly_error(exc: BaseException) -> str:
    """User-facing error text: no exception class names or module paths."""
    if isinstance(exc, EngineUnavailable):
        return str(exc) or "The model could not be used."
    return "Something went wrong while running the model. Check the app log for details."


class EngineUnavailable(RuntimeError):
    pass


class Engine(ABC):
    name = "base"
    label = "Base"

    @abstractmethod
    def is_available(self, settings: Settings) -> tuple[bool, str]:
        """Return (available, human-readable detail)."""

    @abstractmethod
    def stream(self, ctx: EngineContext, messages: list[ChatMessage], params: GenerationParams) -> Iterator[str]:
        """Yield text deltas."""


def to_chat_messages(raw: list[dict[str, Any]]) -> list[ChatMessage]:
    messages: list[ChatMessage] = []
    for item in raw:
        role = str(item.get("role", "user")).lower()
        content = str(item.get("content", ""))
        if role in {"system", "user", "assistant"} and content:
            messages.append(ChatMessage(role=role, content=content))
    return messages
