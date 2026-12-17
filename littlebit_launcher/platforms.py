"""Host-platform detection and per-OS engine support.

The backend always runs in a Linux container, so platform.system() inside it
cannot tell which native app is talking to it. Linux/macOS/Windows/Android apps
send an ``X-LittleBoy-OS`` header with every request; the UI also accepts an
``?os=`` override for testing. Unknown platforms keep the full engine list.
"""

from __future__ import annotations

import os
from typing import Any

LINUX = "linux"
MACOS = "macos"
WINDOWS = "windows"
ANDROID = "android"
IOS = "ios"

# Engines that make sense on each host OS. The demo/setup helper is universal.
PLATFORM_ENGINES: dict[str, set[str]] = {
    LINUX: {"llama_cpp", "ollama", "strata", "comfyui", "littlebit", "transformers", "demo"},
    MACOS: {"llama_cpp", "ollama", "mlx", "strata", "comfyui", "littlebit", "transformers", "demo"},
    WINDOWS: {"llama_cpp", "ollama", "strata", "comfyui", "littlebit", "transformers", "demo"},
    ANDROID: {"android", "llama_cpp", "ollama", "demo"},
    IOS: {"mlx", "ollama", "demo"},
}

LABELS = {
    LINUX: "Linux",
    MACOS: "macOS",
    WINDOWS: "Windows",
    ANDROID: "Android",
    IOS: "iOS",
    "unknown": "this device",
}


def normalize(value: str | None) -> str:
    """Map a browser/platform string to a canonical OS name."""
    text = (value or "").lower()
    if not text:
        return "unknown"
    if "android" in text:
        return ANDROID
    if any(token in text for token in ("iphone", "ipad", "ipod", "ios")):
        return IOS
    if "mac" in text or "darwin" in text or "macintosh" in text or "mac os" in text:
        return MACOS
    if "win" in text:
        return WINDOWS
    if "linux" in text:
        return LINUX
    return "unknown"


def request_os(request: Any) -> str:
    """Read the host OS from the native app request."""
    return normalize(
        request.headers.get("x-littleboy-os")
        or request.query_params.get("os")
        or os.environ.get("LITTLEBIT_HOST_OS", "")
    )


def supported(host_os: str | None) -> set[str] | None:
    """Return allowed engine names, or None when nothing should be filtered."""
    return PLATFORM_ENGINES.get(normalize(host_os))


def label(host_os: str | None) -> str:
    return LABELS.get(normalize(host_os), normalize(host_os))
