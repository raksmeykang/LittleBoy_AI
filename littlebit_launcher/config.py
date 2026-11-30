"""Paths and persistent settings for LittleBoy AI."""

from __future__ import annotations

import json
import os
import platform
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import APP_NAME

ENV_HOME = "LITTLEBIT_HOME"


def data_home() -> Path:
    """Return the writable data directory, honouring LITTLEBIT_HOME."""
    override = os.environ.get(ENV_HOME)
    root = Path(override).expanduser() if override else Path.home() / ".littlebit-launcher"
    root.mkdir(parents=True, exist_ok=True)
    return root


def models_dir(settings: Settings | None = None) -> Path:
    """Return the LLM model library root, honouring a manual directory."""
    settings = settings or load_settings()
    raw = str(getattr(settings, "llm_models_dir", "") or "").strip()
    path = Path(raw).expanduser().resolve() if raw else (data_home() / "models").resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def training_dir() -> Path:
    path = data_home() / "training"
    path.mkdir(parents=True, exist_ok=True)
    return path


def logs_dir() -> Path:
    path = data_home() / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def settings_file() -> Path:
    return data_home() / "settings.json"


def registry_file() -> Path:
    return data_home() / "models.json"


def jobs_file() -> Path:
    return data_home() / "jobs.json"


@dataclass
class Settings:
    engine: str = "auto"  # auto | llama_cpp | ollama | mlx | android | strata | comfyui | demo
    ollama_host: str = "http://127.0.0.1:11434"
    default_model: str = ""
    host: str = "127.0.0.1"
    port: int = 8765
    max_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.9
    context_size: int = 4096
    gpu_layers: int = -1
    allow_lan: bool = False
    theme: str = "dark"
    littlebit_repo_dir: str = ""
    llm_models_dir: str = ""  # manual host/container directory for downloaded LLM models
    android_runtime: str = "auto"  # auto | llama_vulkan | qnn | neuron | litert | executorch
    android_sidecar_url: str = "http://127.0.0.1:8080/v1"
    android_sidecar_enabled: bool = True
    strata_enabled: bool = True
    strata_url: str = "http://127.0.0.1:8080/v1"
    strata_api_key: str = ""
    strata_cli: str = "strata"
    comfyui_enabled: bool = True
    comfyui_url: str = "http://127.0.0.1:8188"
    comfyui_home: str = ""  # ComfyUI install dir; empty uses <data_home>/comfyui
    comfyui_models_dir: str = ""  # optional override for the models/ tree
    comfyui_api_key: str = ""
    extra_cors_origins: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_VALID_ENGINES = {"auto", "llama_cpp", "ollama", "mlx", "android", "strata", "comfyui", "demo"}
_VALID_ANDROID_RUNTIMES = {"auto", "llama_vulkan", "qnn", "neuron", "litert", "executorch"}


def load_settings() -> Settings:
    settings = Settings()
    path = settings_file()
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            for key, value in payload.items():
                if hasattr(settings, key):
                    setattr(settings, key, value)
        except (OSError, ValueError, TypeError):
            pass

    # Environment overrides are handy for containers and launcher scripts.
    settings.host = os.environ.get("LITTLEBIT_HOST", settings.host)
    port = os.environ.get("LITTLEBIT_PORT")
    if port and port.isdigit():
        settings.port = int(port)
    settings.llm_models_dir = os.environ.get("LITTLEBIT_LLM_MODELS_DIR", settings.llm_models_dir)
    settings.android_sidecar_url = os.environ.get(
        "LITTLEBIT_ANDROID_SIDECAR_URL", settings.android_sidecar_url
    )
    settings.android_runtime = os.environ.get("LITTLEBIT_ANDROID_RUNTIME", settings.android_runtime)
    sidecar_enabled = os.environ.get("LITTLEBIT_ANDROID_SIDECAR_ENABLED")
    if sidecar_enabled is not None:
        settings.android_sidecar_enabled = sidecar_enabled.strip().lower() in {"1", "true", "yes", "on"}
    settings.strata_url = os.environ.get("LITTLEBIT_STRATA_URL", settings.strata_url)
    settings.strata_api_key = os.environ.get("LITTLEBIT_STRATA_API_KEY", settings.strata_api_key)
    settings.strata_cli = os.environ.get("LITTLEBIT_STRATA_CLI", settings.strata_cli)
    strata_enabled = os.environ.get("LITTLEBIT_STRATA_ENABLED")
    if strata_enabled is not None:
        settings.strata_enabled = strata_enabled.strip().lower() in {"1", "true", "yes", "on"}
    settings.comfyui_url = os.environ.get("LITTLEBIT_COMFYUI_URL", settings.comfyui_url)
    settings.comfyui_home = os.environ.get("LITTLEBIT_COMFYUI_HOME", settings.comfyui_home)
    settings.comfyui_models_dir = os.environ.get("LITTLEBIT_COMFYUI_MODELS_DIR", settings.comfyui_models_dir)
    settings.comfyui_api_key = os.environ.get("LITTLEBIT_COMFYUI_API_KEY", settings.comfyui_api_key)
    comfyui_enabled = os.environ.get("LITTLEBIT_COMFYUI_ENABLED")
    if comfyui_enabled is not None:
        settings.comfyui_enabled = comfyui_enabled.strip().lower() in {"1", "true", "yes", "on"}
    if settings.engine not in _VALID_ENGINES:
        settings.engine = "auto"
    if settings.android_runtime not in _VALID_ANDROID_RUNTIMES:
        settings.android_runtime = "auto"
    if settings.allow_lan and settings.host in {"127.0.0.1", "localhost"}:
        settings.host = "0.0.0.0"
    return settings


def save_settings(settings: Settings) -> Settings:
    path = settings_file()
    payload = settings.to_dict()
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return settings


def system_info() -> dict[str, Any]:
    return {
        "app": APP_NAME,
        "platform": platform.system(),
        "platform_release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "data_home": str(data_home()),
        "models_dir": str(models_dir()),
        "llm_models_dir": str(models_dir()),
        "training_dir": str(training_dir()),
    }
