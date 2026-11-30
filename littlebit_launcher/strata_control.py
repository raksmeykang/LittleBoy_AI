"""Control helpers for the external Strata engine.

The launcher does not bundle Strata's native engine. It finds the installed
``strata`` CLI, starts launches with safe argument lists (never a shell string),
and exposes status/stop operations to the web UI.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .config import Settings, logs_dir

_TOKEN = re.compile(r"^[A-Za-z0-9_.+\-]+$")
_CONTEXT = re.compile(r"^(?:8|16|32|64|128|256|512)k$", re.IGNORECASE)


def cli_path(settings: Settings) -> str:
    """Return an executable path/name for the Strata CLI, or an empty string."""
    configured = (settings.strata_cli or "").strip()
    if configured:
        path = Path(configured).expanduser()
        if path.is_file() or shutil.which(configured):
            return str(path) if path.is_file() else configured
    return shutil.which("strata") or ""


def server_port(settings: Settings) -> int:
    """Derive the Strata server port from the configured base URL."""
    try:
        port = urlparse(settings.strata_url).port
    except ValueError:
        port = None
    return port or 8080


def _run(args: list[str], timeout: int = 15) -> dict[str, Any]:
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
    except FileNotFoundError:
        return {"ok": False, "error": f"Command not found: {args[0]}"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"Timed out after {timeout}s: {shlex.join(args)}"}
    except OSError as exc:
        return {"ok": False, "error": f"Could not run {args[0]}: {exc}"}
    stdout, stderr = result.stdout.strip(), result.stderr.strip()
    payload: Any = None
    if stdout:
        try:
            payload = json.loads(stdout)
        except ValueError:
            start, end = stdout.find("{"), stdout.rfind("}")
            if start >= 0 and end > start:
                try:
                    payload = json.loads(stdout[start : end + 1])
                except ValueError:
                    pass
    return {
        "ok": result.returncode == 0,
        "exit_code": result.returncode,
        "command": shlex.join(args),
        "data": payload,
        "output": stdout,
        "error": stderr,
    }


def status(settings: Settings) -> dict[str, Any]:
    """Report CLI installation and the current Strata launch status."""
    executable = cli_path(settings)
    result: dict[str, Any] = {
        "installed": bool(executable),
        "cli": executable or settings.strata_cli or "strata",
        "url": settings.strata_url,
        "port": server_port(settings),
    }
    if not executable:
        result["ok"] = False
        result["error"] = "Strata CLI not found. Install it with the one-line installer or set strata_cli."
        return result
    result.update(_run([executable, "launch", "--status", "--output", "json"]))
    return result


def _token(value: Any, label: str, *, required: bool = False) -> str:
    text = str(value or "").strip()
    if not text:
        if required:
            raise ValueError(f"{label} is required")
        return ""
    if not _TOKEN.match(text):
        raise ValueError(f"{label} contains unsupported characters")
    return text


def _phrase(value: Any, label: str) -> str:
    """Validate a human-friendly value that may contain spaces (preset names)."""
    text = str(value or "").strip()
    if not text:
        return ""
    if any(ord(char) < 32 for char in text) or len(text) > 120:
        raise ValueError(f"{label} contains unsupported characters")
    return text


def _path(value: Any, label: str) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    path = Path(text).expanduser()
    if not path.exists():
        raise ValueError(f"{label} does not exist: {path}")
    return str(path.resolve())


def launch(settings: Settings, payload: dict[str, Any]) -> dict[str, Any]:
    """Start ``strata launch`` in the background and return the command used."""
    executable = cli_path(settings)
    if not executable:
        raise RuntimeError(
            "Strata CLI not found. Install the Terminal with: "
            "curl -fsSL https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh"
        )

    preset = _phrase(payload.get("preset"), "preset")
    family = _token(payload.get("family"), "family")
    model = _token(payload.get("model"), "model")
    model_path = _path(payload.get("model_path"), "model_path")
    label = _token(payload.get("label"), "label")

    command = [executable, "launch"]
    if preset:
        command += ["--preset", preset]
    elif model_path:
        command += ["--model-path", model_path]
        if label:
            command += ["--custom-label", label]
    elif family and model:
        command += ["--family", family, "--model", model]
    else:
        raise ValueError("Use a preset, or provide model_path, or family + model")

    port = int(payload.get("port") or server_port(settings))
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    command += ["--port", str(port)]

    context = str(payload.get("context") or "").strip()
    if context:
        if not (_CONTEXT.match(context) or context.isdigit()):
            raise ValueError("context must look like 32k or a token count")
        command += ["--context", context.lower()]

    vision = str(payload.get("vision") or "").strip().lower()
    if vision:
        if vision not in {"off", "on", "gpu", "cpu"}:
            raise ValueError("vision must be off, on, gpu or cpu")
        command += ["--vision", vision]

    parallel = payload.get("parallel")
    if parallel not in (None, ""):
        slots = int(parallel)
        if not 1 <= slots <= 64:
            raise ValueError("parallel must be between 1 and 64")
        command += ["--parallel", str(slots)]

    access = str(payload.get("access") or "").strip().lower()
    if access:
        if access not in {"local", "lan", "cloudflare", "tailscale"}:
            raise ValueError("access must be local, lan, cloudflare or tailscale")
        command += ["--access", access]

    data_dir = _path(payload.get("data_dir"), "data_dir")
    if data_dir:
        command += ["--data-dir", data_dir]

    gpus = _token(payload.get("gpus"), "gpus")
    if gpus and re.fullmatch(r"[0-9,]+", gpus):
        command += ["--gpu", gpus]

    command += ["--yes", "--no-tui"]
    if payload.get("restart"):
        command.append("--restart")
    if payload.get("no_api_key") and not settings.strata_api_key.strip():
        command.append("--no-api-key")

    env = os.environ.copy()
    if settings.strata_api_key.strip():
        env["LITTLEBIT_STRATA_API_KEY"] = settings.strata_api_key.strip()
        command += ["--api-key-env", "LITTLEBIT_STRATA_API_KEY"]

    log_path = logs_dir() / f"strata-launch-{int(time.time())}.log"
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"$ {shlex.join(command)}\n")
        log.flush()
        popen_kwargs: dict[str, Any] = {"stdout": log, "stderr": subprocess.STDOUT, "env": env}
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["start_new_session"] = True
        try:
            process = subprocess.Popen(command, **popen_kwargs)
        except OSError as exc:
            raise RuntimeError(f"Could not start Strata: {exc}") from exc

    return {
        "ok": True,
        "pid": process.pid,
        "command": shlex.join(command),
        "log": str(log_path),
        "url": settings.strata_url,
        "note": "Strata is downloading/starting in the background. Refresh until models appear.",
    }


def stop(settings: Settings) -> dict[str, Any]:
    """Stop the running Strata launch."""
    executable = cli_path(settings)
    if not executable:
        raise RuntimeError("Strata CLI not found; nothing to stop.")
    return _run([executable, "launch", "--stop"], timeout=20)


def notes(settings: Settings) -> list[str]:
    return [
        "Downloaded .strata packs are data files: a running Strata server performs the inference.",
        f"The launcher talks to {settings.strata_url}. Keep --access local unless you intend to share it.",
        "Install/refresh the Terminal with strata --version, then use strata launch --status to inspect the server.",
        "Use strata:<model> in any OpenAI-compatible client to force the Strata engine.",
        "A generated Strata API key can be pasted into Settings → Strata bridge; it stays out of the launch command line.",
    ]
