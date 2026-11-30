"""Training job runner for the LittleBit distillation recipe (and custom commands)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .config import jobs_file, load_settings, logs_dir, training_dir

LITTLEBIT_REPO = "https://github.com/SamsungLabs/LittleBit.git"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


PRESETS: list[dict[str, Any]] = [
    {
        "id": "littlebit2-8b",
        "title": "LittleBit-2 · Qwen3-8B → 0.55 bpw",
        "description": "Five-step recipe: SVD factorization, Joint-ITQ, SmoothSign, residual path and distillation. Needs a CUDA GPU and several hours.",
        "requires_repo": True,
        "command": "bash train.sh",
        "fields": [
            {"key": "MODEL_ID", "label": "Teacher model", "default": "Qwen/Qwen3-8B"},
            {"key": "EPOCHS", "label": "Epochs", "default": "0.5"},
            {"key": "NUM_GPUS", "label": "GPU count", "default": "1"},
            {"key": "EFF_BIT", "label": "Target bits/weight", "default": "0.55"},
            {"key": "QUANT_MOD", "label": "Quant module", "default": "LittleBitLinear"},
            {"key": "USE_ITQ", "label": "Joint-ITQ rotation", "default": "True"},
            {"key": "QUANT_FUNC", "label": "Binarization function", "default": "SmoothSign"},
            {"key": "RESIDUAL", "label": "Residual path", "default": "True"},
            {"key": "L2L_LOSS_SCALE", "label": "Distillation loss scale", "default": "10.0"},
        ],
    },
    {
        "id": "littlebit2-4b",
        "title": "LittleBit-2 · Qwen3-4B quick run",
        "description": "Smaller teacher for a first end-to-end run on a single 24 GB GPU.",
        "requires_repo": True,
        "command": "bash train.sh",
        "fields": [
            {"key": "MODEL_ID", "label": "Teacher model", "default": "Qwen/Qwen3-4B"},
            {"key": "EPOCHS", "label": "Epochs", "default": "0.5"},
            {"key": "NUM_GPUS", "label": "GPU count", "default": "1"},
            {"key": "EFF_BIT", "label": "Target bits/weight", "default": "0.55"},
            {"key": "QUANT_MOD", "label": "Quant module", "default": "LittleBitLinear"},
            {"key": "USE_ITQ", "label": "Joint-ITQ rotation", "default": "True"},
            {"key": "QUANT_FUNC", "label": "Binarization function", "default": "SmoothSign"},
            {"key": "RESIDUAL", "label": "Residual path", "default": "True"},
            {"key": "L2L_LOSS_SCALE", "label": "Distillation loss scale", "default": "10.0"},
        ],
    },
    {
        "id": "custom",
        "title": "Custom command",
        "description": "Run any local command (e.g. eval.py, GGUF conversion, your own fine-tune). The command runs in a shell, so only use commands you trust.",
        "requires_repo": False,
        "command": "",
        "fields": [
            {"key": "command", "label": "Command", "default": f'"{sys.executable}" -V'},
            {"key": "cwd", "label": "Working directory", "default": ""},
        ],
    },
]


@dataclass
class TrainJob:
    id: str
    name: str
    preset: str
    status: str
    command: str
    cwd: str
    env: dict[str, str] = field(default_factory=dict)
    created_at: str = field(default_factory=_now)
    started_at: str = ""
    finished_at: str = ""
    exit_code: int | None = None
    log_file: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        path = Path(self.log_file)
        data["log_size"] = path.stat().st_size if path.exists() else 0
        return data


class TrainingManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, TrainJob] = {}
        self._processes: dict[str, subprocess.Popen[str]] = {}
        self._load()

    # ------------------------------------------------------------------ store
    def _load(self) -> None:
        path = jobs_file()
        if not path.exists():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            for item in payload.get("jobs", []):
                job = TrainJob(**item)
                if job.status in {"queued", "running"}:
                    job.status = "interrupted"
                    job.error = "Launcher restarted while the job was running"
                self._jobs[job.id] = job
        except (OSError, ValueError, TypeError):
            pass

    def _save(self) -> None:
        payload = {"version": 1, "jobs": [asdict(j) for j in self._jobs.values()]}
        jobs_file().write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def presets(self) -> list[dict[str, Any]]:
        return PRESETS

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [j.to_dict() for j in sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)]

    def get(self, job_id: str) -> TrainJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    # ------------------------------------------------------------------- jobs
    def create(self, preset_id: str, config: dict[str, Any] | None = None, name: str = "") -> TrainJob:
        preset = next((p for p in PRESETS if p["id"] == preset_id), None)
        if not preset:
            raise ValueError(f"Unknown preset: {preset_id}")
        config = config or {}
        settings = load_settings()

        if preset_id == "custom":
            command = str(config.get("command") or "").strip()
            if not command:
                raise ValueError("A custom command is required")
            cwd = str(config.get("cwd") or "").strip() or str(training_dir())
            env: dict[str, str] = {}
        else:
            command = preset["command"]
            cwd = settings.littlebit_repo_dir or str(training_dir() / "LittleBit")
            self._ensure_repo(cwd)
            env = {}
            for field_def in preset["fields"]:
                key = field_def["key"]
                value = config.get(key, field_def["default"])
                if value is not None and str(value) != "":
                    env[key] = str(value)

        job_id = uuid.uuid4().hex[:10]
        log_file = str(logs_dir() / f"train-{job_id}.log")
        Path(log_file).touch()
        job = TrainJob(
            id=job_id,
            name=name or f"{preset['title'].split('·')[0].strip()} · {job_id}",
            preset=preset_id,
            status="queued",
            command=command,
            cwd=cwd,
            env=env,
            log_file=log_file,
        )
        with self._lock:
            self._jobs[job.id] = job
            self._save()

        thread = threading.Thread(target=self._run, args=(job.id,), name=f"train-{job_id}", daemon=True)
        thread.start()
        return job

    def _ensure_repo(self, cwd: str) -> None:
        path = Path(cwd).expanduser()
        if (path / "train.sh").is_file():
            return
        path.mkdir(parents=True, exist_ok=True)
        try:
            result = subprocess.run(
                ["git", "clone", "--depth", "1", LITTLEBIT_REPO, str(path)],
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("git is required to clone SamsungLabs/LittleBit (or set littlebit_repo_dir).") from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Timed out cloning the LittleBit repository.") from exc
        if result.returncode != 0:
            raise RuntimeError(f"git clone failed: {result.stderr.strip() or result.stdout.strip()}")

    def _run(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = "running"
            job.started_at = _now()
            self._save()

        env = os.environ.copy()
        env.update(job.env)
        env["PYTHONUNBUFFERED"] = "1"
        try:
            process = subprocess.Popen(
                job.command,
                shell=True,
                cwd=job.cwd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=(os.name == "posix"),
            )
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job.status = "failed"
                job.finished_at = _now()
                job.error = f"{type(exc).__name__}: {exc}"
                self._save()
            self._append(job, f"[launcher] Failed to start: {job.error}\n")
            return

        with self._lock:
            self._processes[job_id] = process

        try:
            assert process.stdout is not None
            for line in process.stdout:
                self._append(job, line)
            code = process.wait()
            with self._lock:
                job.exit_code = code
                job.status = "done" if code == 0 else "failed"
                if code != 0:
                    job.error = f"Process exited with code {code}"
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job.status = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
        finally:
            with self._lock:
                self._processes.pop(job_id, None)
                job.finished_at = _now()
                self._save()
            self._append(job, f"[launcher] Job finished with status: {job.status}\n")

    def _append(self, job: TrainJob, text: str) -> None:
        try:
            with Path(job.log_file).open("a", encoding="utf-8") as handle:
                handle.write(text)
        except OSError:
            pass

    def stop(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            process = self._processes.get(job_id)
            if not job or job.status not in {"queued", "running"}:
                return False
            job.status = "stopped"
            job.finished_at = _now()
            self._save()
        if process and process.poll() is None:
            try:
                if os.name == "posix":
                    os.killpg(os.getpgid(process.pid), signal.SIGTERM)
                else:
                    process.terminate()
                process.wait(timeout=10)
            except Exception:  # noqa: BLE001
                process.kill()
        self._append(job, "[launcher] Job stopped by user\n")
        return True

    def delete(self, job_id: str, *, remove_log: bool = True) -> bool:
        self.stop(job_id)
        with self._lock:
            job = self._jobs.pop(job_id, None)
            if not job:
                return False
            self._save()
        if remove_log:
            Path(job.log_file).unlink(missing_ok=True)
        return True

    # -------------------------------------------------------------------- logs
    def logs(self, job_id: str, offset: int = 0, limit: int = 500) -> dict[str, Any]:
        job = self.get(job_id)
        if not job:
            raise KeyError(job_id)
        path = Path(job.log_file)
        if not path.exists():
            return {"lines": [], "offset": offset, "status": job.status}
        with path.open("rb") as handle:
            handle.seek(offset)
            data = handle.read(256 * 1024)
            new_offset = handle.tell()
        lines = data.decode("utf-8", errors="replace").splitlines()
        if len(lines) > limit:
            lines = lines[-limit:]
        return {"lines": lines, "offset": new_offset, "status": job.status}

    def stream(self, job_id: str) -> Iterator[str]:
        """Sync SSE generator: new log lines, heartbeats, then a done event."""
        offset = 0
        idle = 0
        while True:
            job = self.get(job_id)
            if not job:
                yield 'data: {"error": "Job not found"}\n\n'
                return
            log = self.logs(job_id, offset, 500)
            offset = log["offset"]
            for line in log["lines"]:
                yield "data: " + json.dumps({"line": line}, ensure_ascii=False) + "\n\n"
            if job.status in {"done", "failed", "stopped", "interrupted"}:
                yield "data: " + json.dumps({"event": "finished", "status": job.status}) + "\n\n"
                return
            idle += 1
            if idle >= 4:
                yield ": ping\n\n"
                idle = 0
            time.sleep(0.5)
