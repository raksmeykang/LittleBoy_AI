"""Local model registry and resumable Hugging Face downloads."""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx

from .catalog import CATALOG, hf_files
from .comfyui import FOLDERS as COMFY_FOLDERS, folder_dirs as comfy_folder_dirs
from .config import models_dir, registry_file

CHUNK_SIZE = 1024 * 1024
HF_HOST = "https://huggingface.co"
SCAN_EXTENSIONS = {
    ".gguf", ".ggml", ".safetensors", ".bin", ".pt", ".pth", ".sft", ".strata",
    ".onnx", ".mlx", ".npz", ".ckpt",
}
REPO_SKIP_PREFIXES = ("logs/", "evaluation/", "experiments/", "tests/", "assets/")


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _safe_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _safe_resolve(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:
        return path.absolute()


def _expand_repo_files(repo_id: str, primary: str = "") -> list[str]:
    """Expand "@repo" to the model/config/tokenizer files in an HF repository."""
    files: list[str] = []
    for item in hf_files(repo_id):
        name = str(item.get("name") or "").strip()
        if not name or name.lower().startswith(REPO_SKIP_PREFIXES):
            continue
        if name not in files:
            files.append(name)
    if primary and primary not in files:
        files.insert(0, primary)
    if not files:
        raise ValueError(f"No downloadable model files found in {repo_id}")
    return files


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _slug(value: str) -> str:
    chars = [c.lower() if c.isalnum() else "-" for c in value]
    return "".join(chars).strip("-")[:48] or "model"


def _safe_relpath(value: str) -> Path:
    """Keep downloads inside models/ while preserving safe shard subfolders."""
    parts: list[str] = []
    for raw in str(value).replace("\\", "/").split("/"):
        part = raw.strip()
        if part in {"", ".", ".."}:
            continue
        cleaned = "".join(c for c in part if c not in '\\/:*?"<>|')
        if cleaned:
            parts.append(cleaned)
    if not parts:
        return Path("model.gguf")
    return Path(*parts)


def _guess_format(filename: str, explicit: str = "") -> str:
    if explicit:
        return explicit.lower()
    lower = filename.lower()
    if lower.endswith(".gguf") or lower.endswith(".ggml"):
        return "gguf"
    if lower.endswith(".safetensors") or lower.endswith(".bin"):
        return "safetensors"
    if lower.endswith(".strata"):
        return "strata"
    if lower.endswith((".mlx", ".npz")) or "mlx" in lower:
        return "mlx"
    if lower.endswith(".pt") or lower.endswith(".pth") or lower.endswith(".ckpt"):
        return "mlx"
    return "unknown"


def _guess_engine(fmt: str, explicit: str = "") -> str:
    if explicit:
        return explicit
    return {
        "gguf": "llama_cpp",
        "mlx": "mlx",
        "safetensors": "custom",
        "strata": "strata",
        "comfyui": "comfyui",
    }.get(fmt, "auto")


SCAN_SKIP_DIRS = {".git", ".stfolder", "__pycache__", "blobs"}
MMPROJ_RE = re.compile(r"(?:^|[._-])mmproj(?:[._-]|$)", re.IGNORECASE)
SHARD_RE = re.compile(
    r"^(?P<base>.+?)[.-](?P<index>\d{4,}(?:-of-\d{4,})?)$",
    re.IGNORECASE,
)
GENERIC_STEMS = {"model", "models", "pytorch_model", "consolidated", "weights", "checkpoint", "pack"}


def _scan_generated_name(name: str) -> bool:
    low = name.strip().lower()
    return (
        low in GENERIC_STEMS
        or bool(SHARD_RE.match(name))
        or bool(re.match(r"^(model|pytorch_model|consolidated)[._-]", low))
    )


def _scan_display_name(base: str, folder: str) -> str:
    """Pick a human name, preferring the folder when the file stem is generic."""
    folder = folder.strip() or "model"
    if folder.startswith("models--"):
        folder = folder.split("--")[-1] or folder
    cleaned = base.strip(" ._-")
    if not cleaned or _scan_generated_name(cleaned):
        return folder
    return cleaned


def _scan_comfy_folder(relative: str) -> str:
    """Detect ComfyUI media folders so image models never land in LLM categories."""
    for part in reversed([part.lower() for part in Path(relative).parts if part not in ("", ".")]):
        if part in COMFY_FOLDERS:
            return part
    return ""


def _scan_tags(relative: str, filename: str, fmt: str) -> list[str]:
    """Infer the model family from the library path so category pages stay exclusive."""
    text = f"{relative} {filename}".lower()
    tags: list[str] = []
    if "littlebit" in text or "sub-1-bit" in text:
        tags.append("littlebit")
    if fmt == "strata" or "strata" in text:
        tags.append("strata")
    if fmt == "mlx" or "mlx" in text:
        tags.append("mlx")
    return tags


def _scan_groups(
    directory: Path, filenames: list[str], root: Path,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Group shards, split parts and projectors into one runnable model per real model."""
    groups: dict[tuple[str, str], tuple[str, list[Path]]] = {}
    consumed: set[str] = set()
    for filename in filenames:
        candidate = directory / filename
        if candidate.suffix.lower() not in SCAN_EXTENSIONS:
            continue
        if filename.endswith(".part") or filename.startswith("."):
            continue
        if not _safe_is_file(candidate):
            continue
        consumed.add(str(_safe_resolve(candidate)))
        if MMPROJ_RE.search(candidate.stem):
            # Projector files are companions, not independently runnable models.
            continue
        match = SHARD_RE.match(candidate.stem)
        display = match.group("base") if match else candidate.stem
        key = (display.lower(), candidate.suffix.lower())
        base, parts = groups.setdefault(key, (display, []))
        parts.append(candidate)

    try:
        relative = str(directory.relative_to(root))
    except ValueError:
        relative = str(directory)
    if relative == ".":
        relative = ""

    result: list[dict[str, Any]] = []
    for display, parts in groups.values():
        parts.sort(key=lambda item: item.name.lower())
        primary = parts[0]
        fmt = _guess_format(primary.name)
        name = _scan_display_name(display, directory.name)
        tags = _scan_tags(relative, primary.name, fmt)
        comfy_folder = _scan_comfy_folder(relative)
        if comfy_folder:
            fmt, tags = "comfyui", ["comfyui"]
        elif "strata" in tags and fmt != "strata":
            fmt = "strata"
        elif "mlx" in tags and fmt == "safetensors":
            fmt = "mlx"
        result.append(
            {
                "path": primary,
                "name": name,
                "fmt": fmt,
                "engine": _guess_engine(fmt),
                "tags": tags,
                "comfy_folder": comfy_folder,
                "companions": [str(_safe_resolve(part)) for part in parts[1:]],
            }
        )
    return result, consumed


def _unique_destination(root: Path, filename: str) -> Path:
    """Return a non-colliding path inside ``root`` for ``filename``."""
    rel = _safe_relpath(filename)
    destination = root / rel
    counter = 1
    while destination.exists():
        destination = destination.with_name(f"{destination.stem}-{counter}{destination.suffix}")
        counter += 1
    return destination


@dataclass
class InstalledModel:
    id: str
    name: str
    path: str
    fmt: str
    engine: str
    repo_id: str = ""
    filename: str = ""
    source: str = "imported"
    notes: str = ""
    tags: list[str] = field(default_factory=list)
    ollama_name: str = ""
    comfy_folder: str = ""
    files: list[str] = field(default_factory=list)  # companion files for repo downloads
    added_at: str = field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        path = Path(self.path)
        exists = _safe_is_file(path)
        paths = [path, *[Path(item) for item in (self.files or [])]]
        seen: set[str] = set()
        size = 0
        for candidate in paths:
            try:
                key = str(_safe_resolve(candidate))
            except Exception:
                key = str(candidate)
            if key in seen:
                continue
            seen.add(key)
            if _safe_is_file(candidate):
                size += _safe_size(candidate)
        managed_roots = [models_dir(), *comfy_folder_dirs().values()]
        data.update(
            {
                "exists": exists,
                "size_bytes": size,
                "size_gb": round(size / (1024**3), 3),
                "managed": any(
                    str(_safe_resolve(path.parent)) == str(_safe_resolve(root))
                    for root in managed_roots
                ),
            }
        )
        return data


class ModelManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._models: dict[str, InstalledModel] = {}
        self._jobs: dict[str, dict[str, Any]] = {}
        self._load()
        self._reconcile()

    # ---------------------------------------------------------------- registry
    def _load(self) -> None:
        path = registry_file()
        if not path.exists():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            for item in payload.get("models", []):
                model = InstalledModel(**item)
                self._models[model.id] = model
        except (OSError, ValueError, TypeError):
            pass

    def _save(self) -> None:
        payload = {"version": 1, "models": [asdict(m) for m in self._models.values()]}
        registry_file().write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def _reconcile(self) -> None:
        """Drop stale entries and old README placeholders from repo-style models."""
        repo_primary = {
            item.repo_id: item.filename
            for item in CATALOG
            if item.files and item.filename and item.filename != "README.md"
        }
        with self._lock:
            stale = [
                mid for mid, model in self._models.items()
                if not _safe_is_file(Path(model.path))
            ]
            placeholders = [
                mid for mid, model in self._models.items()
                if model.source == "downloaded"
                and model.filename == "README.md"
                and repo_primary.get(model.repo_id)
            ]
            for mid in stale + placeholders:
                model = self._models.pop(mid, None)
                if mid in placeholders and model is not None:
                    path = Path(model.path)
                    if _safe_is_file(path) and _safe_size(path) < 1024 * 1024:
                        try:
                            path.unlink(missing_ok=True)
                        except OSError:
                            pass
            if stale or placeholders:
                self._save()

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [m.to_dict() for m in sorted(self._models.values(), key=lambda x: x.added_at, reverse=True)]

    def get(self, model_id: str) -> InstalledModel | None:
        with self._lock:
            return self._models.get(model_id)

    def resolve(self, model_id: str) -> Path | None:
        model = self.get(model_id)
        if not model:
            return None
        path = Path(model.path)
        return path if _safe_is_file(path) else None

    def find(self, repo_id: str, filename: str) -> InstalledModel | None:
        with self._lock:
            return next(
                (m for m in self._models.values() if m.repo_id == repo_id and m.filename == filename),
                None,
            )

    def find_path(self, path: Path | str) -> InstalledModel | None:
        wanted = str(_safe_resolve(Path(path)))
        with self._lock:
            return next((m for m in self._models.values() if m.path == wanted), None)

    def scan_library(self, path: str = "", settings: Any | None = None) -> dict[str, Any]:
        """Recursively register models, grouping shards and tagging their category."""
        try:
            root_path = Path(path).expanduser() if path.strip() else models_dir(settings)
            root = _safe_resolve(root_path)
            is_dir = root.is_dir()
        except OSError:
            root = Path(path).expanduser() if path.strip() else models_dir(settings)
            is_dir = False
        if not is_dir:
            raise FileNotFoundError(f"Model directory not found: {root}")
        groups: list[dict[str, Any]] = []
        consumed: set[str] = set()
        for dirpath, dirnames, filenames in os.walk(root, onerror=lambda _error: None):
            dirnames[:] = [name for name in dirnames if name not in SCAN_SKIP_DIRS]
            found, used = _scan_groups(Path(dirpath), filenames, root)
            groups.extend(found)
            consumed.update(used)

        added: list[dict[str, Any]] = []
        primary_paths: set[str] = set()
        for group in groups:
            primary = group["path"]
            key = str(_safe_resolve(primary))
            if key in primary_paths:
                continue
            primary_paths.add(key)
            existing = self.find_path(primary)
            if existing:
                if existing.source == "scanned":
                    changes: dict[str, Any] = {}
                    if sorted(existing.tags) != sorted(group["tags"]):
                        changes["tags"] = group["tags"]
                    if existing.fmt != group["fmt"]:
                        changes["fmt"] = group["fmt"]
                    if existing.engine != group["engine"]:
                        changes["engine"] = group["engine"]
                    if existing.comfy_folder != group["comfy_folder"]:
                        changes["comfy_folder"] = group["comfy_folder"]
                    if existing.name != group["name"] and _scan_generated_name(existing.name):
                        changes["name"] = group["name"]
                    if sorted(existing.files) != sorted(group["companions"]):
                        changes["files"] = group["companions"]
                    if changes:
                        self.update(existing.id, **changes)
                continue
            model = self.register(
                primary,
                name=group["name"],
                fmt=group["fmt"],
                engine=group["engine"],
                tags=group["tags"],
                source="scanned",
                notes=f"Scanned from {root}",
                comfy_folder=group["comfy_folder"],
                files=group["companions"],
            )
            added.append(model.to_dict())

        # Drop scan-only entries for shards that are now folded into a grouped model.
        removed = 0
        with self._lock:
            stale = [
                model
                for model in self._models.values()
                if model.source == "scanned"
                and model.path in consumed
                and model.path not in primary_paths
            ]
        for model in stale:
            if self.delete(model.id, remove_file=False):
                removed += 1
        return {
            "root": str(root),
            "found": len(added),
            "removed": removed,
            "models": added,
        }

    def register(
        self,
        path: Path,
        *,
        name: str | None = None,
        fmt: str | None = None,
        engine: str | None = None,
        repo_id: str = "",
        filename: str = "",
        source: str = "imported",
        notes: str = "",
        tags: list[str] | None = None,
        ollama_name: str = "",
        comfy_folder: str = "",
        files: list[str] | None = None,
    ) -> InstalledModel:
        resolved = _safe_resolve(path)
        if not _safe_is_file(resolved):
            raise FileNotFoundError(f"Model file not found: {resolved}")
        # Anything aimed at a ComfyUI folder is an image model unless the caller
        # explicitly says otherwise; never let it fall through to a chat engine.
        fmt_hint = (fmt or "").strip() or ("comfyui" if comfy_folder else "")
        engine_hint = (engine or "").strip() or ("comfyui" if comfy_folder else "")
        fmt = _guess_format(resolved.name, fmt_hint)
        model = InstalledModel(
            id=f"{_slug(name or resolved.stem)}-{uuid.uuid4().hex[:6]}",
            name=name or resolved.stem,
            path=str(resolved),
            fmt=fmt,
            engine=_guess_engine(fmt, engine_hint),
            repo_id=repo_id,
            filename=filename,
            source=source,
            notes=notes,
            tags=tags or [],
            ollama_name=ollama_name or resolved.stem,
            comfy_folder=comfy_folder,
            files=files or [],
        )
        with self._lock:
            self._models[model.id] = model
            self._save()
        return model

    def import_path(
        self,
        raw_path: str,
        *,
        name: str | None = None,
        fmt: str | None = None,
        engine: str | None = None,
        ollama_name: str = "",
        comfy_folder: str = "",
        copy_to_comfy: bool = False,
    ) -> InstalledModel:
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = _safe_resolve(Path.cwd() / path)
        if not _safe_is_file(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        if comfy_folder:
            folders = comfy_folder_dirs(create=True)
            if comfy_folder not in folders:
                raise ValueError(f"Unknown ComfyUI folder: {comfy_folder}")
            destination = _unique_destination(folders[comfy_folder], path.name)
            if copy_to_comfy and _safe_resolve(path) != _safe_resolve(destination):
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
                path = destination
        return self.register(
            path,
            name=name,
            fmt=fmt,
            engine=engine,
            ollama_name=ollama_name,
            comfy_folder=comfy_folder,
            source="imported",
        )

    def update(self, model_id: str, **changes: Any) -> InstalledModel:
        allowed = {"name", "notes", "tags", "ollama_name", "engine", "fmt", "comfy_folder", "files"}
        with self._lock:
            model = self._models.get(model_id)
            if not model:
                raise KeyError(model_id)
            for key, value in changes.items():
                if key in allowed and value is not None:
                    setattr(model, key, value)
            self._save()
            return model

    def delete(self, model_id: str, *, remove_file: bool | None = None) -> bool:
        with self._lock:
            model = self._models.get(model_id)
            if not model:
                return False
            path = Path(model.path)
            companions = [Path(item) for item in model.files]
            should_remove = model.source == "downloaded" if remove_file is None else remove_file
            del self._models[model_id]
            self._save()
        if should_remove:
            for target in [path, *companions]:
                try:
                    if _safe_is_file(target):
                        target.unlink(missing_ok=True)
                    target.with_suffix(target.suffix + ".part").unlink(missing_ok=True)
                except OSError:
                    continue
            parent = path.parent
            try:
                if (
                    _safe_resolve(parent.parent) == _safe_resolve(models_dir())
                    and parent.is_dir()
                    and not any(parent.iterdir())
                ):
                    parent.rmdir()
            except OSError:
                pass
        return True

    # ---------------------------------------------------------------- downloads
    def jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {k: v for k, v in job.items() if k != "cancel"}
                for job in sorted(self._jobs.values(), key=lambda j: j["created_at"], reverse=True)
            ]

    def job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return {k: v for k, v in job.items() if k != "cancel"} if job else None

    def cancel_download(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job["status"] not in {"queued", "downloading"}:
                return False
            job["cancel"].set()
            job["message"] = "Cancelling…"
            return True

    def download(
        self,
        repo_id: str,
        filename: str,
        *,
        files: list[str] | None = None,
        name: str | None = None,
        fmt: str | None = None,
        engine: str | None = None,
        ollama_name: str = "",
        comfy_folder: str = "",
    ) -> str:
        repo_id = repo_id.strip().strip("/")
        primary = str(_safe_relpath(filename)) if filename else ""
        if "/" not in repo_id:
            raise ValueError("repo_id must be 'owner/model'")

        raw_files = [str(item).strip() for item in (files or []) if str(item).strip()]
        if "@repo" in raw_files:
            raw_files = [item for item in raw_files if item != "@repo"]
            raw_files.extend(_expand_repo_files(repo_id, primary))
        if not raw_files:
            if not primary:
                raise ValueError("filename or files are required")
            raw_files = [primary]
        normalized: list[str] = []
        for raw in raw_files:
            rel = str(_safe_relpath(raw))
            if rel not in normalized:
                normalized.append(rel)
        raw_files = normalized
        if primary:
            raw_files = [primary] + [item for item in raw_files if item != primary]

        if comfy_folder:
            folders = comfy_folder_dirs(create=True)
            if comfy_folder not in folders:
                raise ValueError(f"Unknown ComfyUI folder: {comfy_folder}")
            if not (fmt or "").strip():
                fmt = "comfyui"
            if not (engine or "").strip():
                engine = "comfyui"
        existing = self.find(repo_id, primary or raw_files[0])
        if existing:
            raise ValueError(f"Already installed: {existing.name}")

        job_id = uuid.uuid4().hex[:10]
        with self._lock:
            self._jobs[job_id] = {
                "id": job_id,
                "repo_id": repo_id,
                "filename": primary or raw_files[0],
                "files": raw_files,
                "name": name or Path(primary or raw_files[0]).stem,
                "status": "queued",
                "bytes": 0,
                "total": 0,
                "percent": 0.0,
                "speed": 0.0,
                "message": "Queued",
                "error": "",
                "created_at": _now(),
                "comfy_folder": comfy_folder,
                "cancel": threading.Event(),
            }

        catalog_match = next(
            (
                item for item in CATALOG
                if item.repo_id == repo_id and item.filename == (primary or raw_files[0])
            ),
            None,
        )
        thread = threading.Thread(
            target=self._download_worker,
            args=(job_id, catalog_match, fmt, engine, ollama_name, comfy_folder),
            name=f"download-{job_id}",
            daemon=True,
        )
        thread.start()
        return job_id

    @staticmethod
    def _remote_size(client: httpx.Client, url: str) -> int:
        # Legacy helper kept for compatibility; downloads no longer preflight HEAD.
        try:
            response = client.head(url)
            response.raise_for_status()
            value = response.headers.get("content-length")
            return int(value) if value and value.isdigit() else 0
        except Exception:  # noqa: BLE001 - progress total is optional
            return 0

    def _download_worker(
        self,
        job_id: str,
        catalog_match: Any,
        fmt: str | None,
        engine: str | None,
        ollama_name: str,
        comfy_folder: str = "",
    ) -> None:
        def patch(**changes: Any) -> None:
            with self._lock:
                self._jobs[job_id].update(changes)

        with self._lock:
            job = self._jobs[job_id]
            repo_id = job["repo_id"]
            filename = job["filename"]
            files = list(job.get("files") or [filename])
            display_name = job["name"]
            comfy_folder = job.get("comfy_folder", "")
            cancel: threading.Event = job["cancel"]

        def remote_url(name: str) -> str:
            return f"{HF_HOST}/{repo_id}/resolve/main/{name}?download=true"

        root = comfy_folder_dirs(create=True).get(comfy_folder, models_dir()) if comfy_folder else models_dir()
        multi = len(files) > 1
        target_root = root / _slug(repo_id) if multi else root
        target_root.mkdir(parents=True, exist_ok=True)

        patch(status="downloading", message="Connecting…", bytes=0, total=0, percent=0.0)
        try:
            with httpx.Client(timeout=httpx.Timeout(30.0, read=300.0), follow_redirects=True) as client:
                completed_expected = 0
                destinations: list[Path] = []

                for index, name in enumerate(files, 1):
                    if cancel.is_set():
                        patch(status="cancelled", message="Cancelled", percent=0.0)
                        return

                    destination = target_root / _safe_relpath(name) if multi else _unique_destination(root, name)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    partial = destination.with_suffix(destination.suffix + ".part")
                    resumed = partial.stat().st_size if partial.exists() else 0
                    label = f"{display_name} ({index}/{len(files)})" if multi else display_name
                    url = remote_url(name)
                    patch(message=f"Connecting {label}", status="downloading")

                    headers = {"Range": f"bytes={resumed}-"} if resumed else {}
                    with client.stream("GET", url, headers=headers) as response:
                        if response.status_code == 416:
                            partial.unlink(missing_ok=True)
                            resumed = 0
                            with client.stream("GET", url) as retry:
                                retry.raise_for_status()
                                self._consume(
                                    retry, partial, 0, job_id, cancel, patch, label,
                                    base_bytes=completed_expected, base_total=0,
                                )
                        else:
                            response.raise_for_status()
                            start = resumed if response.status_code == 206 else 0
                            if start == 0 and partial.exists():
                                partial.unlink(missing_ok=True)
                            self._consume(
                                response, partial, start, job_id, cancel, patch, label,
                                base_bytes=completed_expected, base_total=0,
                            )

                    if cancel.is_set():
                        patch(status="cancelled", message="Cancelled", percent=0.0)
                        return

                    os.replace(partial, destination)
                    destinations.append(destination)
                    completed_expected += destination.stat().st_size
                    patch(bytes=completed_expected, total=completed_expected)

            primary_path = destinations[0]
            actual_total = sum(path.stat().st_size for path in destinations)
            model = self.register(
                primary_path,
                name=display_name,
                fmt=fmt or (catalog_match.fmt if catalog_match else None),
                engine=engine or (catalog_match.engine if catalog_match else None),
                repo_id=repo_id,
                filename=filename,
                source="downloaded",
                tags=catalog_match.tags if catalog_match else [],
                ollama_name=ollama_name or Path(filename).stem,
                comfy_folder=comfy_folder,
                files=[str(path) for path in destinations] if multi else [],
                notes=f"Downloaded {len(files)} files from {repo_id}" if multi else "",
            )
            patch(
                status="done",
                message=f"Installed as {model.name}",
                bytes=actual_total,
                total=actual_total,
                percent=100.0,
                speed=0.0,
                model_id=model.id,
            )
        except Exception as exc:  # noqa: BLE001 - reported to the UI
            if cancel.is_set():
                patch(status="cancelled", message="Cancelled", percent=0.0)
            else:
                patch(status="failed", message="Download failed", error=f"{type(exc).__name__}: {exc}")

    def _consume(
        self,
        response: httpx.Response,
        partial: Path,
        start_bytes: int,
        job_id: str,
        cancel: threading.Event,
        patch: Callable[..., None],
        display_name: str,
        *,
        base_bytes: int = 0,
        base_total: int = 0,
    ) -> None:
        total_header = response.headers.get("content-length")
        file_size = int(total_header) if total_header and total_header.isdigit() else 0
        total = base_total + start_bytes + file_size
        file_written = start_bytes
        written = base_bytes + start_bytes
        last_bytes, last_time, last_ui = written, time.monotonic(), 0.0
        mode = "ab" if start_bytes else "wb"
        with partial.open(mode) as handle:
            for chunk in response.iter_bytes(CHUNK_SIZE):
                if cancel.is_set():
                    return
                handle.write(chunk)
                file_written += len(chunk)
                written = base_bytes + file_written
                now = time.monotonic()
                if (now - last_ui) < 0.25 and (not file_size or file_written < file_size):
                    continue
                elapsed = max(now - last_time, 0.001)
                speed = max(written - last_bytes, 0) / elapsed
                last_bytes, last_time, last_ui = written, now, now
                patch(
                    bytes=written,
                    total=total,
                    percent=round((written / total) * 100, 1) if total else 0.0,
                    speed=round(speed / (1024**2), 2),
                    message=f"Downloading {display_name}",
                    status="downloading",
                )
                if file_size and file_written >= file_size:
                    break
            handle.flush()
            os.fsync(handle.fileno())
        if file_size and file_written < start_bytes + file_size:
            raise RuntimeError(
                f"Download interrupted for {display_name}: got {file_written - start_bytes} of {file_size} bytes"
            )
        # Final progress update even if throttled above.
        patch(
            bytes=written,
            total=total,
            percent=round((written / total) * 100, 1) if total else 0.0,
            message=f"Downloading {display_name}",
            status="downloading",
        )
