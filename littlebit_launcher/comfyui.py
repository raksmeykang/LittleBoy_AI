"""ComfyUI model folders, discovery and API compatibility helpers.

This module never imports ComfyUI's Python code. It manages the files that a
ComfyUI install reads from ``models/`` and describes them through the same
HTTP shapes the ComfyUI frontend expects. Workflow execution is forwarded to a
running ComfyUI server by ``routers.comfy_compat``.
"""

from __future__ import annotations

import mimetypes
import os
from pathlib import Path
from typing import Any

import httpx

from .config import Settings, data_home, load_settings

# Folder names understood by ComfyUI's folder_paths.py. The launcher creates
# them under <data_home>/comfyui/models when no ComfyUI install is configured.
FOLDERS: list[str] = [
    "checkpoints",
    "configs",
    "loras",
    "vae",
    "text_encoders",
    "clip",
    "clip_vision",
    "diffusion_models",
    "unet",
    "style_models",
    "embeddings",
    "vae_approx",
    "controlnet",
    "t2i_adapter",
    "gligen",
    "upscale_models",
    "latent_upscale_models",
    "hypernetworks",
    "photomaker",
    "model_patches",
    "audio_encoders",
    "background_removal",
    "frame_interpolation",
    "geometry_estimation",
    "optical_flow",
    "detection",
]

# ComfyUI registers several loader names against one physical folder.
ALIASES: dict[str, list[str]] = {
    "text_encoders": ["text_encoders", "clip"],
    "diffusion_models": ["diffusion_models", "unet"],
    "controlnet": ["controlnet", "t2i_adapter"],
}

MODEL_EXTENSIONS = {".ckpt", ".pt", ".pt2", ".bin", ".pth", ".safetensors", ".pkl", ".sft", ".gguf", ".txt"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}

NODE_FOLDER: dict[str, str] = {
    "checkpoints": "CheckpointLoaderSimple",
    "loras": "LoraLoader",
    "vae": "VAELoader",
    "controlnet": "ControlNetLoader",
    "text_encoders": "CLIPLoader",
    "clip": "CLIPLoader",
    "diffusion_models": "UNETLoader",
    "unet": "UNETLoader",
    "upscale_models": "UpscaleModelLoader",
    "clip_vision": "CLIPVisionLoader",
    "style_models": "StyleModelLoader",
    "gligen": "GLIGENLoader",
    "hypernetworks": "HypernetworkLoader",
    "vae_approx": "VAELoader",
    "photomaker": "PhotoMakerLoader",
    "model_patches": "ModelPatchLoader",
}

INPUT_KEYS: dict[str, str] = {
    "CheckpointLoaderSimple": "ckpt_name",
    "LoraLoader": "lora_name",
    "VAELoader": "vae_name",
    "ControlNetLoader": "control_net_name",
    "CLIPLoader": "clip_name",
    "UNETLoader": "unet_name",
    "UpscaleModelLoader": "model_name",
    "CLIPVisionLoader": "clip_name",
    "StyleModelLoader": "style_name",
    "GLIGENLoader": "gligen_name",
    "HypernetworkLoader": "name",
    "PhotoMakerLoader": "photomaker_name",
    "ModelPatchLoader": "patch_name",
}


def _settings(settings: Settings | None) -> Settings:
    return settings or load_settings()


def comfy_home(settings: Settings | None = None) -> Path:
    settings = _settings(settings)
    raw = settings.comfyui_home.strip()
    return Path(raw).expanduser().resolve() if raw else (data_home() / "comfyui").resolve()


def models_root(settings: Settings | None = None) -> Path:
    settings = _settings(settings)
    raw = settings.comfyui_models_dir.strip()
    return Path(raw).expanduser().resolve() if raw else (comfy_home(settings) / "models").resolve()


def folder_dirs(settings: Settings | None = None, *, create: bool = False) -> dict[str, Path]:
    """Map known ComfyUI folder names to their primary directory."""
    root = models_root(settings)
    result: dict[str, Path] = {}
    for folder in FOLDERS:
        path = root / folder
        if create:
            path.mkdir(parents=True, exist_ok=True)
        result[folder] = path
    return result


def valid_folder(folder: str) -> bool:
    return folder.strip().lower() in FOLDERS


def _safe_parts(value: str) -> list[str]:
    parts: list[str] = []
    for raw in str(value).replace("\\", "/").split("/"):
        part = raw.strip()
        if part in {"", ".", ".."}:
            continue
        cleaned = "".join(c for c in part if c not in '\\/:*?"<>|')
        if cleaned:
            parts.append(cleaned)
    return parts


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


def _relative_files(root: Path, extensions: set[str] | None = None) -> list[Path]:
    try:
        if not root.is_dir():
            return []
    except OSError:
        return []
    allowed = extensions or MODEL_EXTENSIONS
    found: list[Path] = []
    # Mounted model libraries can contain stale network-drive handles. A single
    # unreadable file must not break the whole folder scan.
    for dirpath, _dirnames, filenames in os.walk(root, onerror=lambda _error: None):
        for filename in filenames:
            path = Path(dirpath) / filename
            if path.suffix.lower() not in allowed:
                continue
            if _safe_is_file(path):
                found.append(path)
    return found


def scan_folder(settings: Settings | None, folder: str) -> list[str]:
    """Return slash-separated names as ComfyUI's /models/{folder} expects."""
    if not valid_folder(folder):
        return []
    roots = folder_dirs(settings)
    names: set[str] = set()
    for alias in ALIASES.get(folder, [folder]):
        root = roots.get(alias)
        if not root:
            continue
        for path in _relative_files(root):
            names.add(path.relative_to(root).as_posix())
    return sorted(names)


def file_info(settings: Settings | None, folder: str, name: str) -> dict[str, Any]:
    """ComfyUI ``ModelFile`` shape, including the correct alias path index."""
    dirs = folder_dirs(settings)
    roots = [dirs[a] for a in ALIASES.get(folder, [folder]) if a in dirs]
    for index, root in enumerate(roots):
        candidate = root / name
        if _safe_is_file(candidate):
            return {"name": name, "pathIndex": index, "size": _safe_size(candidate)}
    return {"name": name, "pathIndex": 0, "size": 0}


def scan_all(settings: Settings | None = None) -> dict[str, list[str]]:
    return {folder: scan_folder(settings, folder) for folder in FOLDERS}


def library_files(settings: Settings | None = None) -> list[tuple[str, str, Path]]:
    """Return (folder, relative name, absolute path) for scanned media models."""
    dirs = folder_dirs(settings)
    seen: set[str] = set()
    result: list[tuple[str, str, Path]] = []
    for folder in FOLDERS:
        for alias in ALIASES.get(folder, [folder]):
            root = dirs.get(alias)
            if not root:
                continue
            for path in _relative_files(root):
                key = str(path)
                if key in seen:
                    continue
                seen.add(key)
                result.append((folder, path.relative_to(root).as_posix(), path))
    return sorted(result, key=lambda item: item[1])


def folder_info(settings: Settings | None = None) -> list[dict[str, Any]]:
    """Shape used by ComfyUI's experimental /api/experiment/models route."""
    dirs = folder_dirs(settings)
    result: list[dict[str, Any]] = []
    for folder, files in scan_all(settings).items():
        if folder in {"configs", "custom_nodes"}:
            continue
        paths = [str(dirs[a]) for a in ALIASES.get(folder, [folder]) if a in dirs]
        result.append({
            "name": folder,
            "folders": paths or [str(dirs[folder])],
            "extensions": sorted(MODEL_EXTENSIONS),
            "count": len(files),
        })
    return result


def model_files(settings: Settings | None = None) -> list[dict[str, Any]]:
    """Shape used by /api/experiment/models/{folder}."""
    result: list[dict[str, Any]] = []
    for folder, names in scan_all(settings).items():
        for name in names:
            result.append({**file_info(settings, folder, name), "folder": folder})
    return result


def embeddings(settings: Settings | None = None) -> list[str]:
    return [Path(name).stem for name in scan_folder(settings, "embeddings")]


def is_reachable(settings: Settings | None = None, timeout: float = 1.5) -> tuple[bool, str]:
    settings = _settings(settings)
    if not settings.comfyui_enabled:
        return False, "ComfyUI bridge disabled in settings"
    url = settings.comfyui_url.strip().rstrip("/")
    headers = _headers(settings)
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            response = client.get(f"{url}/system_stats", headers=headers)
            if response.status_code in {401, 403}:
                return False, "ComfyUI rejected the API key (401/403)"
            response.raise_for_status()
    except Exception as exc:  # noqa: BLE001 - ComfyUI is optional
        return False, f"ComfyUI not reachable at {url}: {type(exc).__name__}"
    return True, f"ComfyUI reachable at {url}"


def _headers(settings: Settings) -> dict[str, str]:
    key = settings.comfyui_api_key.strip()
    return {"Authorization": f"Bearer {key}"} if key else {}


def status(settings: Settings | None = None) -> dict[str, Any]:
    settings = _settings(settings)
    reachable, detail = is_reachable(settings)
    counts = {folder: len(files) for folder, files in scan_all(settings).items()}
    return {
        "enabled": settings.comfyui_enabled,
        "url": settings.comfyui_url,
        "home": str(comfy_home(settings)),
        "models_dir": str(models_root(settings)),
        "reachable": reachable,
        "detail": detail,
        "api_key_set": bool(settings.comfyui_api_key.strip()),
        "folder_counts": counts,
        "total_models": sum(counts.values()),
        "notes": notes(settings),
    }


def notes(settings: Settings | None = None) -> list[str]:
    settings = _settings(settings)
    return [
        f"Managed models are scanned from {models_root(settings)}.",
        f"Workflows and WebSocket events proxy to {settings.comfyui_url.rstrip('/')} when it is running.",
        "Set comfyui_home (or LITTLEBIT_COMFYUI_HOME) to a real ComfyUI install so it sees the same files.",
        "The fallback object_info describes installed loader models; execution still requires ComfyUI.",
        "Use the /comfy/ page for a small API-compatible frontend, or point a ComfyUI frontend at /comfy.",
    ]


def _node(
    *,
    inputs: dict[str, Any],
    outputs: list[str],
    output_node: bool = False,
    category: str = "LittleBoy AI",
    display_name: str = "",
) -> dict[str, Any]:
    node: dict[str, Any] = {
        "input": inputs,
        "output": outputs,
        "output_node": output_node,
        "category": category,
    }
    if display_name:
        node["display_name"] = display_name
    return node


def local_object_info(settings: Settings | None = None) -> dict[str, Any]:
    """Minimal ComfyUI node schema populated with locally scanned models."""
    settings = _settings(settings)
    scanned = scan_all(settings)
    info: dict[str, Any] = {}

    for folder, node_name in NODE_FOLDER.items():
        key = INPUT_KEYS[node_name]
        values = scanned.get(folder, [])
        if node_name in info:
            # e.g. text_encoders and clip both map to CLIPLoader
            existing = info[node_name]["input"]["required"].get(key, [])
            if existing and isinstance(existing[0], list):
                existing[0].extend(v for v in values if v not in existing[0])
            continue
        info[node_name] = _node(
            inputs={"required": {key: [values]}},
            outputs=["MODEL"],
            category="loaders",
            display_name=node_name,
        )

    info["CLIPTextEncode"] = _node(
        inputs={"required": {"text": ["STRING", {"multiline": True}], "clip": ["CLIP"]}},
        outputs=["CONDITIONING"],
        category="conditioning",
    )
    info["EmptyLatentImage"] = _node(
        inputs={"required": {
            "width": ["INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}],
            "height": ["INT", {"default": 1024, "min": 64, "max": 8192, "step": 8}],
            "batch_size": ["INT", {"default": 1, "min": 1, "max": 64}],
        }},
        outputs=["LATENT"],
        category="latent",
    )
    info["KSampler"] = _node(
        inputs={"required": {
            "model": ["MODEL"], "seed": ["INT", {"default": 0}], "steps": ["INT", {"default": 20}],
            "cfg": ["FLOAT", {"default": 7.0}], "sampler_name": ["SAMPLERS"],
            "scheduler": ["SCHEDULERS"], "positive": ["CONDITIONING"], "negative": ["CONDITIONING"],
            "latent_image": ["LATENT"], "denoise": ["FLOAT", {"default": 1.0}],
        }},
        outputs=["LATENT"],
        category="sampling",
    )
    info["VAEDecode"] = _node(
        inputs={"required": {"samples": ["LATENT"], "vae": ["VAE"]}},
        outputs=["IMAGE"],
        category="latent",
    )
    info["SaveImage"] = _node(
        inputs={"required": {"images": ["IMAGE"], "filename_prefix": ["STRING", {"default": "LittleBoyAI"}]}},
        outputs=[],
        output_node=True,
        category="image",
    )
    return info


def resolve_media(settings: Settings | None, filename: str, subfolder: str = "", kind: str = "output") -> Path | None:
    """Resolve a /view request to a file inside ComfyUI's output/input/temp tree."""
    settings = _settings(settings)
    kind = kind if kind in {"output", "input", "temp"} else "output"
    try:
        root = (comfy_home(settings) / kind).resolve()
        candidate = (root / Path(*_safe_parts(subfolder)) / Path(*_safe_parts(filename))).resolve()
        candidate.relative_to(root)
    except (OSError, ValueError):
        return None
    return candidate if _safe_is_file(candidate) else None


def media_type(path: Path) -> str:
    return mimetypes.guess_type(str(path))[0] or "application/octet-stream"


def output_images(settings: Settings | None = None) -> list[dict[str, Any]]:
    settings = _settings(settings)
    root = comfy_home(settings) / "output"
    result: list[dict[str, Any]] = []
    for path in _relative_files(root, IMAGE_EXTENSIONS):
        result.append({
            "name": path.name,
            "subfolder": path.parent.relative_to(root).as_posix() if path.parent != root else "",
            "type": "output",
            "size": _safe_size(path),
        })
    return sorted(result, key=lambda item: item["name"], reverse=True)[:100]
