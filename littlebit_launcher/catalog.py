"""Curated model catalog plus Hugging Face discovery helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

HF_API = "https://huggingface.co/api"


@dataclass
class CatalogItem:
    id: str
    name: str
    repo_id: str
    filename: str
    fmt: str  # gguf | mlx | safetensors | strata | comfyui
    engine: str  # preferred engine hint
    bits: str
    size_gb: float
    description: str
    tags: list[str]
    license: str = ""
    comfy_folder: str = ""  # checkpoints | loras | vae | controlnet | clip | …
    # Repo-style models need more than one file. "@repo" expands to the HF
    # repository's model/config/tokenizer files at download time.
    files: list[str] = field(default_factory=list)

    def to_dict(self, *, installed: bool = False, selected: bool = False) -> dict[str, Any]:
        data = asdict(self)
        data["installed"] = installed
        data["selected"] = selected
        data["url"] = f"https://huggingface.co/{self.repo_id}"
        return data


CATALOG: list[CatalogItem] = [
    CatalogItem(
        id="littlebit-qwen3-4b-q4km",
        name="LittleBit Qwen3 4B · Q4_K_M (GGUF)",
        repo_id="LittleBitLLM/littlebit-qwen3-4b-gguf",
        filename="littlebit-qwen3-4b-Q4_K_M.gguf",
        fmt="gguf",
        engine="llama_cpp",
        bits="4.5",
        size_gb=2.5,
        description="The first LittleBit release — standard 4-bit Qwen3-4B. Best starting point for local chat on CPU or GPU.",
        tags=["littlebit", "qwen3", "gguf", "recommended"],
        license="apache-2.0",
    ),
    CatalogItem(
        id="littlebit-qwen3-4b-q5km",
        name="LittleBit Qwen3 4B · Q5_K_M (GGUF)",
        repo_id="LittleBitLLM/littlebit-qwen3-4b-gguf",
        filename="littlebit-qwen3-4b-Q5_K_M.gguf",
        fmt="gguf",
        engine="llama_cpp",
        bits="5.5",
        size_gb=3.1,
        description="Slightly higher quality 4B build for machines with more RAM.",
        tags=["littlebit", "qwen3", "gguf"],
        license="apache-2.0",
    ),
    CatalogItem(
        id="littlebit-qwen3-4b-q8",
        name="LittleBit Qwen3 4B · Q8_0 (GGUF)",
        repo_id="LittleBitLLM/littlebit-qwen3-4b-gguf",
        filename="littlebit-qwen3-4b-Q8_0.gguf",
        fmt="gguf",
        engine="llama_cpp",
        bits="8.0",
        size_gb=4.3,
        description="Near-BF16 quality GGUF build. Needs more memory but keeps reasoning intact.",
        tags=["littlebit", "qwen3", "gguf"],
        license="apache-2.0",
    ),
    CatalogItem(
        id="littlebit-qwen3-4b-mlx",
        name="LittleBit Qwen3 4B · MLX 4-bit",
        repo_id="LittleBitLLM/littlebit-qwen3-4b-mlx-4bit",
        filename="model.safetensors",
        files=["@repo"],
        fmt="mlx",
        engine="mlx",
        bits="4.5",
        size_gb=2.1,
        description="Apple Silicon native build (~74 tok/s on M1 Max). Downloads the full model folder so mlx-lm can load it offline.",
        tags=["littlebit", "qwen3", "mlx", "mac"],
        license="apache-2.0",
    ),
    CatalogItem(
        id="littlebit-qwen3-8b-055",
        name="LittleBit Qwen3 8B · 0.55 bpw (experimental)",
        repo_id="LittleBitLLM/littlebit-qwen3-8b-0.55bpw",
        filename="model.safetensors",
        files=[
            "README.md",
            "config.json",
            "generation_config.json",
            "littlebit_config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "merges.txt",
            "vocab.json",
        ],
        fmt="safetensors",
        engine="demo",
        bits="0.55",
        size_gb=3.0,
        description="Sub-1-bit research checkpoint via latent factorization. Downloads the ~3 GB weight plus configs/tokenizer; needs the LittleBit custom loader. Reasoning is not recovered yet. Non-commercial license.",
        tags=["littlebit", "sub-1-bit", "research", "custom-loader"],
        license="cc-by-nc-4.0",
    ),
    CatalogItem(
        id="haverbex-qwen38-27b-01bpw",
        name="Qwen3.8-27B LittleBit · 0.1 bpw (Haverbex)",
        repo_id="Haverbex/Qwen3.8-27B-LittleBit-0.1bit",
        filename="model-00000.safetensors",
        files=["@repo"],
        fmt="safetensors",
        engine="demo",
        bits="0.1",
        size_gb=21.6,
        description=(
            "Experimental Haverbex conversion: 0.1 target bits for the 192 decoder MLP "
            "projections, other weights BF16; stored weights ~21.6 GB. No QAT or recovery "
            "training and the published benchmarks do not preserve the original task "
            "performance. Download fetches all shards, configs and tokenizer files; the "
            "repository's bundled custom loader is still required."
        ),
        tags=["littlebit", "haverbex", "qwen3.8", "27b", "sub-1-bit", "custom-loader", "experimental"],
        license="source-apache-2-0 + littlebit-cc-by-nc-4-0",
    ),
    CatalogItem(
        id="haverbex-qwen38-27b-055bpw",
        name="Qwen3.8-27B LittleBit · 0.55 bpw (Haverbex)",
        repo_id="Haverbex/Qwen3.8-27B-LittleBit-0.55bit",
        filename="model-00000.safetensors",
        files=["@repo"],
        fmt="safetensors",
        engine="demo",
        bits="0.55",
        size_gb=22.5,
        description=(
            "Experimental Haverbex conversion: 0.55 target bits for the 192 decoder MLP "
            "projections, other weights BF16; stored weights ~22.5 GB. No QAT or recovery "
            "training and the published benchmarks do not preserve the original task "
            "performance. Download fetches all shards, configs and tokenizer files; the "
            "repository's bundled custom loader is still required."
        ),
        tags=["littlebit", "haverbex", "qwen3.8", "27b", "sub-1-bit", "custom-loader", "experimental"],
        license="source-apache-2-0 + littlebit-cc-by-nc-4-0",
    ),
    CatalogItem(
        id="strata-inkling-2-mini-sq10",
        name="Inkling 2 Mini · SQ-10 (.strata)",
        repo_id="strata-engine/Inkling-2-Mini-Strata",
        filename="Inkling-2-Mini-SQ-10.strata",
        fmt="strata",
        engine="strata",
        bits="SQ-10",
        size_gb=10.47,
        description="Official Strata pack for ~12 GB cards. Multimodal, very long context; served by a running Strata engine, not by llama.cpp.",
        tags=["strata", "inkling2", "recommended"],
        license="apache-2.0",
    ),
    CatalogItem(
        id="strata-inkling-2-mini-sq15",
        name="Inkling 2 Mini · SQ-15 (.strata)",
        repo_id="strata-engine/Inkling-2-Mini-Strata",
        filename="Inkling-2-Mini-SQ-15.strata",
        fmt="strata",
        engine="strata",
        bits="SQ-15",
        size_gb=14.35,
        description="Official Strata pack for ~16 GB cards. Requires the Strata server; the launcher downloads the file and bridges chat to it.",
        tags=["strata", "inkling2"],
        license="apache-2.0",
    ),
    CatalogItem(
        id="strata-inkling-2-mini-sq20",
        name="Inkling 2 Mini · SQ-20 (.strata)",
        repo_id="strata-engine/Inkling-2-Mini-Strata",
        filename="Inkling-2-Mini-SQ-20.strata",
        fmt="strata",
        engine="strata",
        bits="SQ-20",
        size_gb=19.35,
        description="Official Strata pack for ~24 GB cards. Largest Inkling 2 Mini pack; needs a running Strata server.",
        tags=["strata", "inkling2"],
        license="apache-2.0",
    ),
    CatalogItem(
        id="strata-hy4-flash-sq64",
        name="Hy4-Flash · SQ-64 (.strata)",
        repo_id="strata-engine/Hy4-Flash-Strata",
        filename="Hy4-Flash-SQ-64.strata",
        fmt="strata",
        engine="strata",
        bits="SQ-64",
        size_gb=62.03,
        description="Smallest official Hy4-Flash Strata pack, aimed at 64 GB system memory and an 8–16 GB GPU. Tencent Hy license.",
        tags=["strata", "hy4", "large"],
        license="tencent-hy-license",
    ),
    CatalogItem(
        id="strata-hy4-flash-sq96",
        name="Hy4-Flash · SQ-96 (.strata)",
        repo_id="strata-engine/Hy4-Flash-Strata",
        filename="Hy4-Flash-SQ-96.strata",
        fmt="strata",
        engine="strata",
        bits="SQ-96",
        size_gb=89.58,
        description="Official Hy4-Flash pack for 96 GB system memory. Requires a Strata server with a compatible GPU.",
        tags=["strata", "hy4", "large"],
        license="tencent-hy-license",
    ),
    CatalogItem(
        id="strata-hy4-flash-sq128",
        name="Hy4-Flash · SQ-128 (.strata)",
        repo_id="strata-engine/Hy4-Flash-Strata",
        filename="Hy4-Flash-SQ-128.strata",
        fmt="strata",
        engine="strata",
        bits="SQ-128",
        size_gb=113.65,
        description="Largest official Hy4-Flash pack, for 128 GB system memory. Download only if your hardware and storage can hold it.",
        tags=["strata", "hy4", "large"],
        license="tencent-hy-license",
    ),
    CatalogItem(
        id="comfy-sdxl-base",
        name="SDXL 1.0 Base · checkpoint",
        repo_id="stabilityai/stable-diffusion-xl-base-1.0",
        filename="sd_xl_base_1.0.safetensors",
        fmt="comfyui",
        engine="comfyui",
        bits="checkpoint",
        size_gb=6.46,
        description="Official Stable Diffusion XL 1.0 checkpoint. Downloads into ComfyUI/models/checkpoints and appears in CheckpointLoaderSimple.",
        tags=["comfyui", "sdxl", "checkpoint", "recommended"],
        license="openrail++",
        comfy_folder="checkpoints",
    ),
    CatalogItem(
        id="comfy-sdxl-vae",
        name="SDXL VAE · standalone",
        repo_id="stabilityai/sdxl-vae",
        filename="sdxl_vae.safetensors",
        fmt="comfyui",
        engine="comfyui",
        bits="vae",
        size_gb=0.31,
        description="Official SDXL VAE. Downloads into ComfyUI/models/vae and appears in VAELoader.",
        tags=["comfyui", "sdxl", "vae"],
        license="mit",
        comfy_folder="vae",
    ),
    CatalogItem(
        id="comfy-sdxl-offset-lora",
        name="SDXL Offset · example LoRA",
        repo_id="stabilityai/stable-diffusion-xl-base-1.0",
        filename="sd_xl_offset_example-lora_1.0.safetensors",
        fmt="comfyui",
        engine="comfyui",
        bits="lora",
        size_gb=0.05,
        description="Small official SDXL offset LoRA. Downloads into ComfyUI/models/loras and appears in LoraLoader.",
        tags=["comfyui", "sdxl", "lora"],
        license="openrail++",
        comfy_folder="loras",
    ),
    CatalogItem(
        id="comfy-controlnet-canny-sdxl",
        name="ControlNet Canny · SDXL (fp16)",
        repo_id="diffusers/controlnet-canny-sdxl-1.0",
        filename="diffusion_pytorch_model.fp16.safetensors",
        fmt="comfyui",
        engine="comfyui",
        bits="controlnet",
        size_gb=2.33,
        description="SDXL Canny ControlNet in fp16. Downloads into ComfyUI/models/controlnet and appears in ControlNetLoader.",
        tags=["comfyui", "sdxl", "controlnet"],
        license="openrail++",
        comfy_folder="controlnet",
    ),
    CatalogItem(
        id="comfy-flux-clip-l",
        name="FLUX · CLIP-L text encoder",
        repo_id="comfyanonymous/flux_text_encoders",
        filename="clip_l.safetensors",
        fmt="comfyui",
        engine="comfyui",
        bits="clip",
        size_gb=0.23,
        description="CLIP-L encoder used by FLUX workflows. Downloads into ComfyUI/models/clip and appears in CLIPLoader.",
        tags=["comfyui", "flux", "clip"],
        license="apache-2.0",
        comfy_folder="clip",
    ),
    CatalogItem(
        id="comfy-flux-t5xxl-fp8",
        name="FLUX · T5-XXL fp8 text encoder",
        repo_id="comfyanonymous/flux_text_encoders",
        filename="t5xxl_fp8_e4m3fn.safetensors",
        fmt="comfyui",
        engine="comfyui",
        bits="clip",
        size_gb=4.56,
        description="fp8 T5-XXL encoder used by FLUX workflows. Downloads into ComfyUI/models/clip and appears in CLIPLoader.",
        tags=["comfyui", "flux", "clip"],
        license="apache-2.0",
        comfy_folder="clip",
    ),
]


def get_item(item_id: str) -> CatalogItem | None:
    return next((item for item in CATALOG if item.id == item_id), None)


def hf_search(query: str, limit: int = 12) -> list[dict[str, Any]]:
    """Search Hugging Face for models (used by the 'freedom' download UI)."""
    if not query.strip():
        return []
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        response = client.get(
            f"{HF_API}/models",
            params={"search": query.strip(), "limit": min(max(limit, 1), 50), "sort": "downloads", "direction": -1},
        )
        response.raise_for_status()
        payload = response.json()
    return [
        {
            "id": item.get("id", ""),
            "downloads": item.get("downloads", 0),
            "likes": item.get("likes", 0),
            "tags": (item.get("tags") or [])[:6],
            "private": bool(item.get("private")),
            "gated": bool(item.get("gated")),
        }
        for item in payload
        if isinstance(item, dict) and item.get("id")
    ]


def hf_files(repo_id: str) -> list[dict[str, Any]]:
    """List downloadable files in a Hugging Face model repository."""
    repo_id = repo_id.strip().strip("/")
    if not repo_id or "/" not in repo_id:
        raise ValueError("repo_id must look like 'owner/model'")
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        response = client.get(f"{HF_API}/models/{repo_id}")
        response.raise_for_status()
        payload = response.json()
    siblings = payload.get("siblings") or []
    files = []
    for sibling in siblings:
        name = sibling.get("rfilename", "") if isinstance(sibling, dict) else str(sibling)
        if name.startswith(".") or any(part.startswith(".") for part in name.split("/")):
            continue
        lower = name.lower()
        if lower.endswith((
            ".gguf", ".safetensors", ".bin", ".json", ".zip", ".strata",
            ".ckpt", ".pt", ".pt2", ".pth", ".sft", ".txt",
        )):
            files.append({"name": name, "size": None})
    return files
