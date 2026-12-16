"""LittleBit custom-loader engine.

Supports LittleBit safetensors packs that need the SamsungLabs/LittleBit loader
(e.g. Haverbex LittleBit Qwen3.5 conversions). This engine loads models via the
LittleBit repo when available. It is intentionally explicit: if required deps or
repo are missing, it fails with an actionable message instead of faking load.
"""

from __future__ import annotations

import gc
import importlib.util
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Iterator

from ..config import Settings, training_dir
from .base import ChatMessage, Engine, EngineContext, EngineUnavailable, GenerationParams

LITTLEBIT_REPO = "https://github.com/SamsungLabs/LittleBit.git"
_cache: dict[str, dict[str, Any]] = {}
_cache_lock = threading.Lock()


def _repo_dir(settings: Settings) -> Path:
    raw = (settings.littlebit_repo_dir or "").strip()
    if raw:
        return Path(raw).expanduser()
    return training_dir() / "LittleBit"


def _ensure_repo(settings: Settings) -> Path:
    repo = _repo_dir(settings)
    if (repo / "src" / "littlebit").is_dir() or (repo / "littlebit").is_dir() or (repo / "train.py").is_file():
        return repo
    repo.mkdir(parents=True, exist_ok=True)
    try:
        result = subprocess.run(
            ["git", "clone", "--depth", "1", LITTLEBIT_REPO, str(repo)],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
    except FileNotFoundError as exc:
        raise EngineUnavailable("git is required to clone SamsungLabs/LittleBit for this model.") from exc
    if result.returncode != 0:
        msg = (result.stderr or result.stdout or "git clone failed").strip()
        raise EngineUnavailable(f"Could not clone LittleBit repo: {msg}")
    return repo


def _import_littlebit(repo: Path):
    # Make repo importable (supports both src/littlebit and top-level layouts).
    for candidate in [repo, repo / "src"]:
        s = str(candidate)
        if candidate.exists() and s not in sys.path:
            sys.path.insert(0, s)
    # Common module names in forks/versions.
    errors = []
    for mod_name in ("littlebit", "littlebit.loader", "littlebit_qwen35", "modeling_littlebit"):
        try:
            return __import__(mod_name, fromlist=["*"])
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{mod_name}: {exc}")
    raise EngineUnavailable(
        "LittleBit loader module not found in cloned repo. "
        "This model needs a compatible SamsungLabs/LittleBit loader. "
        f"Import attempts: {' | '.join(errors[:3])}"
    )


def _has_torch() -> bool:
    return importlib.util.find_spec("torch") is not None


class LittleBitEngine(Engine):
    name = "littlebit"
    label = "LittleBit (custom loader)"

    def is_available(self, settings: Settings) -> tuple[bool, str]:
        repo = _repo_dir(settings)
        has_repo = (repo / "train.py").is_file() or (repo / "src").is_dir() or (repo / ".git").exists()
        has_torch = _has_torch()
        if has_torch and has_repo:
            return True, f"torch installed · LittleBit repo at {repo}"
        if has_torch:
            return True, "torch installed · LittleBit repo will be cloned on first load"
        if has_repo:
            return False, f"LittleBit repo found at {repo}, but torch is not installed in this runtime"
        return False, "torch/custom LittleBit loader not installed (needs SamsungLabs/LittleBit + torch)"

    def load(self, ctx: EngineContext) -> None:
        self._model(ctx)

    def _model(self, ctx: EngineContext) -> dict[str, Any]:
        if not ctx.model_path:
            raise EngineUnavailable("No LittleBit model selected.")
        key = ctx.model_path
        with _cache_lock:
            cached = _cache.get(key)
            if cached is not None:
                return cached

        if not _has_torch():
            raise EngineUnavailable(
                "Cannot load LittleBit model: PyTorch is not installed in this runtime. "
                "Install torch/transformers and the SamsungLabs/LittleBit loader in the backend image."
            )

        import torch  # type: ignore

        settings = ctx.settings
        repo = _ensure_repo(settings)
        _import_littlebit(repo)

        model_dir = str(Path(ctx.model_path).parent)
        # Try common loader entrypoints. Different LittleBit releases expose different APIs.
        loaded: Any = None
        tokenizer: Any = None
        errors: list[str] = []
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise EngineUnavailable(f"transformers is required for LittleBit model loading: {exc}") from exc

        # Attempt 1: AutoModel with trust_remote_code (works if repo provides custom code).
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
            loaded = AutoModelForCausalLM.from_pretrained(
                model_dir,
                trust_remote_code=True,
                local_files_only=True,
                torch_dtype=getattr(torch, "bfloat16", None),
                device_map="cpu",
                low_cpu_mem_usage=True,
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"AutoModel trust_remote_code: {exc}")
            loaded = None
            tokenizer = None

        # Attempt 2: explicit LittleBit loader APIs if present.
        if loaded is None:
            try:
                # Some versions expose load_model/load_quantized_model helpers.
                lb = _import_littlebit(repo)
                for fn_name in ("load_littlebit_model", "load_quantized_model", "load_model"):
                    fn = getattr(lb, fn_name, None)
                    if callable(fn):
                        result = fn(model_dir)
                        if isinstance(result, tuple) and len(result) >= 2:
                            loaded, tokenizer = result[0], result[1]
                        else:
                            loaded = result
                        if tokenizer is None:
                            tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
                        break
                if loaded is None:
                    errors.append("No known LittleBit loader function found")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"LittleBit loader API: {exc}")

        if loaded is None:
            raise EngineUnavailable(
                "LittleBit model could not be loaded by the available loader. "
                "This pack likely needs a specific Haverbex/Samsung LittleBit runtime. "
                + " | ".join(errors[-2:])
            )

        loaded.eval()
        with _cache_lock:
            _cache[key] = {"model": loaded, "tokenizer": tokenizer, "model_dir": model_dir}
            return _cache[key]

    def stream(self, ctx: EngineContext, messages: list[ChatMessage], params: GenerationParams) -> Iterator[str]:
        bundle = self._model(ctx)
        model = bundle["model"]
        tokenizer = bundle["tokenizer"]
        if tokenizer is None:
            raise EngineUnavailable("Tokenizer was not loaded for this LittleBit model.")
        try:
            import torch  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise EngineUnavailable("PyTorch is required for LittleBit inference.") from exc

        prompt = tokenizer.apply_chat_template(
            [{"role": m.role, "content": m.content} for m in messages],
            tokenize=False,
            add_generation_prompt=True,
        ) if hasattr(tokenizer, "apply_chat_template") else "\n".join(f"{m.role}: {m.content}" for m in messages) + "\nassistant:"
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(getattr(model, "device", "cpu")) for k, v in inputs.items()}

        # Stream via TextIteratorStreamer when available; fallback to generate+decode.
        try:
            from transformers import TextIteratorStreamer  # type: ignore
            streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
            gen_kwargs = dict(
                **inputs,
                max_new_tokens=max(1, int(params.max_tokens)),
                temperature=max(0.01, float(params.temperature)),
                top_p=float(params.top_p),
                do_sample=params.temperature > 0,
                streamer=streamer,
            )
            thread = threading.Thread(target=model.generate, kwargs=gen_kwargs, daemon=True)
            thread.start()
            for text in streamer:
                if text:
                    yield text
            thread.join(timeout=1)
            return
        except Exception:
            pass

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=max(1, int(params.max_tokens)),
                temperature=max(0.01, float(params.temperature)),
                top_p=float(params.top_p),
                do_sample=params.temperature > 0,
            )
        text = tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        if text:
            yield text


def load_model(ctx: EngineContext) -> None:
    LittleBitEngine().load(ctx)


def unload(model_path: str = "") -> int:
    """Evict cached LittleBit models; return number removed."""
    removed = 0
    with _cache_lock:
        keys = [k for k in _cache if not model_path or k == model_path]
        for key in keys:
            bundle = _cache.pop(key, None)
            if bundle is None:
                continue
            model = bundle.get("model")
            del model
            removed += 1
    gc.collect()
    try:
        import torch  # type: ignore
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return removed
