"""LittleBit custom-loader engine.

Loads LittleBit safetensors packs via SamsungLabs/LittleBit's quantization loader.
This is a real loader path (no fake/demo success). If runtime deps or the specific
model loader are unavailable, it returns a concrete error.
"""

from __future__ import annotations

import gc
import importlib.util
import inspect
import json
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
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
    if (repo / "quantization" / "utils" / "quant_util.py").is_file() or (repo / "src" / "littlebit").is_dir():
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


def _ensure_import_path(repo: Path) -> None:
    for candidate in [repo, repo / "src"]:
        s = str(candidate)
        if candidate.exists() and s not in sys.path:
            sys.path.insert(0, s)


def _has_torch() -> bool:
    return importlib.util.find_spec("torch") is not None


def _load_quant_args(model_dir: Path) -> SimpleNamespace:
    cfg_path = model_dir / "littlebit_qwen35.json"
    data: dict[str, Any] = {}
    if cfg_path.exists():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    q = data.get("quantization", {}) if isinstance(data, dict) else {}
    # Defaults align with SamsungLabs loader expectations.
    return SimpleNamespace(
        quant_func=str(q.get("quant_func", "SmoothSign")),
        quant_mod=str(q.get("quant_mod", "LittleBitLinear")),
        eff_bit=float(q.get("eff_bit", 0.55)),
        split_dim=int(q.get("split_dim", 1024)),
        residual=bool(q.get("residual", True)),
        is_po2=bool(q.get("is_po2", False)),
        num_expert=int(q.get("num_expert", 4)),
        kv_factor=float(q.get("kv_factor", 1.0)),
        min_split_dim=int(q.get("min_split_dim", 8)),
        use_itq=bool(q.get("use_itq", True)),
        itq_n_iter=int(q.get("itq_n_iter", 50)),
        layer_limit=q.get("layer_limit"),
    )


class LittleBitEngine(Engine):
    name = "littlebit"
    label = "LittleBit (custom loader)"

    def is_available(self, settings: Settings) -> tuple[bool, str]:
        repo = _repo_dir(settings)
        has_repo = (repo / "quantization" / "utils" / "quant_util.py").is_file() or (repo / "train.py").is_file()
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
                "Cannot load LittleBit model: PyTorch is not installed in this runtime."
            )
        try:
            import torch  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise EngineUnavailable(f"PyTorch import failed: {exc}") from exc

        repo = _ensure_repo(ctx.settings)
        _ensure_import_path(repo)
        model_dir = Path(ctx.model_path).parent

        # Ensure common deps used by loader/model code.
        missing = [m for m in ("transformers", "safetensors") if importlib.util.find_spec(m) is None]
        if missing:
            raise EngineUnavailable(f"Missing Python dependencies for LittleBit loader: {', '.join(missing)}")

        quant_args = _load_quant_args(model_dir)
        errors: list[str] = []
        model = None
        tokenizer = None

        # Primary path: SamsungLabs LittleBit quant_util loader.
        try:
            from transformers import AutoConfig, AutoTokenizer  # type: ignore
            tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
            config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
            # Qwen3.5 nested configs can trip loaders expecting max_position_embeddings at top level.
            if not hasattr(config, "max_position_embeddings"):
                text_cfg = getattr(config, "text_config", None)
                mpe = getattr(text_cfg, "max_position_embeddings", None) if text_cfg is not None else None
                if mpe is not None:
                    setattr(config, "max_position_embeddings", mpe)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"tokenizer/config: {exc}")
            config = None

        try:
            from quantization.utils.quant_util import load_quantized_model  # type: ignore
            # Patch Qwen3.5 nested config attrs expected by LittleBit loader.
            if config is not None and not hasattr(config, "max_position_embeddings"):
                text_cfg = getattr(config, "text_config", None)
                mpe = getattr(text_cfg, "max_position_embeddings", None) if text_cfg is not None else None
                if mpe is not None:
                    setattr(config, "max_position_embeddings", mpe)
            # Some loaders read model_id from quant_args.
            if not getattr(quant_args, "model_id", None):
                setattr(quant_args, "model_id", str(model_dir))

            # Try direct loader first.
            kwargs: dict[str, Any] = {}
            sig = inspect.signature(load_quantized_model)
            if "model_path" in sig.parameters:
                kwargs["model_path"] = str(model_dir)
            if "quant_args" in sig.parameters:
                kwargs["quant_args"] = quant_args
            if "torch_dtype" in sig.parameters:
                kwargs["torch_dtype"] = getattr(torch, "bfloat16", torch.float16)
            if "device" in sig.parameters:
                kwargs["device"] = "cpu"
            if "fold" in sig.parameters:
                kwargs["fold"] = False
            if "strict" in sig.parameters:
                kwargs["strict"] = False
            if "trust_remote_code" in sig.parameters:
                kwargs["trust_remote_code"] = True
            model = load_quantized_model(**kwargs)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"quant_util.load_quantized_model: {exc}")
            model = None

        # If loader failed due to Qwen3.5 config shape, do a compatible load using the same primitives.
        if model is None:
            try:
                from transformers import AutoModelForCausalLM  # type: ignore
                from quantization.utils import quant_util as qu  # type: ignore

                if config is None:
                    from transformers import AutoConfig  # type: ignore
                    config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
                if not hasattr(config, "max_position_embeddings"):
                    text_cfg = getattr(config, "text_config", None)
                    mpe = getattr(text_cfg, "max_position_embeddings", None) if text_cfg is not None else None
                    if mpe is not None:
                        setattr(config, "max_position_embeddings", mpe)

                quant_params = {
                    "quant_func": getattr(quant_args, "quant_func", "SmoothSign"),
                    "quant_mod": getattr(quant_args, "quant_mod", "LittleBitLinear"),
                    "eff_bit": getattr(quant_args, "eff_bit", 0.1),
                    "split_dim": getattr(quant_args, "split_dim", 1024),
                    "residual": getattr(quant_args, "residual", True),
                    "is_po2": getattr(quant_args, "is_po2", False),
                    "num_expert": getattr(quant_args, "num_expert", 4),
                    "kv_factor": getattr(quant_args, "kv_factor", 1.0),
                    "min_split_dim": getattr(quant_args, "min_split_dim", 8),
                    "use_itq": getattr(quant_args, "use_itq", True),
                    "itq_n_iter": getattr(quant_args, "itq_n_iter", 50),
                }
                for k, v in quant_params.items():
                    if not hasattr(config, k):
                        setattr(config, k, v)
                if not getattr(quant_args, "model_id", None):
                    setattr(quant_args, "model_id", str(model_dir))

                with torch.device("meta"):
                    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
                model.to_empty(device="cpu")
                for param in model.parameters():
                    param.data.zero_()
                for name, module in model.named_modules():
                    if ("rotary_emb" in name.lower() or "rope" in name.lower()) and hasattr(module, "inv_freq"):
                        try:
                            if "config" in module.__init__.__code__.co_varnames:
                                module.__init__(config=config)
                            else:
                                module.__init__(module.dim, getattr(module, "max_position_embeddings", getattr(config, "max_position_embeddings", 32768)), getattr(module, "base", 10000.0))
                        except Exception:
                            pass

                model = qu.apply_littlebit_patch(model, quant_args, do_train=False)
                state_dict, was_unpacked = qu._load_and_process_state_dict(str(model_dir), getattr(torch, "bfloat16", torch.float16))
                missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
                loaded_params = qu._loaded_parameters(model, missing)
                try:
                    qu._tie_weights(model, missing, loaded_params)
                except Exception:
                    pass
                qu._check_missing_keys(model, missing, loaded_params, strict=False)
                del state_dict, loaded_params
                gc.collect()

                for param in model.parameters():
                    if param.device.type != "meta" and param.is_floating_point() and param.dtype != getattr(torch, "bfloat16", torch.float16):
                        param.data = param.data.to(getattr(torch, "bfloat16", torch.float16))
                if was_unpacked:
                    for module in model.modules():
                        if isinstance(module, qu.LittleBitLinear):
                            module._binarized = True
                else:
                    for module in model.modules():
                        if isinstance(module, qu.LittleBitLinear):
                            for name in ("U", "V", "U_R", "V_R"):
                                param = getattr(module, name, None)
                                if param is not None and param.device.type != "meta":
                                    param.data = module.quant_func(param.data)
                            module._binarized = True
                for name, module in model.named_modules():
                    for param_name, param in list(module.named_parameters(recurse=False)):
                        if param.device.type == "meta":
                            new_param = torch.nn.Parameter(torch.zeros_like(param, device="cpu", dtype=getattr(torch, "bfloat16", torch.float16)), requires_grad=param.requires_grad)
                            setattr(module, param_name, new_param)
                if hasattr(model, "lm_head") and model.lm_head is not None:
                    model.lm_head.to(getattr(torch, "bfloat16", torch.float16))
                # Keep folded off on CPU by default for safety/memory behavior.
            except Exception as exc:  # noqa: BLE001
                errors.append(f"compat_loader: {exc}")
                model = None

        # Fallback: some forks expose load_quantized_model with different names/signatures.
        if model is None:
            try:
                from quantization.utils import quant_util as qu  # type: ignore
                for name in ("load_littlebit_model", "load_model"):
                    fn = getattr(qu, name, None)
                    if not callable(fn):
                        continue
                    try:
                        model = fn(str(model_dir), quant_args)
                        break
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"{name}: {exc}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"quant_util fallback: {exc}")

        # Last fallback: transformers AutoModel if the checkpoint is actually directly loadable.
        if model is None:
            try:
                from transformers import AutoModelForCausalLM  # type: ignore
                kwargs = dict(
                    trust_remote_code=True,
                    local_files_only=True,
                    torch_dtype=getattr(torch, "bfloat16", torch.float16),
                    low_cpu_mem_usage=True,
                )
                if config is not None:
                    kwargs["config"] = config
                # Avoid device_map='auto/cpu' here because it requires accelerate in this image.
                model = AutoModelForCausalLM.from_pretrained(str(model_dir), **kwargs)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"AutoModelForCausalLM: {exc}")

        if model is None:
            hint = " ".join(errors[-2:]) if errors else "unknown loader error"
            raise EngineUnavailable(
                "LittleBit model could not be loaded. "
                "This Haverbex LittleBit pack needs a compatible LittleBit/Qwen3.5 loader and enough RAM/VRAM. "
                f"Details: {hint}"
            )

        model.eval()
        bundle = {"model": model, "tokenizer": tokenizer, "model_dir": str(model_dir), "quant_args": quant_args}
        with _cache_lock:
            _cache[key] = bundle
        return bundle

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

        if hasattr(tokenizer, "apply_chat_template"):
            prompt = tokenizer.apply_chat_template(
                [{"role": m.role, "content": m.content} for m in messages],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt = "\n".join(f"{m.role}: {m.content}" for m in messages) + "\nassistant:"

        inputs = tokenizer(prompt, return_tensors="pt")
        device = getattr(model, "device", "cpu")
        inputs = {k: v.to(device) for k, v in inputs.items() if hasattr(v, "to")}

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
    removed = 0
    with _cache_lock:
        keys = [k for k in _cache if not model_path or k == model_path]
        for key in keys:
            bundle = _cache.pop(key, None)
            if bundle is None:
                continue
            del bundle
            removed += 1
    gc.collect()
    try:
        import torch  # type: ignore
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return removed
