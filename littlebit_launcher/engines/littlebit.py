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

_QUANT_SUFFIXES = {"U", "V", "u1", "u2", "v1", "v2", "U_R", "V_R", "u1_R", "u2_R", "v1_R", "v2_R"}


def _scan_checkpoint(model_dir: Path) -> tuple[set[str], bool]:
    """Read safetensors headers to find which modules are quantized and key prefix style."""
    from safetensors import safe_open  # type: ignore

    quant_names: set[str] = set()
    language_model_prefix = False
    for shard in sorted(model_dir.glob("model-*.safetensors")):
        try:
            with safe_open(shard, framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k.startswith("model.language_model."):
                        language_model_prefix = True
                    base = k
                    for suf in ("_packed", "_shape"):
                        if base.endswith(suf):
                            base = base[: -len(suf)]
                    if base.startswith("model.language_model."):
                        base = "model." + base[len("model.language_model."):]
                    parent, _, last = base.rpartition(".")
                    if last in _QUANT_SUFFIXES:
                        quant_names.add(parent)
        except Exception:  # noqa: BLE001
            continue
    return quant_names, language_model_prefix


def _remap_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    remapped: dict[str, Any] = {}
    for k, v in state_dict.items():
        if k.startswith("model.visual."):
            continue
        if k.startswith("model.language_model."):
            k = "model." + k[len("model.language_model."):]
        remapped[k] = v
    return remapped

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
            raise EngineUnavailable("Cannot load LittleBit model: PyTorch is not installed in this runtime.")
        import torch  # type: ignore

        repo = _ensure_repo(ctx.settings)
        _ensure_import_path(repo)
        model_dir = Path(ctx.model_path).parent
        dtype = getattr(torch, "bfloat16", torch.float16)

        missing_deps = [m for m in ("transformers", "safetensors") if importlib.util.find_spec(m) is None]
        if missing_deps:
            raise EngineUnavailable(f"Missing Python dependencies for LittleBit loader: {', '.join(missing_deps)}")

        quant_args = _load_quant_args(model_dir)
        if not getattr(quant_args, "model_id", None):
            setattr(quant_args, "model_id", str(model_dir))

        from transformers import AutoConfig, AutoTokenizer  # type: ignore
        config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
        text_cfg = getattr(config, "text_config", config)
        if not hasattr(config, "max_position_embeddings") and hasattr(text_cfg, "max_position_embeddings"):
            setattr(config, "max_position_embeddings", text_cfg.max_position_embeddings)
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
        except Exception:  # noqa: BLE001
            tokenizer = None

        quant_names, _ = _scan_checkpoint(model_dir)
        errors: list[str] = []
        model = None

        # Preferred path: build the text model, patch only modules that are really
        # quantized in this checkpoint, remap checkpoint keys and load.
        try:
            import contextlib
            import io
            from transformers import AutoModelForCausalLM  # type: ignore
            from quantization.utils import quant_util as qu  # type: ignore
            from quantization.utils.quant_util import get_quant_func_and_mod  # type: ignore

            with torch.device("meta"):
                model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
            model.to_empty(device="cpu")
            for param in model.parameters():
                param.data.zero_()

            # to_empty leaves non-persistent buffers uninitialized; rebuild rope buffers.
            for name, module in model.named_modules():
                if "rotary_emb" not in name.lower() and "rope" not in name.lower():
                    continue
                if "config" in module.__init__.__code__.co_varnames:
                    module.__init__(config=text_cfg)
                elif hasattr(module, "inv_freq"):
                    module.__init__(module.dim, getattr(module, "max_position_embeddings", getattr(text_cfg, "max_position_embeddings", 32768)), getattr(module, "base", 10000.0))

            qfn, qmod = get_quant_func_and_mod(
                getattr(quant_args, "quant_func", "SmoothSign"),
                getattr(quant_args, "quant_mod", "LittleBitLinear"),
            )
            common = dict(
                do_train=False,
                quant_func=qfn,
                residual=getattr(quant_args, "residual", False),
                split_dim=getattr(quant_args, "split_dim", 1024),
                eff_bit=getattr(quant_args, "eff_bit", 1.0),
                min_split_dim=getattr(quant_args, "min_split_dim", 8),
                use_itq=getattr(quant_args, "use_itq", False),
                itq_n_iter=getattr(quant_args, "itq_n_iter", 50),
            )
            patched = 0
            for name, module in list(model.named_modules()):
                if type(module) is not torch.nn.Linear or name not in quant_names:
                    continue
                kwargs = dict(common)
                if name.endswith(".k_proj") or name.endswith(".v_proj"):
                    kwargs["ratio_factor"] = getattr(quant_args, "kv_factor", 1.0)
                module.__class__ = qmod
                module.__quant_convert__(**kwargs)
                patched += 1
            if quant_names and patched == 0:
                raise RuntimeError("Checkpoint has quantized tensors but none matched this model's modules.")

            with contextlib.redirect_stdout(io.StringIO()):
                state_dict, was_unpacked = qu._load_and_process_state_dict(str(model_dir), dtype)
                state_dict = _remap_state_dict(state_dict)
                missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
                loaded_params = qu._loaded_parameters(model, missing)
                try:
                    qu._tie_weights(model, missing, loaded_params)
                except Exception:  # noqa: BLE001
                    pass
            params = dict(model.named_parameters(remove_duplicate=False))
            missing_params = [k for k in missing if k in params and params[k] not in loaded_params]
            if missing_params:
                raise RuntimeError(
                    f"{len(missing_params)} parameter(s) were not loaded from the checkpoint, "
                    f"e.g. {missing_params[:5]}. Refusing to report the model as loaded with zero weights."
                )
            del state_dict, loaded_params
            gc.collect()

            for param in model.parameters():
                if param.device.type != "meta" and param.is_floating_point() and param.dtype != dtype:
                    param.data = param.data.to(dtype)
            for module in model.modules():
                if isinstance(module, qu.LittleBitLinear):
                    if not was_unpacked:
                        for name in ("U", "V", "U_R", "V_R"):
                            param = getattr(module, name, None)
                            if param is not None and param.device.type != "meta":
                                param.data = module.quant_func(param.data)
                    module._binarized = True
            for name, module in model.named_modules():
                for param_name, param in list(module.named_parameters(recurse=False)):
                    if param.device.type == "meta":
                        new_param = torch.nn.Parameter(torch.zeros_like(param, device="cpu", dtype=dtype), requires_grad=param.requires_grad)
                        setattr(module, param_name, new_param)
            if hasattr(model, "lm_head") and model.lm_head is not None:
                model.lm_head.to(dtype)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"compat_loader: {exc}")
            model = None

        # Fallback: upstream loader (strict, so it cannot silently load zeros).
        if model is None:
            try:
                from quantization.utils.quant_util import load_quantized_model  # type: ignore
                kwargs: dict[str, Any] = {}
                sig = inspect.signature(load_quantized_model)
                if "model_path" in sig.parameters:
                    kwargs["model_path"] = str(model_dir)
                if "quant_args" in sig.parameters:
                    kwargs["quant_args"] = quant_args
                if "torch_dtype" in sig.parameters:
                    kwargs["torch_dtype"] = dtype
                if "device" in sig.parameters:
                    kwargs["device"] = "cpu"
                if "fold" in sig.parameters:
                    kwargs["fold"] = False
                if "strict" in sig.parameters:
                    kwargs["strict"] = True
                if "trust_remote_code" in sig.parameters:
                    kwargs["trust_remote_code"] = True
                model = load_quantized_model(**kwargs)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"quant_util.load_quantized_model: {exc}")
                model = None

        # Fallback: some forks expose loader functions with different names.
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

        if model is None:
            hint = " ".join(errors[-2:]) if errors else "unknown loader error"
            raise EngineUnavailable(
                "LittleBit model could not be loaded. "
                "This pack needs a compatible LittleBit loader and enough RAM/VRAM. "
                f"Details: {hint}"
            )

        model.eval()
        # Real verification: a forward pass must succeed and produce finite logits
        # before this model is reported as loaded.
        with torch.no_grad():
            probe = torch.tensor([[1, 2, 3]], dtype=torch.long)
            out = model(input_ids=probe)
            logits = getattr(out, "logits", None)
            if logits is None or not torch.isfinite(logits).all():
                raise EngineUnavailable("Model forward pass produced no finite logits; refusing to report as loaded.")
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
            gen_errors: list[BaseException] = []

            def _generate() -> None:
                try:
                    with torch.no_grad():
                        model.generate(**gen_kwargs)
                except BaseException as exc:  # noqa: BLE001
                    gen_errors.append(exc)
                    try:
                        streamer.end()
                    except Exception:
                        pass

            thread = threading.Thread(target=_generate, daemon=True)
            thread.start()
            for text in streamer:
                if text:
                    yield text
            thread.join(timeout=1)
            if gen_errors:
                raise gen_errors[0]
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
