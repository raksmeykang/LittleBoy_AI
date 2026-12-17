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
import logging
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

from ..config import Settings, training_dir
from .base import ChatMessage, Engine, EngineContext, EngineUnavailable, GenerationParams

LITTLEBIT_REPO = "https://github.com/SamsungLabs/LittleBit.git"

_fast_conv_patched = False


def _patch_fast_conv() -> None:
    """Replace transformers' depthwise-conv fallbacks (thousands of tiny conv2d calls)."""
    global _fast_conv_patched
    if _fast_conv_patched:
        return
    import torch  # type: ignore

    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as q35  # type: ignore
    except Exception:  # noqa: BLE001
        return

    def _depthwise(x: Any, weight: Any, bias: Any, out_len: int, offset: int) -> Any:
        kernel_weight = weight[:, 0] if weight.dim() == 3 else weight
        channels = kernel_weight.shape[0]
        kernel = kernel_weight.shape[-1]
        out = x[:, :, offset:offset + out_len] * kernel_weight[:, 0].view(1, channels, 1)
        for i in range(1, kernel):
            out = out + x[:, :, offset + i:offset + i + out_len] * kernel_weight[:, i].view(1, channels, 1)
        if bias is not None:
            out = out + bias.view(1, channels, 1)
        return out

    def causal_conv1d_fn(hidden_states, weight, bias=None, activation=None, **kwargs):
        dtype = hidden_states.dtype
        x = hidden_states.to(weight.dtype)
        seq_len = x.shape[-1]
        kernel = weight.shape[-1]
        padded = torch.nn.functional.pad(x, (kernel - 1, 0))
        out = _depthwise(padded, weight, bias, seq_len, 0)
        if activation is not None:
            out = q35.ACT2FN[activation](out)
        return out.to(dtype)

    def causal_conv1d_update(hidden_states, conv_state, weight, bias=None, activation=None):
        dtype = hidden_states.dtype
        state_len = conv_state.shape[-1]
        seq_len = hidden_states.shape[-1]
        new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
        conv_state.copy_(new[:, :, -state_len:])
        out_len = new.shape[-1] - weight.shape[-1] + 1
        out = _depthwise(new, weight, bias, out_len, 0)[:, :, -seq_len:]
        if activation is not None:
            out = q35.ACT2FN[activation](out)
        return out.to(dtype)

    q35.causal_conv1d_fn = causal_conv1d_fn
    q35.causal_conv1d_update = causal_conv1d_update
    _fast_conv_patched = True


def _dispatch_model(model: Any) -> Any:
    """Place as much of the decoder stack on the GPU as fits; keep the rest in RAM."""
    import logging

    import torch  # type: ignore

    log = logging.getLogger(__name__)
    if not torch.cuda.is_available():
        return model

    cuda = torch.device("cuda")
    cpu = torch.device("cpu")
    inner = getattr(model, "model", None)
    layers = getattr(inner, "layers", None)
    if not layers:
        return model

    layer_devices: list[torch.device] = []
    for layer in layers:
        # Keep headroom for the KV cache and activations during generation.
        try:
            free, _total = torch.cuda.mem_get_info()
        except Exception:  # noqa: BLE001
            free = 0
        if free < 1024 * 1024 * 1024:
            layer_devices.append(cpu)
            continue
        try:
            layer.to(cuda)
            layer_devices.append(cuda)
        except RuntimeError:
            try:
                layer.to(cpu)
            except Exception:  # noqa: BLE001
                pass
            torch.cuda.empty_cache()
            layer_devices.append(cpu)

    gpu_layers = sum(1 for d in layer_devices if d.type == "cuda")
    if gpu_layers == 0:
        log.warning("Not enough VRAM for any decoder layer; running on CPU")
        return model

    tail = layer_devices[-1]
    if getattr(inner, "norm", None) is not None:
        inner.norm.to(tail)
    head_device = tail
    try:
        head_bytes = sum(param.numel() * param.element_size() for param in model.lm_head.parameters())
        free, _total = torch.cuda.mem_get_info()
        if tail.type == "cuda" and free > head_bytes + 512 * 1024 * 1024:
            model.lm_head.to(tail)
        else:
            model.lm_head.to(cpu)
            head_device = cpu
    except RuntimeError:
        model.lm_head.to(cpu)
        head_device = cpu
    torch.cuda.empty_cache()

    memo: dict[tuple[int, str, str], Any] = {}

    def _move(value: Any, device: torch.device, dtype: torch.dtype | None) -> Any:
        if torch.is_tensor(value):
            target = dtype if value.is_floating_point() and dtype is not None else None
            if value.device == device and (target is None or value.dtype == target):
                return value
            key = (id(value), str(device), str(target))
            cached = memo.get(key)
            if cached is not None:
                return cached
            moved = value.to(device=device, dtype=target) if target is not None else value.to(device)
            memo[key] = moved
            return moved
        if isinstance(value, tuple):
            moved = tuple(_move(v, device, dtype) for v in value)
            return type(value)(*moved) if hasattr(value, "_fields") else moved
        if isinstance(value, list):
            return [_move(v, device, dtype) for v in value]
        if isinstance(value, dict):
            return {k: _move(v, device, dtype) for k, v in value.items()}
        return value

    def _make_hook(device: torch.device, dtype: torch.dtype | None):
        def hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):
            new_args = tuple(_move(a, device, dtype) for a in args)
            new_kwargs = {k: _move(v, device, dtype) for k, v in kwargs.items()}
            return new_args, new_kwargs

        return hook

    for layer, device in zip(layers, layer_devices):
        first = next(layer.parameters(), None)
        dtype = first.dtype if first is not None and first.is_floating_point() else None
        layer.register_forward_pre_hook(_make_hook(device, dtype), with_kwargs=True)
    if head_device.type == "cpu" and getattr(model, "lm_head", None) is not None:
        head_weight = next(model.lm_head.parameters(), None)
        head_dtype = head_weight.dtype if head_weight is not None and head_weight.is_floating_point() else None
        model.lm_head.register_forward_pre_hook(_make_hook(cpu, head_dtype), with_kwargs=True)
    model.register_forward_pre_hook(lambda module, args, kwargs: memo.clear() or None, with_kwargs=True)
    log.info("LittleBit: %d/%d decoder layers on GPU; head on %s", gpu_layers, len(layer_devices), head_device)
    return model


_QUANT_SUFFIXES = {"U", "V", "u1", "u2", "v1", "v2", "U_R", "V_R", "u1_R", "u2_R", "v1_R", "v2_R"}


def _scan_checkpoint(model_dir: Path) -> tuple[set[str], bool]:
    """Read safetensors headers to find which modules are quantized and key prefix style."""
    from safetensors import safe_open  # type: ignore

    quant_names: set[str] = set()
    language_model_prefix = False
    for shard in sorted(model_dir.glob("*.safetensors")):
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
        raise EngineUnavailable("git is required to set up the LittleBit loader for this model.") from exc
    if result.returncode != 0:
        msg = (result.stderr or result.stdout or "git clone failed").strip()
        logging.getLogger(__name__).warning("LittleBit repo setup failed: %s", msg)
        raise EngineUnavailable("Could not download the LittleBit loader. Check the network connection and try again.")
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
    label = "LittleBit"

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
        # Turing and newer GPUs accelerate fp16 with tensor cores; bf16 is emulated there.
        dtype = torch.float16 if torch.cuda.is_available() else getattr(torch, "bfloat16", torch.float16)

        missing_deps = [m for m in ("transformers", "safetensors") if importlib.util.find_spec(m) is None]
        if missing_deps:
            raise EngineUnavailable("The LittleBit runtime is missing required components in this build.")

        _patch_fast_conv()
        quant_args = _load_quant_args(model_dir)
        if not getattr(quant_args, "model_id", None):
            setattr(quant_args, "model_id", str(model_dir))

        from transformers import AutoConfig, AutoTokenizer  # type: ignore
        config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
        text_cfg = getattr(config, "text_config", config)
        # The official loader re-initializes rope from this config object; give it
        # the text-model attributes it expects on nested (multimodal) configs.
        for attr in ("max_position_embeddings", "rope_parameters", "head_dim", "hidden_size", "num_attention_heads"):
            if not hasattr(config, attr) and hasattr(text_cfg, attr):
                setattr(config, attr, getattr(text_cfg, attr))
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
        except Exception:  # noqa: BLE001
            tokenizer = None

        quant_names, _ = _scan_checkpoint(model_dir)
        errors: list[str] = []
        model = None

        # Official SamsungLabs loader, with two checkpoint-specific adaptations:
        #  - patch only modules that are actually quantized in this checkpoint
        #  - remap multimodal (model.language_model.*) keys to the text model
        try:
            from quantization.utils import quant_util as qu  # type: ignore
            from quantization.utils.quant_util import get_quant_func_and_mod  # type: ignore

            original_patch = qu.apply_littlebit_patch
            original_load_sd = qu._load_and_process_state_dict
            original_autoconfig = qu.AutoConfig

            class _TextConfigShim:
                """Expose nested text-model attrs the official rope fix expects."""

                def __init__(self, inner: Any) -> None:
                    self._inner = inner

                def from_pretrained(self, *args: Any, **kwargs: Any) -> Any:
                    cfg = self._inner.from_pretrained(*args, **kwargs)
                    text = getattr(cfg, "text_config", cfg)
                    for attr in ("max_position_embeddings", "rope_parameters", "head_dim", "hidden_size", "num_attention_heads"):
                        if not hasattr(cfg, attr) and hasattr(text, attr):
                            setattr(cfg, attr, getattr(text, attr))
                    return cfg

                def __getattr__(self, name: str) -> Any:
                    return getattr(self._inner, name)

            def _selective_patch(target: Any, args: Any, do_train: bool = False) -> Any:
                quant_func, quant_mod = get_quant_func_and_mod(
                    getattr(args, "quant_func", "SmoothSign"),
                    getattr(args, "quant_mod", "LittleBitLinear"),
                )
                common = dict(
                    do_train=do_train,
                    quant_func=quant_func,
                    residual=getattr(args, "residual", False),
                    split_dim=getattr(args, "split_dim", 1024),
                    eff_bit=getattr(args, "eff_bit", 1.0),
                    min_split_dim=getattr(args, "min_split_dim", 8),
                    use_itq=getattr(args, "use_itq", False),
                    itq_n_iter=getattr(args, "itq_n_iter", 50),
                )
                patched = 0
                for name, module in list(target.named_modules()):
                    if type(module) is not torch.nn.Linear or name not in quant_names or "lm_head" in name:
                        continue
                    kwargs = dict(common)
                    if name.endswith(".k_proj") or name.endswith(".v_proj"):
                        kwargs["ratio_factor"] = getattr(args, "kv_factor", 1.0)
                    module.__class__ = quant_mod
                    module.__quant_convert__(**kwargs)
                    patched += 1
                if quant_names and patched == 0:
                    raise RuntimeError("Checkpoint has quantized tensors but none matched this model's modules.")
                return target

            def _load_remapped(path: str, torch_dtype: Any) -> tuple[dict[str, Any], bool]:
                state_dict, was_unpacked = original_load_sd(path, torch_dtype)
                return _remap_state_dict(state_dict), was_unpacked

            qu.apply_littlebit_patch = _selective_patch
            qu._load_and_process_state_dict = _load_remapped
            qu.AutoConfig = _TextConfigShim(original_autoconfig)
            try:
                model = qu.load_quantized_model(
                    model_path=str(model_dir),
                    quant_args=quant_args,
                    torch_dtype=dtype,
                    device="cpu",
                    fold=True,
                    strict=True,
                    trust_remote_code=True,
                )
            finally:
                qu.apply_littlebit_patch = original_patch
                qu._load_and_process_state_dict = original_load_sd
                qu.AutoConfig = original_autoconfig
        except Exception as exc:  # noqa: BLE001
            errors.append(f"official loader: {exc}")
            model = None
            try:
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass

        if model is None:
            joined = " ".join(errors)
            if errors:
                logging.getLogger(__name__).warning("LittleBit load failed: %s", " ".join(errors[-3:]))
            if "incomplete metadata" in joined or "file not fully covered" in joined:
                raise EngineUnavailable(
                    "The model files are incomplete (a download was interrupted). Re-download the model or verify its files."
                )
            raise EngineUnavailable(
                "This model could not be loaded. It may need a different LittleBit runtime or more memory."
            )

        model.eval()
        model = _dispatch_model(model)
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
            chat = [{"role": m.role, "content": m.content} for m in messages]
            try:
                # Reasoning templates add a long thinking block to every prompt;
                # this model is too slow to spend it on hidden reasoning.
                prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        else:
            prompt = "\n".join(f"{m.role}: {m.content}" for m in messages) + "\nassistant:"

        inputs = tokenizer(prompt, return_tensors="pt")
        ctx.prompt_tokens = int(inputs["input_ids"].shape[-1])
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
    removed: list[Any] = []
    with _cache_lock:
        keys = [k for k in _cache if not model_path or k == model_path]
        for key in keys:
            bundle = _cache.pop(key, None)
            if bundle is None:
                continue
            removed.append(bundle)
    # Release the weights deterministically even if something still holds a
    # reference to the model object (a finished stream, a traceback, ...).
    for bundle in removed:
        model = bundle.get("model") if isinstance(bundle, dict) else None
        if model is None:
            continue
        try:
            import torch  # type: ignore

            for param in model.parameters():
                param.data = torch.empty(0, device="meta")
            for buffer in model.buffers():
                buffer.data = torch.empty(0, device="meta")
        except Exception:  # noqa: BLE001
            pass
    removed_count = len(removed)
    del removed
    gc.collect()
    try:
        import torch  # type: ignore
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return removed_count
