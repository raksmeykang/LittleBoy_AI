"""Generic Hugging Face transformers engine for local safetensors models.

Used for standard checkpoints (e.g. LlamaForCausalLM fine-tunes) that have no
specialized runtime. Uses the same hybrid GPU/CPU placement as the other local
engines, and refuses to report a model as loaded unless a forward pass works.
"""

from __future__ import annotations

import gc
import threading
from pathlib import Path
from typing import Any, Iterator

from ..config import Settings
from .base import ChatMessage, Engine, EngineContext, EngineUnavailable, GenerationParams
from .placement import dispatch_model

_cache: dict[str, dict[str, Any]] = {}
_cache_lock = threading.Lock()


class TransformersEngine(Engine):
    name = "transformers"
    label = "Transformers (local safetensors)"

    def is_available(self, settings: Settings) -> tuple[bool, str]:
        try:
            import transformers  # noqa: F401
        except Exception:  # noqa: BLE001
            return False, "transformers is not installed"
        return True, "transformers installed"

    def _model(self, ctx: EngineContext) -> dict[str, Any]:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        key = ctx.model_path or ctx.model_name
        with _cache_lock:
            cached = _cache.get(key)
            if cached is not None:
                return cached

        model_dir = str(Path(ctx.model_path).parent) if ctx.model_path else ctx.model_name
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        except Exception as exc:  # noqa: BLE001
            raise EngineUnavailable("This model has no usable tokenizer files.") from exc
        dtype = torch.float16 if torch.cuda.is_available() else torch.bfloat16
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_dir,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
                local_files_only=True,
            )
        except Exception as exc:  # noqa: BLE001
            raise EngineUnavailable("This model architecture is not supported by the installed transformers.") from exc

        model.eval()
        model = dispatch_model(model)
        with torch.no_grad():
            probe = torch.tensor([[1, 2, 3]], dtype=torch.long)
            out = model(input_ids=probe)
            logits = getattr(out, "logits", None)
            if logits is None or not torch.isfinite(logits).all():
                raise EngineUnavailable("Model forward pass produced no finite logits; refusing to report as loaded.")
        bundle = {"model": model, "tokenizer": tokenizer}
        with _cache_lock:
            _cache[key] = bundle
        return bundle

    def load(self, ctx: EngineContext) -> None:
        self._model(ctx)

    def stream(self, ctx: EngineContext, messages: list[ChatMessage], params: GenerationParams) -> Iterator[str]:
        import torch
        from transformers import TextIteratorStreamer  # type: ignore

        bundle = self._model(ctx)
        model, tokenizer = bundle["model"], bundle["tokenizer"]
        chat = [{"role": m.role, "content": m.content} for m in messages]
        try:
            prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        except Exception:  # noqa: BLE001
            prompt = "\n".join(f"{m.role}: {m.content}" for m in messages) + "\nassistant:"
        inputs = tokenizer(prompt, return_tensors="pt")
        ctx.prompt_tokens = int(inputs["input_ids"].shape[-1])

        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        kwargs = dict(
            **inputs,
            max_new_tokens=max(1, int(params.max_tokens)),
            temperature=max(0.01, float(params.temperature)),
            top_p=float(params.top_p),
            do_sample=params.temperature > 0,
            streamer=streamer,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        errors: list[BaseException] = []

        def _generate() -> None:
            try:
                with torch.no_grad():
                    model.generate(**kwargs)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                try:
                    streamer.end()
                except Exception:  # noqa: BLE001
                    pass

        thread = threading.Thread(target=_generate, daemon=True)
        thread.start()
        for text in streamer:
            if text:
                yield text
        thread.join(timeout=1)
        if errors:
            raise errors[0]


def load_model(ctx: EngineContext) -> None:
    TransformersEngine().load(ctx)


def unload(model_path: str = "") -> int:
    removed: list[dict[str, Any]] = []
    with _cache_lock:
        keys = [k for k in _cache if not model_path or k == model_path]
        for key in keys:
            removed.append(_cache.pop(key))
    for bundle in removed:
        model = bundle.get("model")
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
    count = len(removed)
    del removed
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    return count
