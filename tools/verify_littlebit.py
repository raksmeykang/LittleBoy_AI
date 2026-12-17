"""Automated verification for the LittleBit engine: load, offload, performance, unload.

Run inside the backend container (it has torch, transformers and the LittleBit repo):

    python3 tools/verify_littlebit.py [--model /host/llm-models/.../model-00000.safetensors] [--tokens 3]

Exit code 0 only when every check passes. No test framework required.
"""

from __future__ import annotations

import argparse
import compileall
import gc
import os
import sys
import time
import traceback
from collections import Counter

PASS = "PASS"
FAIL = "FAIL"
results: list[tuple[str, str, str]] = []


def check(name: str, fn) -> bool:
    started = time.time()
    try:
        detail = fn() or ""
        results.append((name, PASS, f"{detail} ({time.time() - started:.1f}s)"))
        return True
    except Exception as exc:  # noqa: BLE001
        results.append((name, FAIL, f"{type(exc).__name__}: {exc}"))
        traceback.print_exc()
        return False


def report() -> int:
    print("\n=== LittleBit verification ===")
    for name, status, detail in results:
        print(f"[{status}] {name}: {detail}")
    failed = sum(1 for _n, s, _d in results if s == FAIL)
    print(f"=== {len(results) - failed}/{len(results)} checks passed ===")
    return 0 if failed == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/host/llm-models/haverbex-qwen3-8-27b-littlebit-0-1bit/model-00000.safetensors")
    parser.add_argument("--tokens", type=int, default=3)
    args = parser.parse_args()

    ok = True

    def static_compile() -> str:
        pkg = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "littlebit_launcher")
        if not compileall.compile_dir(pkg, quiet=1):
            raise RuntimeError("byte-compilation failed")
        return "all modules compile"

    ok &= check("static: compile littlebit_launcher", static_compile)

    import torch

    namespace: dict = {}

    def imports() -> str:
        import littlebit_launcher.engines.littlebit as lb
        from littlebit_launcher.config import load_settings
        from littlebit_launcher.engines.base import EngineContext, GenerationParams

        namespace.update(lb=lb, load_settings=load_settings, EngineContext=EngineContext, GenerationParams=GenerationParams)
        return f"torch {torch.__version__} · cuda {torch.cuda.is_available()}"

    ok &= check("static: import engine", imports)
    if not ok:
        return report()

    lb = namespace["lb"]
    s = namespace["load_settings"]()
    ctx = namespace["EngineContext"](settings=s, model_path=args.model, model_name="verify", fmt="safetensors", engine="littlebit")
    engine = lb.LittleBitEngine()

    def load() -> str:
        t0 = time.time()
        engine.load(ctx)
        return f"loaded in {time.time() - t0:.1f}s"

    ok &= check("load: official loader + verification probe", load)
    if not ok:
        return report()

    # The holder lets us drop every reference before checking unload.
    holder: dict = {"bundle": engine._model(ctx)}

    def placement() -> str:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available: offload cannot be verified")
        model = holder["bundle"]["model"]
        per_device: Counter[str] = Counter()
        for _name, param in model.named_parameters():
            per_device[str(param.device)] += param.numel() * param.element_size()
        layers = list(getattr(getattr(model, "model", None), "layers", []))
        gpu_layers = sum(1 for layer in layers if next(layer.parameters(), None) is not None and next(layer.parameters()).device.type == "cuda")
        if gpu_layers == 0:
            raise RuntimeError("no decoder layer was placed on the GPU")
        gib = {d: round(b / 2**30, 2) for d, b in per_device.items()}
        return f"{gpu_layers}/{len(layers)} layers on GPU · {gib} GiB"

    ok &= check("offload: decoder layers on GPU, rest in RAM", placement)

    def forward() -> str:
        model, tokenizer = holder["bundle"]["model"], holder["bundle"]["tokenizer"]
        ids = tokenizer("The capital of France is", return_tensors="pt")
        t0 = time.time()
        with torch.no_grad():
            out = model(**ids)
        if out.logits is None or not torch.isfinite(out.logits).all():
            raise RuntimeError("non-finite logits")
        return f"forward {time.time() - t0:.1f}s · logits {tuple(out.logits.shape)}"

    ok &= check("forward: finite logits", forward)

    def performance() -> str:
        class Msg:
            def __init__(self, role: str, content: str) -> None:
                self.role, self.content = role, content

        params = namespace["GenerationParams"](max_tokens=args.tokens, temperature=0.0, top_p=1.0)
        t0 = time.time()
        times: list[float] = []
        for _text in engine.stream(ctx, [Msg("user", "Hi")], params):
            times.append(time.time() - t0)
            if len(times) >= args.tokens:
                break
        if not times:
            raise RuntimeError("no tokens generated")
        per_token = [b - a for a, b in zip(times, times[1:])]
        rate = 1.0 / (sum(per_token) / len(per_token)) if per_token else None
        return f"ttft {times[0]:.1f}s" + (f" · {rate:.2f} tok/s decode" if rate else "")

    ok &= check(f"performance: generate {args.tokens} tokens", performance)

    def unload() -> str:
        if torch.cuda.is_available():
            before = torch.cuda.memory_allocated()
        holder.clear()
        gc.collect()
        lb.unload(args.model)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            after = torch.cuda.memory_allocated()
            if after > 64 * 1024 * 1024:
                raise RuntimeError(f"GPU still holds {after / 2**30:.2f} GiB after unload")
            return f"GPU {before / 2**30:.2f} → {after / 2**30:.2f} GiB"
        return "no CUDA"

    ok &= check("unload: GPU memory released", unload)

    report()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
