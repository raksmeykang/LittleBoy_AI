"""Hybrid GPU/CPU placement for local torch engines.

Moves as much of a decoder stack onto the GPU as fits, keeps the rest in RAM,
and installs hooks that move activations (and cast dtypes) between devices.
"""

from __future__ import annotations

from typing import Any


def dispatch_model(model: Any) -> Any:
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


