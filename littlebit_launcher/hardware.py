"""Android chip/GPU/NPU detection for the native sidecar engine.

Detection is best-effort: Android vendors expose different prop names and
permissions. Missing information is reported as unknown, never guessed as a
working NPU.
"""

from __future__ import annotations

import functools
import glob
import importlib.util
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .config import data_home


def _getprop(key: str) -> str:
    candidates = [shutil.which("getprop"), "/system/bin/getprop", "/vendor/bin/getprop"]
    binary = next((path for path in candidates if path), None)
    if not binary:
        return ""
    try:
        result = subprocess.run([binary, key], capture_output=True, text=True, timeout=2, check=False)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _read_text(path: str, limit: int = 4096) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")[:limit]
    except OSError:
        return ""


def _cpu_hardware() -> str:
    info = _read_text("/proc/cpuinfo", 8192)
    for line in info.splitlines():
        if line.lower().startswith(("hardware", "processor", "model name")) and ":" in line:
            return line.split(":", 1)[1].strip()
    return platform.machine() or ""


def _libs(*patterns: str) -> list[str]:
    found: list[str] = []
    for pattern in patterns:
        try:
            found.extend(Path(p).name for p in glob.glob(pattern))
        except OSError:
            pass
    return sorted(set(found))


def _devices(*patterns: str) -> list[str]:
    found: list[str] = []
    for pattern in patterns:
        try:
            found.extend(Path(p).name for p in glob.glob(pattern))
        except OSError:
            pass
    return sorted(set(found))


def _module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


@functools.lru_cache(maxsize=1)
def detect() -> dict[str, Any]:
    """Return a best-effort description of the Android device hardware."""
    is_android = (
        bool(os.environ.get("ANDROID_ROOT"))
        or Path("/system/build.prop").exists()
        or Path("/data/data").exists()
        or "android" in platform.system().lower()
    )

    props = {
        "brand": _getprop("ro.product.brand"),
        "model": _getprop("ro.product.model"),
        "board": _getprop("ro.board.platform"),
        "hardware": _getprop("ro.hardware"),
        "vulkan": _getprop("ro.hardware.vulkan"),
        "version": _getprop("ro.build.version.release"),
        "sdk": _getprop("ro.build.version.sdk"),
    }
    board = f"{props['board']} {props['hardware']} {props['vulkan']}".lower()
    brand_model = f"{props['brand']} {props['model']}".lower()

    vulkan_libs = _libs(
        "/vendor/lib64/vulkan.*.so",
        "/vendor/lib64/hw/vulkan.*.so",
        "/system/lib64/vulkan.*.so",
        "/vendor/lib/vulkan.*.so",
    )
    qnn_libs = _libs("/vendor/lib64/libQnn*.so", "/vendor/lib64/hw/libQnn*.so", "/system/lib64/libQnn*.so")
    neuron_libs = _libs("/vendor/lib64/libneuron*.so", "/system/lib64/libneuron*.so", "/vendor/lib64/libmtk*.so")
    ethos_libs = _libs("/vendor/lib64/libethos*.so", "/system/lib64/libethos*.so")
    litert_libs = _libs("/vendor/lib64/liblitert*.so", "/system/lib64/liblitert*.so", "/data/local/tmp/liblitert*.so")
    executorch_libs = _libs("/vendor/lib64/libexecutorch*.so", "/data/local/tmp/libexecutorch*.so")
    npu_devices = _devices("/dev/qnn*", "/dev/neuron*", "/dev/ethosu*", "/dev/apollo*")
    gpu_devices = _devices("/dev/kgsl*", "/dev/mali*", "/dev/powervr*")

    if any("adreno" in item.lower() for item in vulkan_libs + gpu_devices) or "adreno" in board:
        gpu_name = "Qualcomm Adreno"
    elif any("mali" in item.lower() for item in vulkan_libs + gpu_devices) or "mali" in board:
        gpu_name = "Arm Mali"
    elif "powervr" in board or any("powervr" in item.lower() for item in gpu_devices):
        gpu_name = "PowerVR"
    elif props["vulkan"]:
        gpu_name = props["vulkan"]
    else:
        gpu_name = "Unknown / software"

    npu_name = "Unknown"
    npu_vendor = ""
    if qnn_libs or any("qnn" in item.lower() for item in npu_devices) or any(
        token in board for token in ("qcom", "sdm", "sm8", "sm7", "snapdragon")
    ):
        npu_name = "Qualcomm Hexagon NPU (QNN)"
        npu_vendor = "qualcomm"
    elif neuron_libs or any("neuron" in item.lower() for item in npu_devices) or "mtk" in board or "mt6" in board:
        npu_name = "MediaTek APU (NeuroPilot)"
        npu_vendor = "mediatek"
    elif ethos_libs or any("ethos" in item.lower() for item in npu_devices):
        npu_name = "Arm Ethos-U NPU"
        npu_vendor = "arm"
    elif "tensor" in board or "tensor" in brand_model or "google" in brand_model:
        npu_name = "Google Tensor TPU (LiteRT)"
        npu_vendor = "google"
    elif "exynos" in board or "exynos" in brand_model:
        npu_name = "Samsung Exynos NPU (ENN — limited support)"
        npu_vendor = "samsung"

    sidecar_binary = os.environ.get("LITTLEBIT_ANDROID_SIDECAR_BIN", "")
    if not sidecar_binary:
        candidate = data_home() / "bin" / "llama-server"
        if candidate.exists():
            sidecar_binary = str(candidate)

    runtimes = {
        "llama_vulkan": {
            "available": bool(vulkan_libs or gpu_devices or sidecar_binary),
            "detail": (
                f"Vulkan libs: {', '.join(vulkan_libs[:3]) or 'not found'}; "
                f"sidecar: {sidecar_binary or 'not set'}"
            ),
        },
        "qnn": {
            "available": npu_vendor == "qualcomm" and bool(qnn_libs or npu_devices),
            "detail": f"QNN libs: {len(qnn_libs)}; devices: {', '.join(npu_devices) or 'none'}",
        },
        "neuron": {
            "available": npu_vendor == "mediatek" and bool(neuron_libs or npu_devices),
            "detail": f"NeuroPilot libs: {len(neuron_libs)}; devices: {', '.join(npu_devices) or 'none'}",
        },
        "litert": {
            "available": bool(litert_libs or _module("ai_edge_litert")) or npu_vendor == "google",
            "detail": f"LiteRT libs: {len(litert_libs)}; python module: {_module('ai_edge_litert')}",
        },
        "executorch": {
            "available": bool(executorch_libs or _module("executorch")),
            "detail": f"ExecuTorch libs: {len(executorch_libs)}; python module: {_module('executorch')}",
        },
    }

    notes: list[str] = []
    if is_android:
        notes.append("Backend is running on Android/Termux.")
        if npu_vendor:
            notes.append(f"Detected NPU vendor: {npu_vendor}.")
        if not sidecar_binary:
            notes.append(
                "No native sidecar binary found. Set LITTLEBIT_ANDROID_SIDECAR_BIN "
                "or place llama-server in ~/.littlebit-launcher/bin/."
            )
        notes.append("NPU/GPU inference runs in a native sidecar; the Python backend only orchestrates it.")
    else:
        notes.append("Not running on Android. Hardware detection is informational only.")

    return {
        "is_android": is_android,
        "brand": props["brand"],
        "model": props["model"],
        "board": props["board"],
        "hardware": props["hardware"],
        "android_version": props["version"],
        "sdk": props["sdk"],
        "cpu_abi": platform.machine(),
        "cpu_hardware": _cpu_hardware(),
        "gpu": {"name": gpu_name, "vulkan": bool(vulkan_libs or gpu_devices), "devices": gpu_devices},
        "npu": {"name": npu_name, "vendor": npu_vendor, "devices": npu_devices},
        "runtimes": runtimes,
        "sidecar_binary": sidecar_binary,
        "notes": notes,
    }
