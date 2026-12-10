"""Opt-in, process-wide PyTorch inference settings for ComfyUI."""

from __future__ import annotations

import logging
import os
from typing import Any

_LOG = logging.getLogger(__name__)
_VALID = {"preserve", "on", "off"}


def apply_runtime_profile(
    torch_module: Any,
    tf32_mode: str = "preserve",
    cudnn_benchmark: str = "preserve",
) -> str:
    """Apply explicit backend settings; preserve defaults unless requested."""
    tf32_mode = str(tf32_mode).strip().lower()
    cudnn_benchmark = str(cudnn_benchmark).strip().lower()
    if tf32_mode not in _VALID or cudnn_benchmark not in _VALID:
        raise ValueError(f"modes must be one of {sorted(_VALID)}")

    notes: list[str] = []
    cuda = getattr(torch_module, "cuda", None)
    available = bool(cuda is not None and cuda.is_available())
    version = getattr(torch_module, "version", None)
    is_rocm = bool(getattr(version, "hip", None))

    if tf32_mode == "preserve":
        notes.append("TF32 preserved")
    elif not available:
        notes.append("TF32 unchanged: CUDA is unavailable")
    elif is_rocm:
        notes.append("TF32 unchanged: ROCm backend detected")
    else:
        capability = (0, 0)
        try:
            capability = tuple(cuda.get_device_capability())
        except Exception:
            pass
        if tf32_mode == "on" and capability < (8, 0):
            notes.append("TF32 unchanged: NVIDIA Ampere (8.0+) is required")
        else:
            backends = getattr(torch_module, "backends", None)
            cuda_backend = getattr(backends, "cuda", None)
            matmul = getattr(cuda_backend, "matmul", None)
            cudnn = getattr(backends, "cudnn", None)
            enabled = tf32_mode == "on"
            changed = False
            if matmul is not None and hasattr(matmul, "allow_tf32"):
                matmul.allow_tf32 = enabled
                changed = True
            if cudnn is not None and hasattr(cudnn, "allow_tf32"):
                cudnn.allow_tf32 = enabled
                changed = True
            notes.append(
                f"TF32 {'enabled' if enabled else 'disabled'} on NVIDIA CUDA"
                if changed else "TF32 backend controls unavailable; no change made"
            )

    if cudnn_benchmark == "preserve":
        notes.append("cuDNN benchmark preserved")
    else:
        cudnn = getattr(getattr(torch_module, "backends", None), "cudnn", None)
        if cudnn is not None and hasattr(cudnn, "benchmark"):
            cudnn.benchmark = cudnn_benchmark == "on"
            state = "enabled" if cudnn_benchmark == "on" else "disabled"
            notes.append(f"cuDNN benchmark {state}")
        else:
            notes.append("cuDNN benchmark control unavailable; no change made")

    notes.append(
        "Settings are process-wide. TF32 mainly affects FP32 work; cuDNN "
        "benchmarking suits repeated stable shapes and can add warm-up overhead."
    )
    return "\n".join(notes)


def apply_environment_profile() -> str | None:
    """Read optional FLASH_COMFY_TF32 and FLASH_COMFY_CUDNN_BENCHMARK overrides."""
    tf32 = os.environ.get("FLASH_COMFY_TF32", "preserve").strip().lower()
    benchmark = os.environ.get(
        "FLASH_COMFY_CUDNN_BENCHMARK", "preserve"
    ).strip().lower()
    if tf32 == "preserve" and benchmark == "preserve":
        return None
    try:
        import torch
        report = apply_runtime_profile(torch, tf32, benchmark)
        _LOG.info("Flash Comfy runtime profile:\n%s", report)
        return report
    except Exception as exc:
        message = f"Flash Comfy runtime profile was not applied: {exc}"
        _LOG.warning(message)
        return message


def build_system_report(torch_module: Any) -> str:
    """Report accelerator state without allocating model tensors."""
    version = getattr(torch_module, "__version__", "unknown")
    torch_version = getattr(torch_module, "version", None)
    cuda_version = getattr(torch_version, "cuda", None) or "not exposed"
    hip_version = getattr(torch_version, "hip", None)
    lines = [f"PyTorch: {version}"]
    lines.append(
        f"Backend: ROCm {hip_version}"
        if hip_version else f"CUDA runtime: {cuda_version}"
    )

    cuda = getattr(torch_module, "cuda", None)
    if cuda is None or not cuda.is_available():
        lines.append("Accelerator: no CUDA-compatible device detected")
        return "\n".join(lines)

    try:
        index = cuda.current_device()
        props = cuda.get_device_properties(index)
        lines.append(f"Accelerator: {getattr(props, 'name', 'unknown')} (device {index})")
        total = getattr(props, "total_memory", None)
        if total:
            lines.append(f"Device memory: {total / (1024 ** 3):.2f} GiB")
        try:
            major, minor = cuda.get_device_capability(index)
            lines.append(f"Compute capability: {major}.{minor}")
            if not hip_version:
                lines.append(
                    "TF32 hardware support: "
                    + ("yes" if (major, minor) >= (8, 0) else "no (requires 8.0+)")
                )
        except Exception:
            pass
        try:
            free, total = cuda.mem_get_info(index)
            lines.append(
                f"VRAM free: {free / (1024 ** 3):.2f} / "
                f"{total / (1024 ** 3):.2f} GiB"
            )
        except Exception:
            pass
    except Exception as exc:
        lines.append(f"Accelerator details unavailable: {exc}")
    return "\n".join(lines)
