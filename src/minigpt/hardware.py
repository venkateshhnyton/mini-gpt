"""Hardware detection, device selection, and memory-conscious defaults for MPS/CUDA/CPU."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from typing import Any

import torch

from .config import GPTConfig


@dataclass(frozen=True)
class HardwareInfo:
    device: str
    device_name: str
    mps_available: bool
    cuda_available: bool
    amp_supported: bool
    amp_dtype: str
    sdpa_supported: bool
    total_memory_gb: float | None
    recommended_preset: str
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "device_name": self.device_name,
            "mps_available": self.mps_available,
            "cuda_available": self.cuda_available,
            "amp_supported": self.amp_supported,
            "amp_dtype": self.amp_dtype,
            "sdpa_supported": self.sdpa_supported,
            "total_memory_gb": self.total_memory_gb,
            "recommended_preset": self.recommended_preset,
            "notes": self.notes,
        }


def _system_memory_gb() -> float | None:
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        return round(int(out) / (1024 ** 3), 2)
    except Exception:
        return None


def detect_hardware(prefer_device: str | None = None) -> HardwareInfo:
    mps = bool(torch.backends.mps.is_available() and torch.backends.mps.is_built())
    cuda = bool(torch.cuda.is_available())
    notes: list[str] = []

    if prefer_device == "mps" and not mps:
        raise ValueError("MPS requested but not available on this machine")
    if prefer_device == "cuda" and not cuda:
        raise ValueError("CUDA requested but not available on this machine")

    if prefer_device == "cuda" and cuda:
        device = "cuda"
        name = torch.cuda.get_device_name(0)
        amp_dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
        amp_supported = True
    elif prefer_device == "mps" or (prefer_device is None and mps):
        device = "mps"
        name = "Apple Silicon GPU (MPS)"
        # MPS float16 autocast works but measured slightly worse loss than fp32 on small models,
        # so the automatic default stays fp32; fp16 remains available as an explicit opt-in.
        amp_dtype = "float32"
        amp_supported = True
        notes.append("MPS defaults to fp32 for numerical accuracy; choose float16 AMP to lower memory on larger models.")
        notes.append("MPS uses unified memory: avoid full 124M training without a memory check.")
    elif prefer_device == "cpu" or (prefer_device is None and not cuda):
        device = "cpu"
        name = "CPU"
        amp_dtype = "bfloat16"
        amp_supported = False
        notes.append("CPU training is slow; use a tiny/micro preset for interactive runs.")
    else:
        device = "cuda"
        name = torch.cuda.get_device_name(0)
        amp_dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
        amp_supported = True

    mem = _system_memory_gb()
    recommended = "micro"
    if device == "cuda":
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        mem = round(vram, 2)
        recommended = "small" if vram >= 12 else "micro"
    elif mem is not None and mem >= 32:
        recommended = "medium"
    elif mem is not None and mem >= 16:
        recommended = "micro"

    return HardwareInfo(
        device=device,
        device_name=name,
        mps_available=mps,
        cuda_available=cuda,
        amp_supported=amp_supported,
        amp_dtype=amp_dtype,
        sdpa_supported=hasattr(torch.nn.functional, "scaled_dot_product_attention"),
        total_memory_gb=mem,
        recommended_preset=recommended,
        notes=notes,
    )


def torch_device(device: str | None = None) -> torch.device:
    if device is None:
        return torch.device(detect_hardware().device)
    if device == "auto":
        return torch.device(detect_hardware().device)
    if device not in ("cpu", "mps", "cuda"):
        raise ValueError(f"Unsupported device '{device}'")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is not available")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    return torch.device(device)


def amp_dtype_for(device: torch.device, name: str | None = None) -> torch.dtype | None:
    """Choose a safe autocast dtype, or None to disable AMP."""
    if name == "none":
        return None
    if name in ("bfloat16", "bf16"):
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        if device.type == "cpu":
            return torch.bfloat16
        return None
    if name in ("float16", "fp16"):
        if device.type in ("mps", "cuda"):
            return torch.float16
        return None
    if name is None or name == "auto":
        if device.type == "mps":
            return None  # fp32: measured better loss parity than fp16 autocast on MPS
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return None
    raise ValueError(f"Unsupported amp dtype '{name}'")


def estimate_training_memory_gb(cfg: GPTConfig, batch_size: int, amp: bool = True) -> dict[str, float]:
    """Rough FP32/FP16 memory estimate for weights, grads, optimizer, and activations.

    Not a profiler: intended for pre-flight hardware checks only.
    """
    params = cfg.num_parameters
    param_bytes = 4 if not amp else 2  # mixed precision stores fp32 master weights + fp16 cast
    weights = params * (4 + param_bytes) / 1e9
    grads = params * param_bytes / 1e9
    optimizer = params * 8 / 1e9  # AdamW m + v in fp32
    logits = batch_size * cfg.context_length * cfg.vocab_size * (2 if amp else 4) / 1e9
    # Activation estimate: 12 layers * ~20 tensors per token-dim scaled by hidden size.
    activations = cfg.n_layers * batch_size * cfg.context_length * cfg.emb_dim * 20 * (2 if amp else 4) / 1e9
    return {
        "weights": round(weights, 3),
        "grads": round(grads, 3),
        "optimizer": round(optimizer, 3),
        "logits": round(logits, 3),
        "activations_approx": round(activations, 3),
        "total_approx": round(weights + grads + optimizer + logits + activations, 3),
    }
