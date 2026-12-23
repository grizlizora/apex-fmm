# SPDX-License-Identifier: MIT
"""Unified typed contracts (`U5`, `K3`, `K8`, `K12` CUDA/ROCm/XPU/MPS/CPU) for APEX-FMM."""

from __future__ import annotations

import platform
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any

import torch

_MAC_BRAND: str | None = None


def _mac_brand_label() -> str:
    global _MAC_BRAND
    if _MAC_BRAND is None:
        try:
            _MAC_BRAND = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2).strip()
        except Exception:
            _MAC_BRAND = "Apple Silicon"
    return f"{_MAC_BRAND} (MPS)"


@dataclass(frozen=True)
class AblationFlags:
    """Swappable puzzle flags matching Rust `AblationConfig` 1:1 (`U5`)."""

    enable_diagonal_scaling: bool = True
    enable_outlier_split: bool = True
    enable_cob_fusion: bool = True
    enable_dynamic_peeling: bool = True
    enable_ks_2lvl: bool = True
    enable_freivalds: bool = True
    force_primes: int | None = None
    seed: int = 42


@dataclass(frozen=True)
class DeviceInfo:
    """Cross-OS hardware telemetry (`K12`: CPU / MPS / XPU / CUDA / ROCm parity)."""

    os_name: str
    arch: str
    backend: str
    device_name: str
    torch_version: str


@dataclass
class BenchRecord:
    """Atomic benchmark record (`K8`, `GS-2`, `GS-3`, D1 honest Freivalds fields)."""

    suite: str
    case_name: str
    shape: tuple[int, int, int]
    dtype: str
    backend: str
    apex_ms: float
    baseline_ms: float
    apex_tflops: float
    baseline_tflops: float
    rel_fro_err: float
    max_abs_err: float
    peak_workspace_bytes: int
    freivalds_initial_passed: bool
    freivalds_passed: bool
    freivalds_repaired_rows: int
    mode_used: str
    num_primes: int
    outlier_gate_active: bool
    seed: int
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _has_xpu() -> bool:
    return hasattr(torch, "xpu") and bool(torch.xpu.is_available())


def _wgpu_info() -> tuple[str, str] | None:
    try:
        from apex_fmm import _apex_fmm_rs as rs
        return rs.wgpu_adapter_info()
    except Exception:
        return None


def device_supports_fp64(backend: str) -> bool:
    """Return True iff backend natively executes FP64 tensors (False on MPS, wgpu, and Consumer Arc)."""
    if backend in ("mps", "wgpu"):
        return False
    if backend == "xpu":
        return bool(getattr(torch.xpu.get_device_properties(0), "has_fp64", False)) if _has_xpu() else False
    return True


def detect_device(requested: str = "auto") -> DeviceInfo:
    """Detect best available backend: CUDA/ROCm -> Intel XPU -> Apple MPS -> wgpu -> CPU (`K12`)."""
    req = requested.lower().strip()
    if req in ("cuda", "rocm") or (req == "auto" and torch.cuda.is_available()):
        backend = "cuda"
        is_hip = bool(getattr(torch.version, "hip", None))
        base_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cuda-unavailable"
        name = f"{base_name} (ROCm)" if (is_hip and torch.cuda.is_available()) else base_name
    elif req == "xpu" or (req == "auto" and _has_xpu()):
        backend = "xpu"
        name = torch.xpu.get_device_name(0) if _has_xpu() else "xpu-unavailable"
    elif req == "mps" or (req == "auto" and torch.backends.mps.is_available()):
        backend = "mps"
        name = _mac_brand_label()
    elif req == "wgpu":
        backend = "wgpu"
        info = _wgpu_info()
        name = f"{info[0]} (wgpu/{info[1]})" if info else "wgpu-unavailable"
    else:
        backend = "cpu"
        name = platform.processor() or platform.machine()
    return DeviceInfo(
        os_name=platform.system(), arch=platform.machine(), backend=backend,
        device_name=name, torch_version=torch.__version__,
    )


def synchronize_device(backend: str) -> None:
    """Honest device synchronization for wall-clock timings (`L4`, `GS-2`)."""
    if backend in ("cuda", "rocm") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif backend == "xpu" and _has_xpu():
        torch.xpu.synchronize()
    elif backend == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
