# SPDX-License-Identifier: MIT
"""Multi-Vendor Hardware Roofline Profiles (NVIDIA, AMD, Apple, Intel, TPU, Qualcomm, ARM, `<= 135L`)."""

from __future__ import annotations

import platform
import re
import subprocess
from dataclasses import dataclass
from typing import Any

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


@dataclass(frozen=True)
class GpuHardwareProfile:
    name: str; peak_int8_tflops: float; peak_bf16_tflops: float; peak_fp64_tflops: float
    hbm_bw_gb_s: float; l2_bytes: int; sm_count: int


_MB = 1024 * 1024

GPU_PROFILES: dict[str, GpuHardwareProfile] = {
    "T4": GpuHardwareProfile("T4", 130.0, 65.0, 0.25, 300.0, 4 * _MB, 40),
    "L4": GpuHardwareProfile("L4", 242.0, 121.0, 1.9, 300.0, 48 * _MB, 58),
    "A100": GpuHardwareProfile("A100", 624.0, 312.0, 19.5, 1935.0, 40 * _MB, 108),
    "H100": GpuHardwareProfile("H100", 1979.0, 989.0, 67.0, 3350.0, 50 * _MB, 132),
    "G4": GpuHardwareProfile("G4", 1400.0, 700.0, 10.0, 1800.0, 64 * _MB, 128),
    "DGX_SPARK": GpuHardwareProfile("DGX_SPARK", 500.0, 250.0, 1.0, 273.0, 24 * _MB, 48),
    "TPU_V6E": GpuHardwareProfile("TPU_V6E", 1836.0, 918.0, 3.5, 1600.0, 128 * _MB, 1),
    "TPU_V5E": GpuHardwareProfile("TPU_V5E", 393.0, 197.0, 1.5, 819.0, 128 * _MB, 1),
    "MI300X": GpuHardwareProfile("MI300X", 5220.0, 1307.0, 163.0, 5300.0, 256 * _MB, 304),
    "MI250X": GpuHardwareProfile("MI250X", 191.5, 191.5, 47.9, 1638.4, 8 * _MB, 110),
    "AMD_STRIX_HALO": GpuHardwareProfile("AMD_STRIX_HALO", 120.0, 60.0, 0.9, 256.0, 32 * _MB, 40),
    "RX7900XTX": GpuHardwareProfile("RX7900XTX", 246.0, 123.0, 1.9, 960.0, 96 * _MB, 96),
    "APPLE_SILICON": GpuHardwareProfile("APPLE_SILICON", 11.0, 11.0, 0.0, 150.0, 16 * _MB, 16),
    "APPLE_M3_MAX": GpuHardwareProfile("APPLE_M3_MAX", 16.0, 16.0, 0.0, 400.0, 48 * _MB, 40),
    "APPLE_M4_MAX": GpuHardwareProfile("APPLE_M4_MAX", 27.0, 27.0, 0.0, 546.0, 48 * _MB, 40),
    "INTEL_PVC_MAX1550": GpuHardwareProfile("INTEL_PVC_MAX1550", 840.0, 420.0, 52.0, 3276.0, 408 * _MB, 128),
    "INTEL_ARC": GpuHardwareProfile("INTEL_ARC", 70.0, 35.0, 0.5, 560.0, 16 * _MB, 32),
    "QUALCOMM_ADRENO": GpuHardwareProfile("QUALCOMM_ADRENO", 18.0, 9.2, 0.0, 135.0, 8 * _MB, 12),
    "ARM_MALI": GpuHardwareProfile("ARM_MALI", 12.0, 6.0, 0.0, 68.0, 4 * _MB, 12),
}

_MATCH_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("H100", "H200"), "H100"),
    (("A100",), "A100"),
    (("B200", "G4", "RTX PRO 6000"), "G4"),
    (("GB10", "DGX SPARK", "SPARK"), "DGX_SPARK"),
    (("L40",), "L4"),
    (("MI300", "MI325", "GFX942"), "MI300X"),
    (("MI250", "MI210", "GFX90A"), "MI250X"),
    (("STRIX HALO", "8060S", "GFX1151", "780M", "890M"), "AMD_STRIX_HALO"),
    (("7900", "RADEON", "GFX1100", "RDNA", "GFX"), "RX7900XTX"),
    (("PVC", "MAX 1550", "MAX 1100", "PONTE VECCHIO", "DATA CENTER GPU MAX"), "INTEL_PVC_MAX1550"),
    (("ARC", "A770", "B580", "INTEL", "XPU"), "INTEL_ARC"),
    (("ADRENO", "SNAPDRAGON", "QUALCOMM"), "QUALCOMM_ADRENO"),
    (("MALI", "IMMORTALIS"), "ARM_MALI"),
    (("V6E", "TRILLIUM"), "TPU_V6E"),
    (("V5E", "V5LITE", "TPU V5"), "TPU_V5E"),
    (("TPU",), "TPU_V6E"),
    (("M4 MAX", "M4_MAX", "M4 ULTRA"), "APPLE_M4_MAX"),
    (("M3 MAX", "M3_MAX", "M3 ULTRA"), "APPLE_M3_MAX"),
    (("APPLE", "MPS"), "APPLE_SILICON"),
)
_TOK_SPLIT = re.compile(r"[^A-Z0-9]+")
_APPLE_TOKS = frozenset({"M1", "M2", "M3", "M4"})

_DEV_PROFILE_CACHE: dict[tuple[str, int], GpuHardwareProfile] = {}
_DEV_CAP_CACHE: dict[int, tuple[int, int]] = {}
_MAC_BRAND_CACHE: str | None = None


def get_macos_cpu_brand() -> str:
    global _MAC_BRAND_CACHE
    if _MAC_BRAND_CACHE is not None: return _MAC_BRAND_CACHE
    if platform.system() == "Darwin":
        try:
            _MAC_BRAND_CACHE = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2).strip()
            return _MAC_BRAND_CACHE
        except Exception:
            pass
    _MAC_BRAND_CACHE = "Apple Silicon"
    return _MAC_BRAND_CACHE


def gpu_profile_for_name(gpu_name: str) -> GpuHardwareProfile:
    """Resolve hardware roofline profile from GPU/TPU/SoC name (1:1 parity with Rust)."""
    u = gpu_name.upper()
    toks = set(_TOK_SPLIT.split(u))
    for keys, prof_key in _MATCH_RULES[:4]:
        if any(k in u for k in keys): return GPU_PROFILES[prof_key]
    if "L4" in toks or "L40" in u: return GPU_PROFILES["L4"]
    if "T4" in toks: return GPU_PROFILES["T4"]
    for keys, prof_key in _MATCH_RULES[5:]:
        if any(k in u for k in keys): return GPU_PROFILES[prof_key]
    if toks & _APPLE_TOKS: return GPU_PROFILES["APPLE_SILICON"]
    return GPU_PROFILES["L4"]


def detect_gpu_profile(device: Any = None) -> GpuHardwareProfile:
    """Cached multi-vendor detection keyed by `(dev_type, idx)` probing only requested device type."""
    dev_type = str(getattr(device, "type", "auto")).lower() if device is not None else "auto"
    idx = device.index if (device is not None and getattr(device, "index", None) is not None) else 0
    cache_key = (dev_type, idx)
    if (hit := _DEV_PROFILE_CACHE.get(cache_key)) is not None: return hit
    prof = GPU_PROFILES["L4"]
    if dev_type in ("auto", "cuda") and torch is not None and torch.cuda.is_available():
        prof = gpu_profile_for_name(torch.cuda.get_device_name(idx))
    elif dev_type in ("auto", "xpu") and torch is not None and hasattr(torch, "xpu") and torch.xpu.is_available():
        prof = gpu_profile_for_name(torch.xpu.get_device_name(idx))
    elif dev_type in ("auto", "mps") and torch is not None and torch.backends.mps.is_available():
        prof = gpu_profile_for_name(get_macos_cpu_brand())
    elif dev_type in ("auto", "tpu"):
        try:
            import jax
            devs = jax.devices()
            if devs and "tpu" in devs[0].platform.lower():
                prof = gpu_profile_for_name(getattr(devs[0], "device_kind", "TPU"))
        except Exception:
            pass
    _DEV_PROFILE_CACHE[cache_key] = prof
    return prof


def get_cached_device_capability(device: Any = None) -> tuple[int, int]:
    idx = device.index if (device is not None and getattr(device, "index", None) is not None) else 0
    if (hit := _DEV_CAP_CACHE.get(idx)) is not None: return hit
    cap = tuple(torch.cuda.get_device_capability(idx)) if (torch is not None and torch.cuda.is_available()) else (8, 9)
    _DEV_CAP_CACHE[idx] = cap; return cap
