# SPDX-License-Identifier: MIT
"""In-Process Hardware Capabilities & Multi-Vendor Backend Probe (`<= 80L`, 0% HTTP/MCP)."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any

import torch

from apex_fmm import _apex_fmm_rs as rs
from apex_fmm.contracts import detect_device

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _probe_c_abi() -> dict[str, Any]:
    ext = {"Darwin": "dylib", "Windows": "dll"}.get(platform.system(), "so")
    prefix = "" if platform.system() == "Windows" else "lib"
    for profile in ("release", "debug"):
        cand = _REPO_ROOT / "target" / profile / f"{prefix}apex_fmm_core.{ext}"
        if cand.is_file():
            return {"available": True, "path": str(cand)}
    return {"available": False, "path": None}


def _probe_tpu_jax() -> bool:
    try:
        import jax
        return any("tpu" in d.platform.lower() for d in jax.devices())
    except Exception:
        return False


def build_capabilities(device: str = "auto") -> dict[str, Any]:
    """Return engine capabilities, detected hardware profile, available backends, C ABI & wgpu info."""
    dev = detect_device(device)
    is_hip = bool(getattr(torch.version, "hip", None))
    cuda_ok = bool(torch.cuda.is_available())
    wgpu_info = rs.wgpu_adapter_info()
    return {
        "engine": "apex-fmm",
        "version": "0.1.0",
        "architectures": ["ozaki_ks_wrap", "hybrid_iib_ks1"],
        "interfaces": ["pytorch_dlpack", "jax_tpu", "c_abi_blas", "rust_core", "wgpu_compute", "cli"],
        "device": dev.__dict__,
        "backends": {
            "cuda": cuda_ok and not is_hip,
            "rocm": cuda_ok and is_hip,
            "tpu_jax": _probe_tpu_jax(),
            "mps": bool(torch.backends.mps.is_available()),
            "xpu": bool(hasattr(torch, "xpu") and torch.xpu.is_available()),
            "wgpu": wgpu_info is not None,
            "cpu_rust": True,
        },
        "c_abi": _probe_c_abi(),
        "wgpu": {
            "available": wgpu_info is not None,
            "adapter": wgpu_info[0] if wgpu_info else None,
            "backend": wgpu_info[1] if wgpu_info else None,
        },
        "hard_no_go_enforced": [
            "bf16_fp8_apa_border_rank",
            "alphaevolve_4x4_48_in_hybrid_i",
            "plain_fp64_crt_inverse",
            "fmm_on_llm_decode_m_le_32",
        ],
    }
