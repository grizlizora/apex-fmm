# SPDX-License-Identifier: MIT
"""Protocol 2: `torch.ops.apex_fmm.matmul` + Universal Multi-Vendor Dispatch (`W3`, `<= 95L`)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from apex_fmm import _apex_fmm_rs as rs
from apex_fmm._gpu_dispatch import (
    fast_tel, pop_last_fallback_reason, try_cuda_or_rocm_dispatch,
    try_mps_dispatch, try_wgpu_dispatch, try_xpu_dispatch,
)
from apex_fmm.contracts import AblationFlags

_DEFAULT_FLAGS = AblationFlags()


def _validate_2d(a: torch.Tensor, b: torch.Tensor) -> tuple[int, int, int]:
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"Expected 2D tensors, got {tuple(a.shape)} and {tuple(b.shape)}")
    if a.size(1) != b.size(0):
        raise ValueError(f"Inner dim mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")
    return a.size(0), b.size(1), a.size(1)


def to_cpu_f64_dlpack(t: torch.Tensor) -> np.ndarray:
    """MPS/Arc-safe zero-copy DLPack view into contiguous float64 NumPy buffer (`D4`)."""
    t_cpu = t.detach() if t.device.type == "cpu" else t.detach().to("cpu")
    t_f64 = t_cpu if t_cpu.dtype == torch.float64 else t_cpu.to(torch.float64)
    return np.from_dlpack(t_f64.contiguous())


def apex_matmul(
    a: torch.Tensor, b: torch.Tensor, mode: str = "ozaki_ks_wrap",
    flags: AblationFlags | None = None, use_wgpu: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run APEX-FMM matmul across CUDA / ROCm / MPS / XPU / wgpu / CPU with validated fast-path."""
    m, n, k = _validate_2d(a, b)
    if use_wgpu and a.dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16) and b.dtype == a.dtype:
        if (res := try_wgpu_dispatch(a, b)) is not None:
            return res
    if mode == "hybrid_iib" and m <= 32:
        return torch.matmul(a, b), fast_tel("dense_decode_fallback", a.device.type)
    cfg = _DEFAULT_FLAGS if flags is None else flags

    dev_type = a.device.type
    if dev_type == "cuda" and b.device.type == "cuda":
        if (res := try_cuda_or_rocm_dispatch(a, b, mode, cfg)) is not None:
            return res
    elif dev_type == "mps" and b.device.type == "mps":
        if (res := try_mps_dispatch(a, b, mode)) is not None:
            return res
    elif dev_type == "xpu" and b.device.type == "xpu":
        if (res := try_xpu_dispatch(a, b, mode, cfg)) is not None:
            return res

    fb_reason = pop_last_fallback_reason()
    orig_device, orig_dtype = a.device, a.dtype
    a_np, b_np = to_cpu_f64_dlpack(a), to_cpu_f64_dlpack(b)
    if mode == "hybrid_iib":
        raw_bytes, tel = rs.hybrid_iib_ks1_matmul(a_np, b_np, m, n, k, cfg.enable_dynamic_peeling)
    else:
        raw_bytes, tel = rs.ozaki_ks_wrap_matmul(
            a_np, b_np, m, n, k, cfg.enable_diagonal_scaling, cfg.enable_outlier_split,
            cfg.enable_cob_fusion, cfg.enable_dynamic_peeling, cfg.enable_ks_2lvl,
            cfg.enable_freivalds, cfg.force_primes, cfg.seed,
        )
    out_cpu = torch.from_dlpack(np.frombuffer(raw_bytes, dtype=np.float64).reshape(m, n).copy())
    # Cast on CPU before moving back to MPS/XPU so float64 never hits Metal or Consumer Arc!
    if orig_device.type in ("mps", "xpu"):
        out_t = out_cpu.to(dtype=orig_dtype).to(device=orig_device)
    else:
        out_t = out_cpu.to(device=orig_device, dtype=orig_dtype)
    tel_dict = dict(tel)
    tel_dict["execution_backend"] = "cpu"
    if fb_reason:
        tel_dict["fallback_reason"] = fb_reason
    return out_t, tel_dict


def complex128_ozaki_matmul(
    a: torch.Tensor, b: torch.Tensor, flags: AblationFlags | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """3-mult Gauss complex GEMM backed by Ozaki-KS-Wrap for Quantum FP64/C128."""
    ar, ai, br, bi = a.real.contiguous(), a.imag.contiguous(), b.real.contiguous(), b.imag.contiguous()
    p1, tel = apex_matmul(ar, br, mode="ozaki_ks_wrap", flags=flags)
    p2, _ = apex_matmul(ai, bi, mode="ozaki_ks_wrap", flags=flags)
    p3, _ = apex_matmul(ar + ai, br + bi, mode="ozaki_ks_wrap", flags=flags)
    return torch.complex(p1 - p2, p3 - p1 - p2), tel


@torch.library.custom_op("apex_fmm::matmul", mutates_args=())
def _torch_op_matmul(
    a: torch.Tensor, b: torch.Tensor, mode: str = "ozaki_ks_wrap", device: str = "auto",
) -> torch.Tensor:
    return apex_matmul(a, b, mode=mode, use_wgpu=(device.lower() == "wgpu"))[0]


@_torch_op_matmul.register_fake
def _torch_op_matmul_fake(
    a: torch.Tensor, b: torch.Tensor, mode: str = "ozaki_ks_wrap", device: str = "auto",
) -> torch.Tensor:
    m, n, _ = _validate_2d(a, b)
    return torch.empty((m, n), device=a.device, dtype=a.dtype)
