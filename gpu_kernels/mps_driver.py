# SPDX-License-Identifier: MIT
"""First-Class Apple Silicon MPS Driver (`W2`, `<= 115L`): Live FP32/FP16/BF16 + Honest FP64 Policy."""

from __future__ import annotations

from typing import Any

import torch
from gpu_governor import GpuHardwareProfile, detect_gpu_profile, select_gpu_ks_levels


def _bc_4(q00: torch.Tensor, q01: torch.Tensor, q10: torch.Tensor, q11: torch.Tensor):
    t = q11 - q10
    return q00, q01 + t, t, q01 + q11


def _ibc_4(y0: torch.Tensor, y1: torch.Tensor, y2: torch.Tensor, y3: torch.Tensor):
    c1 = y1 - y2
    return y0, c1, y3 - y1, y3 - c1


def _mps_tel(mode_used: str, lvl: int, ws: int = 0) -> dict[str, Any]:
    return {
        "mode_used": mode_used,
        "num_primes": 0,
        "ks_levels": lvl,
        "governor_recommended_levels": lvl,
        "cob_fused": False,
        "outlier_gate_active": False,
        "freivalds_checked": False,
        "freivalds_initial_passed": False,
        "freivalds_passed": False,
        "freivalds_repaired_rows": 0,
        "peak_workspace_bytes": ws,
        "execution_backend": "mps",
    }


def _dtype_key(dt: torch.dtype) -> str:
    if dt == torch.float32:
        return "fp32"
    if dt == torch.float16:
        return "fp16"
    if dt == torch.bfloat16:
        return "bf16"
    raise ValueError(f"MPS supports float16/bfloat16/float32 only (got {dt}; FP64 runs on CPU AMX)")


def mps_matmul(
    a: torch.Tensor, b: torch.Tensor, mode: str = "hybrid_iib",
    profile: GpuHardwareProfile | None = None, force_ks1: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Execute FP32/FP16/BF16 GEMM natively on Apple Silicon MPS (`W2`):
    - `m <= 32` or `min(m, n, k) < 24` -> `dense_decode_fallback`
    - Governor `ks == 0` (and not `force_ks1`) -> `governor_dense_zero_regret`
    - Governor `ks >= 1` (above N* ~ 8192) or `force_ks1=True` -> exact 1-level KS + 3-strip peeling.
    """
    _ = mode
    if a.ndim != 2 or b.ndim != 2 or a.size(1) != b.size(0) or a.dtype != b.dtype or a.device != b.device:
        raise ValueError("mps_matmul requires compatible 2D tensors with matching dtype and device")
    dt = _dtype_key(a.dtype)
    m, k, n = a.size(0), a.size(1), b.size(1)
    if m <= 32 or min(m, n, k) < 24:
        return torch.matmul(a, b), _mps_tel("dense_decode_fallback", 0)

    prof = profile if profile is not None else detect_gpu_profile(a.device)
    lvl = select_gpu_ks_levels(m, n, k, dtype=dt, profile=prof, enable_2lvl=False)
    if lvl == 0 and not force_ks1:
        return torch.matmul(a, b), _mps_tel("governor_dense_zero_regret", 0)
    if not bool((torch.isfinite(a).all() & torch.isfinite(b).all()).item()):
        return torch.matmul(a, b), _mps_tel("nonfinite_dense_fallback", 0)

    cm, cn, ck = m - (m & 1), n - (n & 1), k - (k & 1)
    hm, hn, hk = cm // 2, cn // 2, ck // 2
    ac, bc = a[:cm, :ck], b[:ck, :cn]
    at0, at1, at2, at3 = _bc_4(ac[:hm, :hk], ac[:hm, hk:], ac[hm:, :hk], ac[hm:, hk:])
    bt0, bt1, bt2, bt3 = _bc_4(bc[:hk, :hn], bc[:hk, hn:], bc[hk:, :hn], bc[hk:, hn:])

    p0 = torch.matmul(at3, bt3)
    p1 = torch.matmul(at2, bt2)
    p2 = torch.matmul(at1, bt1)
    p3 = torch.matmul(at0, bt0)
    p4 = torch.matmul(at1 - at2, bt3 - bt1)
    p5 = torch.matmul(at1 - at0, bt1 - bt2)
    p6 = torch.matmul(at3 - at1, bt1 - bt0)

    c00, c01, c10, c11 = _ibc_4(p3 + p4, p2 + p4 - p5 + p6, p1 + p6, p0 - p5)
    c = torch.empty((m, n), dtype=a.dtype, device=a.device)
    c[:hm, :hn], c[:hm, hn:cn], c[hm:cm, :hn], c[hm:cm, hn:cn] = c00, c01, c10, c11
    if ck < k:
        c[:cm, :cn] += torch.matmul(a[:cm, ck:], b[ck:, :cn])
    if cn < n:
        c[:cm, cn:] = torch.matmul(a[:cm, :], b[:, cn:])
    if cm < m:
        c[cm:, :] = torch.matmul(a[cm:, :], b)
    ws = (7 * hm * hn + 4 * (hm * hk + hk * hn)) * a.element_size()
    return c, _mps_tel("hybrid_iib_exact_ks1_mps", 1, ws=ws)
