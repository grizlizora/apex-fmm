# SPDX-License-Identifier: MIT
"""Triton Outlier Split (`M4`) + Governor-Gated Hybrid II-B Exact 1-Level BF16 KS-Strassen (`W2`, `M5`)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from gpu_governor import GpuHardwareProfile, detect_gpu_profile, select_gpu_ks_levels


@triton.jit
def soft_clamp_outlier_kernel(
    x_ptr, smooth_ptr, out_ptr, flag_ptr, n_elements, tau, BLOCK: tl.constexpr,
):
    """Single-pass soft-clamping: emits zero atomic traffic when block has no outliers (`M4`)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    clamped = tl.maximum(tl.minimum(x, tau), -tau)
    diff = x - clamped
    tl.store(smooth_ptr + offs, clamped, mask=mask)
    tl.store(out_ptr + offs, diff, mask=mask)
    has_out = tl.sum((diff != 0.0).to(tl.int32), axis=0)
    if has_out > 0:
        tl.atomic_add(flag_ptr, has_out)


def triton_soft_clamp_split(x: torch.Tensor, tau: float) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Run single-pass Triton soft-clamping split on GPU."""
    xc = x.contiguous()
    smooth = torch.empty_like(xc)
    out = torch.empty_like(xc)
    flag = torch.zeros(1, dtype=torch.int32, device=xc.device)
    n = xc.numel()
    soft_clamp_outlier_kernel[(triton.cdiv(n, 1024),)](xc, smooth, out, flag, n, float(tau), BLOCK=1024)
    return smooth, out, int(flag.item())


def _bc_4(q00: torch.Tensor, q01: torch.Tensor, q10: torch.Tensor, q11: torch.Tensor):
    t = q11 - q10
    return q00, q01 + t, t, q01 + q11


def _ibc_4(y0: torch.Tensor, y1: torch.Tensor, y2: torch.Tensor, y3: torch.Tensor):
    c1 = y1 - y2
    return y0, c1, y3 - y1, y3 - c1


def hybrid_iib_exact_ks1_gpu(
    a: torch.Tensor, b: torch.Tensor,
    profile: GpuHardwareProfile | None = None, force_ks1: bool = False,
) -> tuple[torch.Tensor, str]:
    """Hybrid II-B BF16/FP16/FP32 KS-1 + 3-Strip Peeling gated by cached Knee-Point Governor (`W2`/`W3`)."""
    if a.ndim != 2 or b.ndim != 2 or a.size(1) != b.size(0) or a.dtype != b.dtype or a.device != b.device:
        raise ValueError("hybrid_iib_exact_ks1_gpu requires compatible 2D tensors with matching dtype and device")
    dt_map = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}
    if a.dtype not in dt_map:
        raise ValueError(f"hybrid_iib_exact_ks1_gpu supports fp16/bf16/fp32 only, got {a.dtype}")
    m, k, n = a.size(0), a.size(1), b.size(1)
    if m <= 32:
        return torch.matmul(a, b), "dense_decode_fallback"
    prof = profile if profile is not None else detect_gpu_profile(a.device)
    if not force_ks1 and select_gpu_ks_levels(m, n, k, dtype=dt_map[a.dtype], profile=prof, enable_2lvl=False) == 0:
        return torch.matmul(a, b), "governor_dense_zero_regret"
    if not bool((torch.isfinite(a).all() & torch.isfinite(b).all()).item()):
        return torch.matmul(a, b), "nonfinite_dense_fallback"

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
    return c, "hybrid_iib_exact_ks1_gpu"
