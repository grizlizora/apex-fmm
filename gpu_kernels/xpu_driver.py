# SPDX-License-Identifier: MIT
"""Intel XPU Native PyTorch 2.5+ Driver (`W3`, PVC native FP64 + Arc 7x19-bit pure-int32, `<= 115L`)."""

from __future__ import annotations

from typing import Any

import torch
from gpu_governor import GpuHardwareProfile, detect_gpu_profile, select_gpu_ks_levels
from tpu_ozaki_consts import build_tpu_crt_tables, select_tpu_s_primes
from xpu_ozaki_core import amax_tau_np, crt_7x19_int32_limbs, finalize_7x19_f64_cpu, proj_3x18_i8

_XPU_FP64_CACHE: dict[int, bool] = {}


def xpu_has_fp64(device: torch.device | None = None) -> bool:
    """Cached native FP64 probe on Intel XPU (True on PVC Max 1550, False on Consumer Arc)."""
    idx = device.index if (device is not None and device.index is not None) else 0
    if (hit := _XPU_FP64_CACHE.get(idx)) is not None:
        return hit
    has64 = bool(getattr(torch.xpu.get_device_properties(idx), "has_fp64", False)) if (hasattr(torch, "xpu") and torch.xpu.is_available()) else False
    _XPU_FP64_CACHE[idx] = has64
    return has64


def _xpu_tel(mode_used: str, backend: str, lvl: int = 0, s_primes: int = 0, ws: int = 0) -> dict[str, Any]:
    return {
        "mode_used": mode_used, "num_primes": s_primes, "ks_levels": lvl, "governor_recommended_levels": lvl,
        "cob_fused": False, "outlier_gate_active": False, "freivalds_checked": False,
        "freivalds_initial_passed": False, "freivalds_passed": False, "freivalds_repaired_rows": 0,
        "peak_workspace_bytes": ws, "execution_backend": backend,
    }


def _validate_xpu_pair(a: torch.Tensor, b: torch.Tensor) -> tuple[int, int, int]:
    if a.ndim != 2 or b.ndim != 2 or a.size(1) != b.size(0) or a.dtype != b.dtype or a.device != b.device:
        raise ValueError("XPU driver requires compatible 2D tensors with matching dtype and device")
    return a.size(0), a.size(1), b.size(1)


def xpu_lp_matmul(
    a: torch.Tensor, b: torch.Tensor, profile: GpuHardwareProfile | None = None, force_ks1: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Governor-gated Intel XPU BF16/FP16/FP32 GEMM (`dense_decode`, `zero_regret`, or `KS-1` + peeling)."""
    m, k, n = _validate_xpu_pair(a, b)
    dt_map = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}
    if a.dtype not in dt_map:
        raise ValueError(f"xpu_lp_matmul supports float16/bfloat16/float32 only, got {a.dtype}")
    backend, dt = ("xpu" if a.device.type == "xpu" else a.device.type), dt_map[a.dtype]
    if m <= 32 or min(m, n, k) < 24:
        return torch.matmul(a, b), _xpu_tel("dense_decode_fallback", backend)
    prof = profile if profile is not None else detect_gpu_profile(a.device)
    if not force_ks1 and select_gpu_ks_levels(m, n, k, dtype=dt, profile=prof, enable_2lvl=False) == 0:
        return torch.matmul(a, b), _xpu_tel("governor_dense_zero_regret", backend)
    if not bool((torch.isfinite(a).all() & torch.isfinite(b).all()).item()):
        return torch.matmul(a, b), _xpu_tel("nonfinite_dense_fallback", backend)
    cm, cn, ck = m - (m & 1), n - (n & 1), k - (k & 1)
    hm, hn, hk = cm // 2, cn // 2, ck // 2
    ac, bc = a[:cm, :ck], b[:ck, :cn]
    ta, tb = ac[hm:, hk:] - ac[hm:, :hk], bc[hk:, hn:] - bc[hk:, :hn]
    at0, at1, at2, at3 = ac[:hm, :hk], ac[:hm, hk:] + ta, ta, ac[:hm, hk:] + ac[hm:, hk:]
    bt0, bt1, bt2, bt3 = bc[:hk, :hn], bc[:hk, hn:] + tb, tb, bc[:hk, hn:] + bc[hk:, hn:]
    p0, p1, p2, p3 = torch.matmul(at3, bt3), torch.matmul(at2, bt2), torch.matmul(at1, bt1), torch.matmul(at0, bt0)
    p4, p5, p6 = torch.matmul(at1 - at2, bt3 - bt1), torch.matmul(at1 - at0, bt1 - bt2), torch.matmul(at3 - at1, bt1 - bt0)
    y0, y1, y2, y3 = p3 + p4, p2 + p4 - p5 + p6, p1 + p6, p0 - p5
    c1 = y1 - y2
    c = torch.empty((m, n), dtype=a.dtype, device=a.device)
    c[:hm, :hn], c[:hm, hn:cn], c[hm:cm, :hn], c[hm:cm, hn:cn] = y0, c1, y3 - y1, y3 - c1
    if ck < k: c[:cm, :cn] += torch.matmul(a[:cm, ck:], b[ck:, :cn])
    if cn < n: c[:cm, cn:] = torch.matmul(a[:cm, :], b[:, cn:])
    if cm < m: c[cm:, :] = torch.matmul(a[cm:, :], b)
    ws = (7 * hm * hn + 4 * (hm * hk + hk * hn)) * a.element_size()
    return c, _xpu_tel("hybrid_iib_exact_ks1_xpu", backend, lvl=1, ws=ws)


def xpu_ozaki_matmul_f64(
    a: torch.Tensor, b: torch.Tensor, s_primes: int | None = None,
    enable_outlier: bool = False, mm_device: torch.device | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Intel XPU FP64 GEMM: native on PVC (`has_fp64=True`), 7x19-bit pure-`int32` Ozaki-II on Arc."""
    m, k, n = _validate_xpu_pair(a, b)
    if mm_device is None and a.device.type == "xpu" and xpu_has_fp64(a.device):
        return torch.matmul(a, b), _xpu_tel("xpu_pvc_native_fp64", "xpu")
    a_np = a.detach().to("cpu").to(torch.float64).numpy()
    b_np = b.detach().to("cpu").to(torch.float64).numpy()
    if not (bool(torch.isfinite(torch.from_numpy(a_np)).all()) and bool(torch.isfinite(torch.from_numpy(b_np)).all())):
        out_nf = torch.from_numpy(a_np @ b_np)
        if a.device.type == "xpu" and a.dtype != torch.float64: out_nf = out_nf.to(dtype=a.dtype).to(a.device)
        elif a.device.type != "xpu": out_nf = out_nf.to(device=a.device, dtype=a.dtype)
        return out_nf, _xpu_tel("nonfinite_dense_fallback", out_nf.device.type)
    sp = select_tpu_s_primes(k) if s_primes is None else s_primes
    tbl = build_tpu_crt_tables(sp)
    row_s, row_sh, tau_a = amax_tau_np(a_np, 1, enable_outlier, tbl.half_log2_m_half)
    col_s, col_sh, tau_b = amax_tau_np(b_np, 0, enable_outlier, tbl.half_log2_m_half)
    dev = mm_device if mm_device is not None else a.device
    min_dim = 24 if dev.type == "xpu" else 8
    pm, pn, pk = max(min_dim, ((m + 7) // 8) * 8), max(min_dim, ((n + 7) // 8) * 8), max(min_dim, ((k + 7) // 8) * 8)
    a_i8 = torch.from_numpy(proj_3x18_i8(a_np, row_sh, tau_a, 1, tbl, pm, pk))
    b_i8 = torch.from_numpy(proj_3x18_i8(b_np, col_sh, tau_b, 0, tbl, pk, pn))
    u_cpu, is_neg_cpu = crt_7x19_int32_limbs(a_i8, b_i8, m, n, tbl, dev)
    val = finalize_7x19_f64_cpu(u_cpu, is_neg_cpu, row_s, col_s, tbl, a_np, b_np, tau_a, tau_b, enable_outlier)
    out_t = torch.from_numpy(val)
    if a.device.type == "xpu" and a.dtype != torch.float64:
        out_t = out_t.to(dtype=a.dtype).to(a.device)
    elif a.device.type != "xpu":
        out_t = out_t.to(device=a.device, dtype=a.dtype)
    return out_t, _xpu_tel("xpu_arc_ozaki_7x19", out_t.device.type, s_primes=sp, ws=sp * (pm * pk + pk * pn) + 7 * m * n * 4)


def xpu_matmul_dispatch(
    a: torch.Tensor, b: torch.Tensor, mode: str = "ozaki_ks_wrap",
    enable_outlier: bool = False, force_primes: int | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if a.dtype == torch.float64 or (mode == "ozaki_ks_wrap" and a.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        return xpu_ozaki_matmul_f64(a, b, s_primes=force_primes, enable_outlier=enable_outlier)
    return xpu_lp_matmul(a, b)
