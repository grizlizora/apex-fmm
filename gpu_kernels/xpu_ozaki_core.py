# SPDX-License-Identifier: MIT
"""Intel XPU Arc 7x19-bit Pure-`int32` Ozaki-II Core (split from `xpu_driver.py` for `K1 <= 115L`)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

_M19, _M14, _DBL_MAX = (1 << 19) - 1, (1 << 14) - 1, float(np.finfo(np.float64).max)


def amax_tau_np(x: np.ndarray, axis: int, enable_outlier: bool, half_log2_m: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute Blue/LAPACK-scaled l2-clamped shift, scale, and 256-sample outlier threshold on CPU float64."""
    ax = np.abs(x)
    raw_max = np.max(ax, axis=axis)
    safe_m = np.where(raw_max > 0.0, raw_max, 1.0)
    u = ax / (safe_m[:, None] if axis == 1 else safe_m[None, :])
    log2_l2 = np.log2(safe_m) + 0.5 * np.log2(np.maximum(np.sum(u * u, axis=axis), 1.0))
    n_len, inner_k = raw_max.shape[0], x.shape[axis]
    idx = np.arange(n_len)
    k0, k1 = (idx * 131) % inner_k, (idx * 131 + (inner_k // 2)) % inner_k
    s_all = np.abs(np.concatenate([x[idx, k0], x[idx, k1]] if axis == 1 else [x[k0, idx], x[k1, idx]]))
    cnt = min(2 * n_len, 256)
    sv = np.sort(s_all[(np.arange(cnt) * (2 * n_len)) // cnt])
    q95, g_max = float(sv[int(0.95 * (cnt - 1))]), float(np.max(raw_max))
    tau = 2.0 * q95 if (enable_outlier and q95 > 0.0 and g_max > 12.0 * q95 and int(np.sum(sv > 2.0 * q95)) <= 0.01 * cnt) else _DBL_MAX
    cm = np.minimum(raw_max, tau)
    safe_cm = np.where(cm > 0.0, cm, 1.0)
    log2_l2_eff = np.where(raw_max > tau, np.minimum(log2_l2, np.log2(safe_cm) + 0.5 * np.log2(float(inner_k))), log2_l2)
    sig_raw = np.minimum(np.floor(half_log2_m - log2_l2_eff), 52.0 - np.floor(np.log2(safe_cm)))
    is_zero = raw_max == 0.0
    sigma = np.where(is_zero, 0.0, sig_raw)
    return np.where(is_zero, 0.0, np.exp2(52.0 - sigma)), sigma, tau


def proj_3x18_i8(x: np.ndarray, sigma: np.ndarray, tau: float, axis: int, tbl: Any, pm: int, pn: int) -> np.ndarray:
    """Bit-exact 3x18-bit float32 Barrett projection padded to align=8 (`(s, pm, pn)` int8)."""
    sh = (sigma[:, None] if axis == 1 else sigma[None, :]).astype(np.int32)
    iv = np.rint(np.ldexp(np.clip(x, -tau, tau), sh))
    neg, mag = iv < 0.0, np.abs(iv)
    c2 = np.floor(mag * (1.0 / 68719476736.0))
    rem36 = mag - c2 * 68719476736.0
    c1 = np.floor(rem36 * (1.0 / 262144.0))
    c0, c1, c2 = (rem36 - c1 * 262144.0).astype(np.float32), c1.astype(np.float32), c2.astype(np.float32)
    p, inv_p = tbl.p_f32[:, None, None], tbl.inv_p_f32[:, None, None]
    r0, r1, r2 = c0[None] - np.rint(c0[None] * inv_p) * p, c1[None] - np.rint(c1[None] * inv_p) * p, c2[None] - np.rint(c2[None] * inv_p) * p
    comb = r0 + r1 * tbl.p18_f32[:, None, None] + r2 * tbl.p36_f32[:, None, None]
    rem = comb - np.rint(comb * inv_p) * p
    out = np.zeros((tbl.s_primes, pm, pn), dtype=np.int8)
    out[:, : x.shape[0], : x.shape[1]] = np.where(neg[None], -rem, rem).astype(np.int8)
    return out


def crt_7x19_int32_limbs(a_i8: torch.Tensor, b_i8: torch.Tensor, m: int, n: int, tbl: Any, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-prime `int8->int32` GEMM + carry-free 7x19-bit pure-`int32` limbs on `dev` (0 float64 on Arc!)."""
    acc = [torch.zeros((m, n), dtype=torch.int32, device=dev) for _ in range(7)]
    q_t = torch.from_numpy(tbl.q_limbs).to(dev)
    for i in range(tbl.s_primes):
        ai, bi = a_i8[i].to(dev), b_i8[i].to(dev)
        c_p = (torch._int_mm(ai, bi) if dev.type == "xpu" else torch.matmul(ai.to(torch.int32), bi.to(torch.int32)))[:m, :n]
        p, inv_p, yf, p16y = float(tbl.p_f32[i]), float(tbl.inv_p_f32[i]), float(tbl.y_f32[i]), float(tbl.p16_y_f32[i])
        lo16, hi16 = (c_p & 0xFFFF).to(torch.float32), (c_p >> 16).to(torch.float32)
        comb = (lo16 - torch.round(lo16 * inv_p) * p) * yf + (hi16 - torch.round(hi16 * inv_p) * p) * p16y
        rem = (comb - torch.round(comb * inv_p) * p).to(torch.int32)
        for k in range(7):
            acc[k].add_(rem * q_t[i, k])
    limbs, carry = [], 0
    for k in range(6):
        v = acc[k] + carry; limbs.append(v & _M19); carry = v >> 19
    limbs.append((acc[6] + carry) & _M14)
    is_neg = (limbs[6] & (1 << 13)) != 0
    neg_l, nc = [], 1
    for k in range(6):
        nv = (_M19 - limbs[k]) + nc; neg_l.append(nv & _M19); nc = nv >> 19
    neg_l.append(((_M14 - limbs[6]) + nc) & _M14)
    u_stack = torch.stack([torch.where(is_neg, neg_l[k], limbs[k]) for k in range(7)], dim=0)
    return u_stack.to("cpu"), is_neg.to("cpu")


def finalize_7x19_f64_cpu(
    u_cpu: torch.Tensor, is_neg_cpu: torch.Tensor, row_s: np.ndarray, col_s: np.ndarray, tbl: Any,
    a_np: np.ndarray, b_np: np.ndarray, tau_a: float, tau_b: float, enable_outlier: bool,
) -> np.ndarray:
    """3-group float64 FastTwoSum (`52+38+38` bits exact) + unscale + optional exact outlier add."""
    u = u_cpu.numpy().astype(np.float64)
    g2 = (u[6] * 274877906944.0 + u[5] * 524288.0 + u[4]) * 75557863725914323419136.0
    g1, g0 = (u[3] * 524288.0 + u[2]) * 274877906944.0, u[1] * 524288.0 + u[0]
    s1 = g2 + g1; e1 = (g2 - s1) + g1; x_hi = s1 + g0; x_lo = e1 + ((s1 - x_hi) + g0)
    mag_val = x_hi * tbl.m_hi_s + (x_hi * tbl.m_lo_s + x_lo * tbl.m_hi_s)
    val = np.where(is_neg_cpu.numpy(), -mag_val, mag_val) * row_s[:, None] * col_s[None, :]
    if enable_outlier:
        a_diff, b_diff = a_np - np.clip(a_np, -tau_a, tau_a), b_np - np.clip(b_np, -tau_b, tau_b)
        ra, ca = np.nonzero(a_diff != 0.0)
        if ra.size > 0: np.add.at(val, ra, a_diff[ra, ca][:, None] * b_np[ca, :])
        rb, cb = np.nonzero(b_diff != 0.0)
        if rb.size > 0: np.add.at(val, (slice(None), cb), np.clip(a_np[:, rb], -tau_a, tau_a) * b_diff[rb, cb][None, :])
    return val
