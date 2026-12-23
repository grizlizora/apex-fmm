# SPDX-License-Identifier: MIT
"""Zero-Host-Sync Dual JAX/NumPy TPU Ozaki-II Engine (`7x19-bit` pure-`int32` CRT, `Precision.HIGHEST`, `<= 135L`)."""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
from gpu_governor import GpuHardwareProfile, select_gpu_ks_levels
from tpu_ozaki_consts import build_tpu_crt_tables, select_tpu_s_primes

try:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    HAS_JAX, XP = True, jnp
except ImportError:
    jax = jnp = None  # type: ignore[assignment]
    HAS_JAX, XP = False, np

_DBL_MAX = float(np.finfo(np.float64).max)
_M19, _M14 = (1 << 19) - 1, (1 << 14) - 1


def _batched_int8_mm(a_i8: Any, b_i8: Any) -> Any:
    return jax.lax.dot_general(a_i8, b_i8, (((2,), (1,)), ((0,), (0,))), precision=jax.lax.Precision.HIGHEST, preferred_element_type=jnp.int32) if HAS_JAX else np.matmul(a_i8.astype(np.int32), b_i8.astype(np.int32))
def _dense_f64_mm(a64: Any, b64: Any) -> Any:
    return jnp.matmul(a64, b64, precision=jax.lax.Precision.HIGHEST) if HAS_JAX else np.matmul(a64, b64)
def _amax_tau_shift(x: Any, axis: int, enable_outlier: bool, half_log2_m_half: float) -> tuple[Any, Any, Any]:
    ax = XP.abs(x); raw_max = XP.max(ax, axis=axis); safe_m = XP.where(raw_max > 0.0, raw_max, 1.0)
    u = ax / (safe_m[:, None] if axis == 1 else safe_m[None, :])
    log2_l2 = XP.log2(safe_m) + 0.5 * XP.log2(XP.maximum(XP.sum(u * u, axis=axis), 1.0))
    n_len, inner_k, i_idx = raw_max.shape[0], x.shape[axis], XP.arange(raw_max.shape[0])
    k0, k1 = (i_idx * 131) % inner_k, (i_idx * 131 + (inner_k // 2)) % inner_k
    s_all = XP.abs(XP.concatenate([x[i_idx, k0], x[i_idx, k1]] if axis == 1 else [x[k0, i_idx], x[k1, i_idx]]))
    cnt = min(2 * n_len, 256)
    sv = XP.sort(s_all[(XP.arange(cnt) * (2 * n_len)) // cnt])
    q95, g_max, gt = sv[int(0.95 * (cnt - 1))], XP.max(raw_max), XP.sum(sv > 2.0 * sv[int(0.95 * (cnt - 1))])
    tau = XP.where((q95 > 0.0) & (g_max > 12.0 * q95) & (gt <= 0.01 * cnt), 2.0 * q95, _DBL_MAX) if enable_outlier else XP.asarray(_DBL_MAX, dtype=XP.float64)
    cm = XP.minimum(raw_max, tau); safe_cm = XP.where(cm > 0.0, cm, 1.0)
    log2_l2_eff = XP.where(raw_max > tau, XP.minimum(log2_l2, XP.log2(safe_cm) + 0.5 * np.log2(float(inner_k))), log2_l2)
    sig_raw = XP.minimum(XP.floor(half_log2_m_half - log2_l2_eff), 52.0 - XP.floor(XP.log2(safe_cm)))
    is_zero = raw_max == 0.0; sigma = XP.where(is_zero, 0.0, sig_raw)
    return XP.where(is_zero, 0.0, XP.exp2(52.0 - sigma)), sigma, tau
def _proj_i8(x: Any, sigma: Any, tau: Any, axis: int, tbl: Any) -> Any:
    """Bit-exact 3x18-bit `float32` Barrett projection (`x - rint(x*inv_p)*p`, 0 `%`, 0 `int64`)."""
    iv = XP.rint(XP.ldexp(XP.clip(x, -tau, tau), (sigma[:, None] if axis == 1 else sigma[None, :]).astype(XP.int32)))
    neg, mag = iv < 0.0, XP.abs(iv); c2 = XP.floor(mag * (1.0 / 68719476736.0)); rem36 = mag - c2 * 68719476736.0; c1 = XP.floor(rem36 * (1.0 / 262144.0))
    c0, c1, c2 = (rem36 - c1 * 262144.0).astype(XP.float32), c1.astype(XP.float32), c2.astype(XP.float32)
    p, inv_p = XP.asarray(tbl.p_f32)[:, None, None], XP.asarray(tbl.inv_p_f32)[:, None, None]
    r0, r1, r2 = c0[None] - XP.rint(c0[None] * inv_p) * p, c1[None] - XP.rint(c1[None] * inv_p) * p, c2[None] - XP.rint(c2[None] * inv_p) * p
    comb = r0 + r1 * XP.asarray(tbl.p18_f32)[:, None, None] + r2 * XP.asarray(tbl.p36_f32)[:, None, None]
    return XP.where(neg[None], -(comb - XP.rint(comb * inv_p) * p), comb - XP.rint(comb * inv_p) * p).astype(XP.int8)


def _crt_7x19_f64(c_i32: Any, row_s: Any, col_s: Any, tbl: Any) -> Any:
    """7x19-bit carry-free pure-`int32` Q0.128 Wraparound CRT (`lax.fori_loop` fused under JAX)."""
    m, n = c_i32.shape[1], c_i32.shape[2]
    p_a, inv_p_a, y_a, p16y_a, q_a = XP.asarray(tbl.p_f32), XP.asarray(tbl.inv_p_f32), XP.asarray(tbl.y_f32), XP.asarray(tbl.p16_y_f32), XP.asarray(tbl.q_limbs)
    def _step(i: int, acc: Any) -> Any:
        r_raw, p, inv_p, yf, p16y = c_i32[i], p_a[i], inv_p_a[i], y_a[i], p16y_a[i]
        lo16, hi16 = (r_raw & 0xFFFF).astype(XP.float32), (r_raw >> 16).astype(XP.float32)
        comb = (lo16 - XP.rint(lo16 * inv_p) * p) * yf + (hi16 - XP.rint(hi16 * inv_p) * p) * p16y
        rem = (comb - XP.rint(comb * inv_p) * p).astype(XP.int32)
        return acc + rem[None, :, :] * q_a[i, :, None, None]
    acc0 = XP.zeros((7, m, n), dtype=XP.int32)
    acc = jax.lax.fori_loop(0, tbl.s_primes, _step, acc0) if HAS_JAX else functools.reduce(lambda a, i: _step(i, a), range(tbl.s_primes), acc0)
    if HAS_JAX:
        def _carry_step(k: int, st: tuple[Any, Any]) -> tuple[Any, Any]:
            arr, cy = st; v = arr[k] + cy
            return arr.at[k].set(v & _M19), v >> 19
        limbs, cy = jax.lax.fori_loop(0, 6, _carry_step, (acc, jnp.zeros((m, n), dtype=jnp.int32)))
        limbs = limbs.at[6].set((limbs[6] + cy) & _M14)
        is_neg = (limbs[6] & (1 << 13)) != 0
        def _neg_step(k: int, st: tuple[Any, Any]) -> tuple[Any, Any]:
            arr, nc = st; nv = (_M19 - limbs[k]) + nc
            return arr.at[k].set(nv & _M19), nv >> 19
        neg_l, nc = jax.lax.fori_loop(0, 6, _neg_step, (jnp.zeros_like(limbs), jnp.ones((m, n), dtype=jnp.int32)))
        neg_l = neg_l.at[6].set(((_M14 - limbs[6]) + nc) & _M14)
        u = jnp.where(is_neg[None, :, :], neg_l, limbs).astype(jnp.float64)
    else:
        limbs_l: list[Any] = []; cy_n: Any = 0
        for k in range(6): v = acc[k] + cy_n; limbs_l.append(v & _M19); cy_n = v >> 19
        limbs_l.append((acc[6] + cy_n) & _M14)
        is_neg, neg_l_list, nc_n = (limbs_l[6] & (1 << 13)) != 0, [], 1
        for k in range(6): nv = (_M19 - limbs_l[k]) + nc_n; neg_l_list.append(nv & _M19); nc_n = nv >> 19
        neg_l_list.append(((_M14 - limbs_l[6]) + nc_n) & _M14)
        u = np.stack([np.where(is_neg, neg_l_list[k], limbs_l[k]).astype(np.float64) for k in range(7)], axis=0)
    g2 = (u[6] * 274877906944.0 + u[5] * 524288.0 + u[4]) * 75557863725914323419136.0
    g1, g0 = (u[3] * 524288.0 + u[2]) * 274877906944.0, u[1] * 524288.0 + u[0]
    s1 = g2 + g1; e1 = (g2 - s1) + g1; x_hi = s1 + g0; x_lo = e1 + ((s1 - x_hi) + g0)
    val = x_hi * tbl.m_hi_s + (x_hi * tbl.m_lo_s + x_lo * tbl.m_hi_s)
    return XP.where(is_neg, -val, val) * row_s[:, None] * col_s[None, :]


def _accum_outliers(c_out: Any, a: Any, b: Any, tau_a: Any, tau_b: Any) -> Any:
    a_diff = a - XP.clip(a, -tau_a, tau_a); mask_a = a_diff != 0.0; nz_a = XP.sum(mask_a)
    b_diff = b - XP.clip(b, -tau_b, tau_b); mask_b = b_diff != 0.0; nz_b = XP.sum(mask_b)
    if HAS_JAX:
        ka, kb = min(max(64, a.size // 50), 2048), min(max(64, b.size // 50), 2048)
        def _add_a(co: Any) -> Any:
            ra, ca = jnp.nonzero(mask_a, size=ka, fill_value=0)
            return co.at[ra].add(jnp.where((jnp.arange(ka) < nz_a)[:, None], a_diff[ra, ca][:, None] * b[ca, :], 0.0))
        def _add_b(co: Any) -> Any:
            rb, cb = jnp.nonzero(mask_b, size=kb, fill_value=0)
            return co.at[:, cb].add(jnp.where((jnp.arange(kb) < nz_b)[None, :], jnp.clip(a[:, rb], -tau_a, tau_a) * b_diff[rb, cb][None, :], 0.0))
        return jax.lax.cond((nz_a > ka) | (nz_b > kb), lambda _: _dense_f64_mm(a, b), lambda co: jax.lax.cond(nz_b > 0, _add_b, lambda x: x, jax.lax.cond(nz_a > 0, _add_a, lambda x: x, co)), c_out)
    c_res = np.array(c_out, copy=True)
    if int(nz_a) > 0: ra, ca = np.nonzero(mask_a); np.add.at(c_res, ra, a_diff[ra, ca][:, None] * b[ca, :])
    if int(nz_b) > 0: rb, cb = np.nonzero(mask_b); np.add.at(c_res, (slice(None), cb), np.clip(a[:, rb], -tau_a, tau_a) * b_diff[rb, cb][None, :])
    return c_res


def tpu_ozaki_matmul_f64(a: Any, b: Any, s_primes: int | None = None, enable_outlier: bool = False) -> Any:
    """Exact FP64 GEMM via TPU native `INT8->INT32` MXU + 7x19-bit pure-`int32` CRT (zero host sync under JAX)."""
    a64, b64 = XP.asarray(a, dtype=XP.float64), XP.asarray(b, dtype=XP.float64)
    tbl = build_tpu_crt_tables(select_tpu_s_primes(int(a64.shape[1])) if s_primes is None else s_primes)
    def _ozaki(_: Any) -> Any:
        row_s, row_sh, tau_a = _amax_tau_shift(a64, 1, enable_outlier, tbl.half_log2_m_half)
        col_s, col_sh, tau_b = _amax_tau_shift(b64, 0, enable_outlier, tbl.half_log2_m_half)
        c_out = _crt_7x19_f64(_batched_int8_mm(_proj_i8(a64, row_sh, tau_a, 1, tbl), _proj_i8(b64, col_sh, tau_b, 0, tbl)), row_s, col_s, tbl)
        return _accum_outliers(c_out, a64, b64, tau_a, tau_b) if enable_outlier else c_out
    if HAS_JAX:
        return jax.lax.cond(jnp.all(jnp.isfinite(a64)) & jnp.all(jnp.isfinite(b64)), _ozaki, lambda _: _dense_f64_mm(a64, b64), None)
    return _ozaki(None) if bool(np.all(np.isfinite(a64)) and np.all(np.isfinite(b64))) else np.matmul(a64, b64)


def tpu_bf16_matmul(a: Any, b: Any, profile: GpuHardwareProfile | None = None) -> tuple[Any, str]:
    """Governor-gated native TPU `bfloat16` MXU passthrough (`float32` accumulate, `Precision.HIGHEST`)."""
    m, k, n = int(a.shape[0]), int(a.shape[1]), int(b.shape[1])
    mode = "dense_decode_fallback" if m <= 32 else ("governor_dense_zero_regret" if select_gpu_ks_levels(m, n, k, dtype="bf16", profile=profile, enable_2lvl=False) == 0 else "tpu_dense_bf16")
    out = jax.lax.dot_general(a, b, (((1,), (0,)), ((), ())), precision=jax.lax.Precision.HIGHEST, preferred_element_type=jnp.float32).astype(a.dtype) if HAS_JAX else (a.astype(np.float32) @ b.astype(np.float32)).astype(a.dtype)
    return out, mode
