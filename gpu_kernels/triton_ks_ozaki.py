# SPDX-License-Identifier: MIT
"""Triton GPU Kernels for «Ozaki-KS-Wrap» (`W2`, `K1 <= 135L`): signed-magnitude i128 + runtime p + fused proj/unscale."""

from __future__ import annotations

from fractions import Fraction

import torch
import triton
import triton.language as tl

ODD_PRIMES_53 = [
    251, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191, 181, 179, 173, 167, 163, 157,
    151, 149, 139, 137, 131, 127, 113, 109, 107, 103, 101, 97, 89, 83, 79, 73, 71, 67, 61, 59,
    53, 47, 43, 41, 37, 31, 29, 23, 19, 17, 13, 11, 7, 5, 3,
]


@triton.jit
def triton_proj_mod_p_kernel(x_i64_ptr, out_i8_ptr, n_elements, p_i64, BLOCK: tl.constexpr):
    """Single-pass centered `x % p -> int8` (runtime `p_i64`, eliminates triple `a_int % p`)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_i64_ptr + offs, mask=mask, other=0)
    hp = (p_i64 - 1) >> 1
    rem = x % p_i64
    rem = rem - tl.where(rem > hp, p_i64, 0) + tl.where(rem < -hp, p_i64, 0)
    tl.store(out_i8_ptr + offs, rem.to(tl.int8), mask=mask)


@triton.jit
def ks_fp16_hadd2_barrett_kernel(
    x_ptr, y_ptr, out_ptr, n_elements, p_f32, inv_p_f32, SIGN_Y: tl.constexpr, BLOCK: tl.constexpr,
):
    """Exact-integer FP16 HADD2 + Centered Barrett -> INT8 (runtime scalars, 1 JIT specialization!)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x_f16 = tl.load(x_ptr + offs, mask=mask, other=0).to(tl.float16)
    y_f16 = tl.load(y_ptr + offs, mask=mask, other=0).to(tl.float16)
    s_f32 = (x_f16 + y_f16 if SIGN_Y > 0 else x_f16 - y_f16).to(tl.float32)
    q = tl.floor(s_f32 * inv_p_f32 + 0.5)
    tl.store(out_ptr + offs, (s_f32 - q * p_f32).to(tl.int8), mask=mask)


@triton.jit
def crt_wraparound_i128_kernel(
    res_ptr, y_ptr, q_hi_ptr, q_lo_ptr, p_ptr, row_s_ptr, col_s_ptr, out_ptr,
    n_elements, n_cols, s_primes: tl.constexpr, m_hi_s: tl.float64, m_lo_s: tl.float64, BLOCK: tl.constexpr,
):
    """Tile-Persistent Q0.128 CRT^{-1} (`W2`): signed-magnitude `i128` + `tl.fma` + fused unscaling."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    acc_lo = tl.zeros([BLOCK], dtype=tl.uint64)
    acc_hi = tl.zeros([BLOCK], dtype=tl.uint64)
    mask32 = tl.full([BLOCK], 0xFFFFFFFF, dtype=tl.uint64)
    for i in range(s_primes):
        p, y = tl.load(p_ptr + i).to(tl.int64), tl.load(y_ptr + i).to(tl.int64)
        hp = (p - 1) >> 1
        q_hi, q_lo = tl.load(q_hi_ptr + i).to(tl.uint64), tl.load(q_lo_ptr + i).to(tl.uint64)
        r_raw = tl.load(res_ptr + i * n_elements + offs, mask=mask, other=0).to(tl.int64)
        rem = ((r_raw % p) * y) % p
        rem = rem - tl.where(rem > hp, p, 0) + tl.where(rem < -hp, p, 0)
        is_neg = rem < 0
        mag = tl.where(is_neg, -rem, rem).to(tl.uint64)
        p0 = mag * (q_lo & mask32)
        p1 = mag * (q_lo >> 32) + (p0 >> 32)
        lo_m = (p0 & mask32) | ((p1 & mask32) << 32)
        hi_m = (p1 >> 32) + mag * q_hi
        neg_lo = (~lo_m) + 1
        neg_hi = (~hi_m) + tl.where(neg_lo == 0, 1, 0).to(tl.uint64)
        t_lo, t_hi = tl.where(is_neg, neg_lo, lo_m), tl.where(is_neg, neg_hi, hi_m)
        new_lo = acc_lo + t_lo
        acc_hi = acc_hi + t_hi + tl.where(new_lo < acc_lo, 1, 0).to(tl.uint64)
        acc_lo = new_lo
    # W2: Signed-magnitude FastTwoSum + tl.fma (eliminates acc_hi==-1 cancellation!).
    neg_out = acc_hi.to(tl.int64) < 0
    n_lo = (~acc_lo) + 1
    n_hi = (~acc_hi) + tl.where(n_lo == 0, 1, 0).to(tl.uint64)
    mag_hi, mag_lo = tl.where(neg_out, n_hi, acc_hi), tl.where(neg_out, n_lo, acc_lo)
    h3 = (mag_hi >> 32).to(tl.float64) * 79228162514264337593543950336.0
    h2 = (mag_hi & mask32).to(tl.float64) * 18446744073709551616.0
    h1 = (mag_lo >> 32).to(tl.float64) * 4294967296.0
    h0 = (mag_lo & mask32).to(tl.float64)
    s1 = h3 + h2
    e1 = (h3 - s1) + h2
    s2 = s1 + h1
    e2 = (s1 - s2) + h1
    x_hi = s2 + h0
    x_lo = (e1 + e2) + ((s2 - x_hi) + h0)
    val = tl.fma(x_hi, m_hi_s, tl.fma(x_hi, m_lo_s, x_lo * m_hi_s))
    val = tl.where(neg_out, -val, val)
    r_idx = offs // n_cols
    c_idx = offs - r_idx * n_cols
    val = val * tl.load(row_s_ptr + r_idx, mask=mask, other=1.0) * tl.load(col_s_ptr + c_idx, mask=mask, other=1.0)
    tl.store(out_ptr + offs, val, mask=mask)


def triton_proj_mod_p(x_i64: torch.Tensor, p: int) -> torch.Tensor:
    xc = x_i64.contiguous()
    out = torch.empty_like(xc, dtype=torch.int8)
    triton_proj_mod_p_kernel[(triton.cdiv(xc.numel(), 1024),)](xc, out, xc.numel(), int(p), BLOCK=1024)
    return out


def triton_ks_sub_barrett(x: torch.Tensor, y: torch.Tensor, p: int) -> torch.Tensor:
    if x.shape != y.shape or x.device != y.device:
        raise ValueError(f"triton_ks_sub_barrett mismatch: {x.shape}/{x.device} vs {y.shape}/{y.device}")
    xc, yc = x.contiguous(), y.contiguous()
    out = torch.empty_like(xc, dtype=torch.int8)
    ks_fp16_hadd2_barrett_kernel[(triton.cdiv(xc.numel(), 1024),)](xc, yc, out, xc.numel(), float(p), 1.0 / float(p), -1, BLOCK=1024)
    return out


def prepare_crt_gpu_tables(primes: list[int], device: torch.device) -> tuple[object, ...]:
    """Precompute y_i, Q_i^(128) (hi64, lo64), and exact double-double (m_hi, m_lo) for M*2^-128."""
    y_list, q_hi_list, q_lo_list, m_prod, two_128 = [], [], [], 1, 1 << 128
    for p in primes: m_prod *= p
    for p in primes:
        y_list.append(pow((m_prod // p) % p, -1, p))
        q, r = divmod(two_128, p)
        q128 = q + (1 if r > p // 2 else 0)
        q_hi_list.append((q128 >> 64) & ((1 << 64) - 1))
        q_lo_list.append(q128 & ((1 << 64) - 1))
    exact_frac = Fraction(m_prod, two_128)
    m_hi = float(exact_frac)
    m_lo = float(exact_frac - Fraction(m_hi))
    return (
        torch.tensor(primes, dtype=torch.int32, device=device),
        torch.tensor(y_list, dtype=torch.int32, device=device),
        torch.tensor(q_hi_list, dtype=torch.uint64, device=device),
        torch.tensor(q_lo_list, dtype=torch.uint64, device=device),
        m_hi, m_lo,
    )
