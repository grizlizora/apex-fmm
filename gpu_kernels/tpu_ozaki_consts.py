# SPDX-License-Identifier: MIT
"""Google TPU Pure-`int32` 7x19-bit CRT Tables, `xp`-Agnostic Freivalds & Complex128 (`W1`, `<= 100L`)."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable

import numpy as np

ODD_PRIMES_16: tuple[int, ...] = (
    251, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191, 181, 179, 173, 167,
)


def select_tpu_s_primes(k: int) -> int:
    """Adaptive prime count on TPU MXU: `15` for `k <= 8192`, `16` above (`K7`)."""
    return 15 if k <= 8192 else 16


def _centered_mod(val: int, p: int) -> int:
    r = val % p
    return r - p if r > (p >> 1) else r


@dataclass(frozen=True)
class TpuCrtTables:
    s_primes: int
    primes: tuple[int, ...]
    q_limbs: np.ndarray       # (s, 7) int32: 6x19 + 14 = 128 bits exact
    p_f32: np.ndarray         # (s,) float32
    inv_p_f32: np.ndarray     # (s,) float32
    p18_f32: np.ndarray       # (s,) float32 centered 2^18 mod p
    p36_f32: np.ndarray       # (s,) float32 centered 2^36 mod p
    y_f32: np.ndarray         # (s,) float32 centered y_i mod p
    p16_y_f32: np.ndarray     # (s,) float32 centered (2^16 * y_i) mod p
    m_hi_s: float             # exact Fraction(M, 2^128) * 2^-104 high part
    m_lo_s: float             # exact residual low part
    half_log2_m_half: float   # 0.5 * log2(M/2) - 0.05


@functools.lru_cache(maxsize=8)
def build_tpu_crt_tables(s_primes: int) -> TpuCrtTables:
    """Build exact 7x19-bit pure-`int32` Q0.128 CRT & `float32` Barrett projection tables."""
    if not (1 <= s_primes <= len(ODD_PRIMES_16)):
        raise ValueError(f"s_primes must be in 1..{len(ODD_PRIMES_16)}, got {s_primes}")
    primes = ODD_PRIMES_16[:s_primes]
    m_prod = math.prod(primes)
    two_128 = 1 << 128
    q_limbs = np.zeros((s_primes, 7), dtype=np.int32)
    p18, p36, y_c, p16_y = [], [], [], []
    m19, m14 = (1 << 19) - 1, (1 << 14) - 1
    for i, p in enumerate(primes):
        yi = pow((m_prod // p) % p, -1, p)
        q, r = divmod(two_128, p)
        q128 = q + (1 if r > (p >> 1) else 0)
        for k in range(6):
            q_limbs[i, k] = (q128 >> (19 * k)) & m19
        q_limbs[i, 6] = (q128 >> 114) & m14
        p18.append(_centered_mod(1 << 18, p))
        p36.append(_centered_mod(1 << 36, p))
        y_c.append(_centered_mod(yi, p))
        p16_y.append(_centered_mod((1 << 16) * yi, p))
    ef = Fraction(m_prod, two_128)
    m_hi = float(ef)
    m_lo = float(ef - Fraction(m_hi))
    scale = math.ldexp(1.0, -104)
    return TpuCrtTables(
        s_primes=s_primes, primes=primes, q_limbs=q_limbs,
        p_f32=np.array(primes, dtype=np.float32),
        inv_p_f32=np.array([1.0 / float(p) for p in primes], dtype=np.float32),
        p18_f32=np.array(p18, dtype=np.float32),
        p36_f32=np.array(p36, dtype=np.float32),
        y_f32=np.array(y_c, dtype=np.float32),
        p16_y_f32=np.array(p16_y, dtype=np.float32),
        m_hi_s=m_hi * scale, m_lo_s=m_lo * scale,
        half_log2_m_half=0.5 * (math.log2(float(m_prod)) - 1.0) - 0.05,
    )


def freivalds_fp64(xp: Any, a: Any, b: Any, c: Any, trials: int = 2, seed: int = 42) -> bool:
    """`xp`-agnostic Higham backward-error Freivalds verifier (works identically on JAX & NumPy)."""
    if not bool(xp.all(xp.isfinite(c))):
        return False
    k, n = int(a.shape[1]), int(b.shape[1])
    u = float(np.finfo(np.float64).eps) * 0.5
    tol = 2.0 * ((k * u) / max(1.0 - k * u, 0.1)) * (xp.abs(a) @ xp.sum(xp.abs(b), axis=1)) + 1e-300
    rng = np.random.default_rng(seed)
    for _ in range(trials):
        r = xp.asarray(rng.choice([-1.0, 1.0], size=(n,)).astype(np.float64))
        diff = xp.abs((a @ (b @ r)) - (c @ r))
        if not bool(xp.all(xp.isfinite(diff) & (diff <= tol))):
            return False
    return True


def tpu_ozaki_complex128(matmul_fn: Callable[..., Any], a: Any, b: Any, **kwargs: Any) -> Any:
    """3-mult Gauss complex128 GEMM backed by TPU Ozaki-II FP64 (`Quantum` suite)."""
    ar, ai, br, bi = a.real, a.imag, b.real, b.imag
    p1 = matmul_fn(ar, br, **kwargs)
    p2 = matmul_fn(ai, bi, **kwargs)
    p3 = matmul_fn(ar + ai, br + bi, **kwargs)
    return (p1 - p2) + 1j * (p3 - p1 - p2)


def honest_tpu_workspace_bytes(m: int, n: int, k: int, s_primes: int) -> int:
    """Honest peak TPU HBM workspace bytes: `[s,M,K]+[s,K,N]` i8 + `[s,M,N]` i32 + 7x `[M,N]` i32 limbs."""
    return s_primes * (m * k + k * n + m * n * 4) + 7 * m * n * 4 + m * n * 8
