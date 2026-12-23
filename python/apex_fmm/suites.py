# SPDX-License-Identifier: MIT
"""Top Benchmark Suites & Realistic Matrix Generators (`K6`, `GS-3`, `U7`, D8 spectral U*S*V^T)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class SuiteCase:
    suite: str
    name: str
    shape: tuple[int, int, int]
    kind: str
    dtype: str = "float64"
    mode: str = "ozaki_ks_wrap"


def build_spectral_usvt(m: int, k: int, kappa: float, seed: int = 42) -> np.ndarray:
    """Construct genuine spectral ill-conditioned matrix U * diag(sigma) * V^T with cond = kappa."""
    rng = np.random.default_rng(seed)
    r = min(m, k)
    u, _ = np.linalg.qr(rng.standard_normal((m, r)))
    v, _ = np.linalg.qr(rng.standard_normal((k, r)))
    s = np.geomspace(1.0, 1.0 / kappa, r)
    return (u * s[None, :]) @ v.T


def build_matrix_pair(
    shape: tuple[int, int, int], kind: str, seed: int = 42
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministically generate (A, B) for a given distribution kind (`U7`)."""
    m, n, k = shape
    rng = np.random.default_rng(seed)

    if kind == "gaussian":
        return torch.from_numpy(rng.standard_normal((m, k))), torch.from_numpy(rng.standard_normal((k, n)))

    if kind == "ill_conditioned_1e12":
        a = rng.standard_normal((m, k)) * np.geomspace(1e-6, 1e6, m)[:, None]
        b = rng.standard_normal((k, n)) * np.geomspace(1e6, 1e-6, n)[None, :]
        return torch.from_numpy(a), torch.from_numpy(b)

    if kind.startswith("spectral_kappa_"):
        kappa = float(kind.split("_")[-1])
        a = build_spectral_usvt(m, k, kappa, seed=seed)
        b = build_spectral_usvt(k, n, kappa, seed=seed + 1)
        return torch.from_numpy(a), torch.from_numpy(b)

    if kind == "heavy_tail_1_over_r":
        a = rng.standard_normal((m, k))
        b = rng.standard_normal((k, n))
        a = a / (1.0 + np.abs(np.arange(m)[:, None] - np.arange(k)[None, :]))
        n_spikes = max(2, (m * k) // 300)
        flat_idx = rng.choice(m * k, size=n_spikes, replace=False)
        a.ravel()[flat_idx] = rng.choice([-1e4, 1e4], size=n_spikes)
        return torch.from_numpy(a), torch.from_numpy(b)

    if kind == "extreme_outliers_1e4":
        a = rng.standard_normal((m, k))
        b = rng.standard_normal((k, n))
        n_out = max(2, (m * k) // 500)
        idx = rng.choice(m * k, size=n_out, replace=False)
        a.ravel()[idx] = rng.choice([-1e4, 1e4], size=n_out)
        return torch.from_numpy(a), torch.from_numpy(b)

    if kind == "quantum_unitary_c128":
        z1 = rng.standard_normal((m, k)) + 1j * rng.standard_normal((m, k))
        z2 = rng.standard_normal((k, n)) + 1j * rng.standard_normal((k, n))
        q1, _ = np.linalg.qr(z1) if m == k else (z1 / np.sqrt(k), None)
        q2, _ = np.linalg.qr(z2) if k == n else (z2 / np.sqrt(k), None)
        return torch.from_numpy(q1.astype(np.complex128)), torch.from_numpy(q2.astype(np.complex128))

    raise ValueError(f"Unknown matrix kind: {kind}")


def tier0_local_suite() -> list[SuiteCase]:
    """Fast deterministic Tier 0 local verification suite (< 10 s on Mac ARM64)."""
    return [
        SuiteCase("hpl", "dgemm_square_32", (32, 32, 32), "gaussian"),
        SuiteCase("hpl", "dgemm_ill_kappa_1e12", (32, 32, 32), "ill_conditioned_1e12"),
        SuiteCase("hpl", "dgemm_spectral_usvt_1e12", (32, 32, 32), "spectral_kappa_1e12"),
        SuiteCase("suitesparse", "heavy_tail_1_over_r", (36, 36, 36), "heavy_tail_1_over_r"),
        SuiteCase("llm", "llama3_nonmult_peel_proxy", (37, 40, 44), "gaussian"),
        SuiteCase("llm", "qwen3_bf16_ks1_proxy", (40, 48, 40), "gaussian", "bfloat16", "hybrid_iib"),
        SuiteCase("quantum", "cuquantum_unitary_c128", (16, 16, 16), "quantum_unitary_c128", "complex128"),
        SuiteCase("stress", "gaussian_zero_regret", (32, 32, 32), "gaussian"),
        SuiteCase("stress", "extreme_outliers_1e4", (36, 36, 36), "extreme_outliers_1e4"),
        SuiteCase("stress", "decode_m16_fallback", (16, 64, 64), "gaussian", "float32", "hybrid_iib"),
    ]
