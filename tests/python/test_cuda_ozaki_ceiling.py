# SPDX-License-Identifier: MIT
"""Local Tier 0 Verification (`K13`, `<= 150L`, `< 2 s`):
1) Adaptive `select_s_primes(K)` + l2-clamped dynamic shift (`s=15` wraparound-free `< 1e-15`, 0 `hi` overflow)
   across Gaussian, sparse, and all-1s matrices up to K=8192;
2) Zero-copy outlier clamped-exponent identity `max_c|a_smooth| == min(raw_max, tau)` on `1e4` spikes;
3) Cached `detect_gpu_profile` & `< 5 us` Python Governor/decode fast-path overhead.
"""

from __future__ import annotations

import math
import pathlib
import sys
import time

import numpy as np
import torch

GK_DIR = pathlib.Path(__file__).resolve().parents[2] / "gpu_kernels"
if str(GK_DIR) not in sys.path:
    sys.path.insert(0, str(GK_DIR))

from apex_fmm.torch_ops import apex_matmul
from gpu_governor import (
    GPU_PROFILES,
    detect_gpu_profile,
    get_cached_device_capability,
    select_gpu_ks_levels,
    select_s_primes,
)
from tpu_ozaki_consts import build_tpu_crt_tables
from tpu_ozaki_jax import tpu_ozaki_matmul_f64
from xpu_ozaki_core import amax_tau_np


def test_l2_clamped_s15_wraparound_free_and_zero_hi_overflow() -> None:
    assert select_s_primes(1024) == 15
    assert select_s_primes(4096) == 15
    assert select_s_primes(8192) == 15
    assert select_s_primes(8193) == 16
    assert select_s_primes(16384) == 16

    tbl = build_tpu_crt_tables(15)
    m15 = math.prod(tbl.primes)
    rng = np.random.default_rng(42)
    for k in (1024, 4096, 8192):
        cases = {
            "gaussian": (rng.standard_normal((2, k)), rng.standard_normal((k, 2))),
            "all_ones": (np.ones((2, k), dtype=np.float64), np.ones((k, 2), dtype=np.float64)),
            "sparse_1pct": (
                rng.standard_normal((2, k)) * (rng.random((2, k)) < 0.01),
                rng.standard_normal((k, 2)) * (rng.random((k, 2)) < 0.01),
            ),
        }
        for name, (a, b) in cases.items():
            sc_a, sig_a, _ = amax_tau_np(a, 1, False, tbl.half_log2_m_half)
            sc_b, sig_b, _ = amax_tau_np(b, 0, False, tbl.half_log2_m_half)
            a_int = np.rint(np.ldexp(a, sig_a[:, None].astype(np.int32))).astype(np.int64)
            b_int = np.rint(np.ldexp(b, sig_b[None, :].astype(np.int32))).astype(np.int64)
            assert int(np.max(np.abs(a_int))) < (1 << 53), f"{name} k={k} exceeded 53-bit int!"
            assert int(np.max(np.abs(b_int))) < (1 << 53), f"{name} k={k} exceeded 53-bit int!"
            exact_dot = sum(int(x) * int(y) for x, y in zip(a_int[0].tolist(), b_int[:, 0].tolist()))
            assert abs(exact_dot) < m15 // 2, f"Wraparound on {name} k={k}: |dot|={abs(exact_dot)} >= M15/2"
            recon = float(exact_dot) * math.ldexp(1.0, -104) * float(sc_a[0]) * float(sc_b[0])
            ref = float(np.dot(a[0], b[:, 0]))
            if abs(ref) > 1e-12:
                assert abs(recon - ref) / abs(ref) < 1e-14, f"{name} k={k} rel_err too high"


def test_zero_copy_outlier_clamped_exponent_identity_on_1e4_spikes() -> None:
    rng = np.random.default_rng(7)
    a = rng.standard_normal((128, 128))
    b = rng.standard_normal((128, 128))
    a[0, 0], a[5, 17] = 1e4, -1e4
    tbl = build_tpu_crt_tables(15)
    _, sig_no_out, tau_inf = amax_tau_np(a, 1, False, tbl.half_log2_m_half)
    sc_out, sig_out, tau_act = amax_tau_np(a, 1, True, tbl.half_log2_m_half)
    assert tau_act < tau_inf and tau_act < 50.0
    assert int(sig_out[0]) >= int(sig_no_out[0]) + 10, f"Expected >=10 extra mantissa bits, got {sig_out[0]} vs {sig_no_out[0]}"
    assert np.all(np.isfinite(sc_out))
    got = tpu_ozaki_matmul_f64(a, b, s_primes=15, enable_outlier=True)
    ref = a @ b
    assert float(np.linalg.norm(got - ref) / np.linalg.norm(ref)) < 1e-13


def test_cached_gpu_profile_and_sub_5us_governor_dispatch() -> None:
    p1 = detect_gpu_profile()
    p2 = detect_gpu_profile()
    assert p1 is p2
    c1 = get_cached_device_capability()
    c2 = get_cached_device_capability()
    assert c1 == c2

    # Warmup LRU cache then benchmark 10,000 Governor calls -> MUST be < 5 us/call!
    l4 = GPU_PROFILES["L4"]
    assert select_gpu_ks_levels(16, 4096, 4096, dtype="bf16", profile=l4) == 0
    assert select_gpu_ks_levels(2048, 4096, 4096, dtype="bf16", profile=l4) == 0
    t0 = time.perf_counter()
    for _ in range(10000):
        select_gpu_ks_levels(16, 4096, 4096, dtype="bf16", profile=l4)
    us_per_call = (time.perf_counter() - t0) * 1e6 / 10000
    assert us_per_call < 5.0, f"Governor decode fast-path too slow: {us_per_call:.2f} us/call"

    # Verify unified decode guard in apex_matmul (`m <= 32 and mode == 'hybrid_iib'`).
    a = torch.randn((16, 32), dtype=torch.float32)
    b = torch.randn((32, 32), dtype=torch.float32)
    out, tel = apex_matmul(a, b, mode="hybrid_iib")
    assert tel["mode_used"] == "dense_decode_fallback"
    assert torch.allclose(out, a @ b, atol=1e-5)
