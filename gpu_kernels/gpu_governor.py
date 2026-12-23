# SPDX-License-Identifier: MIT
"""Precision-Aware Cached Multi-Vendor Knee-Point Governor (`W1`, `< 1 us` hot path, `<= 85L`)."""

from __future__ import annotations

import functools
import math

from gpu_profiles import (  # noqa: F401 (re-exported for 100% backwards compatibility)
    GPU_PROFILES,
    GpuHardwareProfile,
    detect_gpu_profile,
    get_cached_device_capability,
    get_macos_cpu_brand,
    gpu_profile_for_name,
)


def _adaptive_knee_horizon(curve: list[float], max_horizon: int) -> int:
    n = len(curve)
    if n <= 2:
        return max(1, min(n, max_horizon))
    min_v, max_v = min(curve), max(curve)
    span = max_v - min_v
    if not math.isfinite(span) or span < 1e-6:
        return max(1, min(n, max_horizon))
    y0, y_end = (curve[0] - min_v) / span, (curve[-1] - min_v) / span
    dy, norm, best_dev, best_idx = y_end - y0, math.hypot(1.0, y_end - y0), -1.0, 0
    for i, val in enumerate(curve):
        dev = abs(dy * (i / (n - 1)) - ((val - min_v) / span - y0)) / norm
        if dev > best_dev:
            best_dev, best_idx = dev, i
    return max(1, min(n, max_horizon)) if best_dev < 1e-4 else max(1, min(best_idx + 1, max_horizon))


@functools.lru_cache(maxsize=4096)
def _select_cached(m: int, n: int, k: int, mode_id: int, peak_tf: float, bw: float, enable_2lvl: bool) -> int:
    # mode_id: 0 = fp64 (INT8 Ozaki-II), 1 = bf16/fp16 (14.6 B/el), 2 = fp32 (29.2 B/el).
    c_io_eff = 4.0 if mode_id == 0 else (14.6 if mode_id == 1 else 29.2)
    max_lvl = (2 if enable_2lvl else 1) if mode_id == 0 else 1
    h_mean = 3.0 / (1.0 / m + 1.0 / n + 1.0 / k)
    i_ridge = (peak_tf * 1e3) / max(bw, 1.0)
    costs = [
        ((7.0 / 8.0) ** ell) + (0.0 if ell == 0 else (0.5 * c_io_eff * i_ridge * (4.0 / 3.0) * ((7.0 / 4.0) ** ell - 1.0)) / max(h_mean, 1.0))
        for ell in range(max_lvl + 1)
    ]
    bound, best_lvl, best_cost = min(_adaptive_knee_horizon(costs, max_lvl + 1), max_lvl), 0, costs[0]
    for lvl in range(bound + 1):
        if costs[lvl] < best_cost * 0.995:
            best_cost, best_lvl = costs[lvl], lvl
    return best_lvl


def select_gpu_ks_levels(
    m: int, n: int, k: int, dtype: str = "fp64",
    profile: GpuHardwareProfile | None = None, enable_2lvl: bool = True,
) -> int:
    """Precision-aware roofline Governor (`fp64`, `bf16`/`fp16`, `fp32`; `< 1 us` cached)."""
    dt = dtype if dtype in ("fp64", "bf16", "fp16", "fp32") else dtype.lower()
    mode_id = 1 if dt in ("bf16", "fp16", "bfloat16", "float16") else (2 if dt in ("fp32", "float32") else 0)
    if (mode_id > 0 and m <= 32) or min(m, n, k) < 24:
        return 0
    hw = profile if profile is not None else detect_gpu_profile()
    peak_tf = hw.peak_int8_tflops if mode_id == 0 else hw.peak_bf16_tflops
    return _select_cached(m, n, k, mode_id, peak_tf, hw.hbm_bw_gb_s, enable_2lvl)


_ODD_PRIMES_53 = (251,241,239,233,229,227,223,211,199,197,193,191,181,179,173,167,163,157,151,149,139,137,131,127,113,109,107,103,101,97,89,83,79,73,71,67,61,59,53,47,43,41,37,31,29,23,19,17,13,11,7,5,3)


def select_s_primes(k: int) -> int:
    return 15 if k <= 8192 else 16


def select_adaptive_s_primes(k: int, mantissa_bits: int = 53) -> int:
    """Exact CRT-bounded minimal prime count `s in [10, 53]` (`log2(M_s/2) > 2*mantissa_bits + log2(k) + 2`)."""
    req_log2_m = 2.0 * float(mantissa_bits) + math.log2(max(k, 1)) + 3.0
    acc = 0.0
    for idx, p in enumerate(_ODD_PRIMES_53):
        acc += math.log2(float(p))
        if idx + 1 >= 10 and acc > req_log2_m:
            return idx + 1
    return len(_ODD_PRIMES_53)


def compute_align(ks_levels: int) -> int:
    return 8 * (1 << ks_levels)


def estimate_ozaki_launch_count(ks_levels: int, s_primes: int = 16, outlier_probe: bool = True) -> int:
    if ks_levels == 0:
        return 10 if outlier_probe else 8
    probe = 4 if outlier_probe else 0
    return (probe + 2 + s_primes * 17 + 1) if ks_levels == 1 else (probe + 2 + s_primes * 116 + 1)
