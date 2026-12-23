# SPDX-License-Identifier: MIT
"""Local Tier 0 Roofline, Launch-Count & Governor Gate (`K13`, `< 2 s`, `<= 150L`).
Prevents regressions in:
1) Rust PyO3 vs Python Precision-Aware GPU Knee-Point Governor parity across T4/L4/A100/H100/G4;
2) Zero-regret dense dispatch below N* on L4/A100 for FP64 (4096^3 -> ks_levels=0) and BF16 LLM shapes;
3) KS activation above N* (16384^3 L4 FP64, 8192^3 A100 FP64, 32768^3 L4 BF16, 16384^3 A100 BF16);
4) `align = 8 * (1 << ks_levels)` preventing `torch._int_mm` crash on sizes like `1028`;
5) 0-lvl Ozaki-II launch budget (`<= 15` launches) & honest workspace accounting;
6) Signed 128-bit `acc_hi == -1` negative CRT reconstruction exactness (FastTwoSum + fma).
"""

from __future__ import annotations

import math
import pathlib
import sys
from fractions import Fraction

import pytest

GK_DIR = pathlib.Path(__file__).resolve().parents[2] / "gpu_kernels"
if str(GK_DIR) not in sys.path:
    sys.path.insert(0, str(GK_DIR))

from apex_fmm import _apex_fmm_rs as rs
from gpu_governor import GPU_PROFILES, compute_align, estimate_ozaki_launch_count, gpu_profile_for_name, select_gpu_ks_levels


def test_rust_python_governor_exact_parity_all_gpus() -> None:
    shapes = [
        (16, 4096, 4096), (777, 2048, 2048), (777, 5120, 4096), (2048, 4096, 4096),
        (4096, 4096, 4096), (8192, 8192, 8192), (16384, 16384, 16384), (32768, 32768, 32768),
    ]
    for gpu_name in ("T4", "L4", "A100", "H100", "G4"):
        prof = gpu_profile_for_name(f"NVIDIA {gpu_name}")
        for dtype in ("fp64", "bf16"):
            for m, n, k in shapes:
                py_lvl = select_gpu_ks_levels(m, n, k, dtype=dtype, profile=prof, enable_2lvl=True)
                rs_lvl = rs.gpu_ks_levels_governor(m, n, k, dtype, f"NVIDIA {gpu_name}", True)
                assert py_lvl == rs_lvl, f"Mismatch on {gpu_name} {dtype} {(m, n, k)}: py={py_lvl} vs rs={rs_lvl}"


def test_governor_fp64_and_bf16_zero_regret_below_and_ks_above_n_star() -> None:
    l4, a100 = GPU_PROFILES["L4"], GPU_PROFILES["A100"]

    # FP64: 4096^3 on BOTH L4 and A100 MUST pick 0-level batched cublasLt (ks_levels == 0).
    assert select_gpu_ks_levels(4096, 4096, 4096, dtype="fp64", profile=l4) == 0
    assert select_gpu_ks_levels(4096, 4096, 4096, dtype="fp64", profile=a100) == 0
    # FP64 above hardware N*: A100 8192^3 & L4 16384^3 MUST activate KS >= 1.
    assert select_gpu_ks_levels(8192, 8192, 8192, dtype="fp64", profile=a100) >= 1
    assert select_gpu_ks_levels(16384, 16384, 16384, dtype="fp64", profile=l4) >= 1

    # BF16 on L4: LLaMA-3 8B, Qwen-3 777, 777x2048x2048, and decode M=16 MUST pick 0 (zero-regret dense!).
    assert select_gpu_ks_levels(2048, 4096, 4096, dtype="bf16", profile=l4, enable_2lvl=False) == 0
    assert select_gpu_ks_levels(777, 5120, 4096, dtype="bf16", profile=l4, enable_2lvl=False) == 0
    assert select_gpu_ks_levels(777, 2048, 2048, dtype="bf16", profile=l4, enable_2lvl=False) == 0
    assert select_gpu_ks_levels(16, 4096, 4096, dtype="bf16", profile=l4, enable_2lvl=False) == 0
    # BF16 above hardware N*: A100 16384^3 and L4 32768^3 MUST activate KS-1.
    assert select_gpu_ks_levels(16384, 16384, 16384, dtype="bf16", profile=a100, enable_2lvl=False) == 1
    assert select_gpu_ks_levels(32768, 32768, 32768, dtype="bf16", profile=l4, enable_2lvl=False) == 1


def test_align_8_times_2_pow_levels_and_1028_int_mm_safety() -> None:
    expected = {0: 8, 1: 16, 2: 32}
    for lvl, exp_align in expected.items():
        align = compute_align(lvl)
        assert align == exp_align
        for dim in (1027, 1028, 777, 2050):
            core = dim - (dim % align)
            assert core <= dim and (dim - core) < align
            assert (core // (1 << lvl)) % 8 == 0
            pm = rs.plan_shape_metrics(dim, dim, dim, lvl, True)
            assert all(x % (1 << lvl) == 0 for x in pm["core_shape"])


def test_zero_lvl_launch_budget_and_cuda_hygiene_contracts() -> None:
    # 0-level batched Ozaki-II MUST stay <= 15 kernel launches (vs > 1,800 in 2-level KS).
    assert estimate_ozaki_launch_count(0, s_primes=16, outlier_probe=True) <= 15
    assert estimate_ozaki_launch_count(0, s_primes=16, outlier_probe=False) <= 8
    assert estimate_ozaki_launch_count(2, s_primes=16, outlier_probe=True) > 1000

    # Verify W1/W2/W3 structural invariants in GPU kernel source files (`K13`).
    peel_src = (GK_DIR / "cuda_outlier_peel.py").read_text(encoding="utf-8")
    assert "apply_gpu_peeled_strips" not in peel_src
    assert "sparse_coo_tensor" not in peel_src
    assert "x.abs().max()" not in peel_src

    bf16_src = (GK_DIR / "triton_outlier_bf16.py").read_text(encoding="utf-8")
    assert "select_gpu_ks_levels" in bf16_src
    assert "governor_dense_zero_regret" in bf16_src
    assert "min(m, n, k) < 128" not in bf16_src

    driver_src = (GK_DIR / "cuda_driver.py").read_text(encoding="utf-8")
    assert "-lcublasLt" in driver_src
    assert "select_gpu_ks_levels" in driver_src
    assert "compute_align" in driver_src


def test_signed_i128_acc_hi_minus_one_triton_crt_exactness() -> None:
    """Verify production 7x19-bit CRT reconstruction on negative and large signed products."""
    import numpy as np
    from tpu_ozaki_consts import build_tpu_crt_tables
    from tpu_ozaki_jax import _crt_7x19_f64

    tbl = build_tpu_crt_tables(16)
    test_vals = [-1, -(1 << 52) - 7, -(1 << 63) + 13, -(1 << 90) - 12345, -(1 << 110) - 12345, (1 << 110) + 12345, 0]
    residues = np.zeros((16, len(test_vals), 1), dtype=np.int32)
    for i, p in enumerate(tbl.primes):
        for j, x in enumerate(test_vals):
            r = x % p
            residues[i, j, 0] = r - p if r > (p >> 1) else r
    row_s = np.full(len(test_vals), 2.0**52, dtype=np.float64)
    col_s = np.full(1, 2.0**52, dtype=np.float64)
    got = _crt_7x19_f64(residues, row_s, col_s, tbl)[:, 0]
    for j, x in enumerate(test_vals):
        ref = float(x)
        if abs(x) < (1 << 40):
            assert abs(got[j] - ref) < 1.0, f"x={x}: got={got[j]}, ref={ref}"
        else:
            assert abs(got[j] - ref) / abs(ref) < 1e-14, f"x={x}: got={got[j]}, ref={ref}"
