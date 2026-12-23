# SPDX-License-Identifier: MIT
"""Local Tier 0 Verification (`K13`, `<= 150L`, `< 3 s`, zero `jax` required):
1) Rust <-> Python Governor exact parity across `TPU_V6E` / `TPU_V5E`;
2) Exactness (`rel_fro_err < 1e-14`) of 7x19-bit pure-`int32` CRT + 3x18-bit `float32` Barrett projection
   on Gaussian 64^2/128^2, non-multiple 77x93 @ 93x61, negative/cancellation (`acc_hi == -1`), all-ones,
   `SuiteSparse D=1e4` (including `(0,0)` spike!), and `Quantum Complex128 64^2`;
3) `xp`-agnostic Higham Freivalds positive + sign-flip negative check;
4) Static `K1 <= 135L` + zero `torch`/`cuda_driver` import check on `tpu_ozaki_*.py` & `colab_tpu_bench.py`.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

GK_DIR = pathlib.Path(__file__).resolve().parents[2] / "gpu_kernels"
if str(GK_DIR) not in sys.path:
    sys.path.insert(0, str(GK_DIR))

from apex_fmm import _apex_fmm_rs as rs
from gpu_governor import GPU_PROFILES, gpu_profile_for_name, select_gpu_ks_levels
from tpu_ozaki_consts import (
    build_tpu_crt_tables,
    freivalds_fp64,
    honest_tpu_workspace_bytes,
    select_tpu_s_primes,
    tpu_ozaki_complex128,
)
from tpu_ozaki_jax import tpu_bf16_matmul, tpu_ozaki_matmul_f64


def test_tpu_v6e_v5e_rust_python_governor_exact_parity() -> None:
    shapes = [(16, 4096, 4096), (777, 5120, 4096), (2048, 4096, 4096), (4096, 4096, 4096), (16384, 16384, 16384), (32768, 32768, 32768)]
    for name, expected_key in (
        ("TPU v6e", "TPU_V6E"), ("Cloud TPU Trillium", "TPU_V6E"),
        ("TPU v5e", "TPU_V5E"), ("v5litepod-1", "TPU_V5E"), ("TPU v5", "TPU_V5E"),
        ("Google Cloud TPU", "TPU_V6E"),
    ):
        prof = gpu_profile_for_name(name)
        assert prof == GPU_PROFILES[expected_key]
        for dtype in ("fp64", "bf16"):
            for m, n, k in shapes:
                py_lvl = select_gpu_ks_levels(m, n, k, dtype=dtype, profile=prof, enable_2lvl=True)
                rs_lvl = rs.gpu_ks_levels_governor(m, n, k, dtype, name, True)
                assert py_lvl == rs_lvl, f"Mismatch on {name} {dtype} {(m, n, k)}: py={py_lvl} rs={rs_lvl}"
    assert select_tpu_s_primes(4096) == 15 and select_tpu_s_primes(8192) == 15 and select_tpu_s_primes(8193) == 16
    assert honest_tpu_workspace_bytes(1024, 1024, 1024, 15) > 0


def test_tpu_ozaki_7x19_exactness_gaussian_nonmult_allones_and_cancellation() -> None:
    rng = np.random.default_rng(42)
    # 1. Gaussian 64^2 and 128^2 (s=15 & s=16)
    for n, sp in ((64, 15), (128, 15), (64, 16)):
        a, b = rng.standard_normal((n, n)), rng.standard_normal((n, n))
        got = tpu_ozaki_matmul_f64(a, b, s_primes=sp, enable_outlier=False)
        ref = a @ b
        rel = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
        assert rel < 1e-14, f"Gaussian {n}^2 s={sp} rel={rel}"
        assert freivalds_fp64(np, a, b, got)

    # 2. Non-multiple 77x93 @ 93x61
    a_nm, b_nm = rng.standard_normal((77, 93)), rng.standard_normal((93, 61))
    got_nm = tpu_ozaki_matmul_f64(a_nm, b_nm)
    ref_nm = a_nm @ b_nm
    assert float(np.linalg.norm(got_nm - ref_nm) / np.linalg.norm(ref_nm)) < 1e-14

    # 3. All-ones (max l2 norm stress for s=15 wraparound-free shift!)
    a_1, b_1 = np.ones((64, 128), dtype=np.float64), np.ones((128, 64), dtype=np.float64)
    got_1 = tpu_ozaki_matmul_f64(a_1, b_1, s_primes=15)
    assert float(np.linalg.norm(got_1 - (a_1 @ b_1)) / np.linalg.norm(a_1 @ b_1)) < 1e-14

    # 4. Negative & heavy cancellation (hits acc_hi == -1 / sign-bit limb l6 & 1<<13!)
    a_neg = -np.abs(rng.standard_normal((64, 64)))
    b_pos = np.abs(rng.standard_normal((64, 64)))
    # Force exact tiny negative results near -1e-6 alongside large entries
    a_can = np.zeros((32, 32), dtype=np.float64)
    b_can = np.zeros((32, 32), dtype=np.float64)
    a_can[:, 0] = 1.0; a_can[:, 1] = -1.0; b_can[0, :] = 1.0; b_can[1, :] = 1.0 + 1e-9
    for aa, bb in ((a_neg, b_pos), (a_can, b_can)):
        got_c = tpu_ozaki_matmul_f64(aa, bb, s_primes=15)
        ref_c = aa @ bb
        assert float(np.linalg.norm(got_c - ref_c) / np.linalg.norm(ref_c)) < 1e-14


def test_tpu_ozaki_suitesparse_d1e4_zero_zero_spike_quantum_c128_and_freivalds() -> None:
    rng = np.random.default_rng(7)
    # 1. SuiteSparse D=1e4 with explicit (0, 0) spike (guards fill_value=0 collision!)
    a_sp, b_sp = rng.standard_normal((128, 128)), rng.standard_normal((128, 128))
    a_sp[0, 0], a_sp[63, 37], b_sp[17, 42] = 1e4, -1e4, 1e4
    got_sp = tpu_ozaki_matmul_f64(a_sp, b_sp, enable_outlier=True)
    ref_sp = a_sp @ b_sp
    rel_sp = float(np.linalg.norm(got_sp - ref_sp) / np.linalg.norm(ref_sp))
    assert rel_sp < 1e-14, f"SuiteSparse D=1e4 failed: rel={rel_sp}"
    assert freivalds_fp64(np, a_sp, b_sp, got_sp)

    # Freivalds sign-flip negative check MUST catch corruption!
    bad = got_sp.copy()
    bad[0, 0] = -bad[0, 0]
    assert not freivalds_fp64(np, a_sp, b_sp, bad)

    # 2. Quantum Complex128 64^2 via 3-mult Gauss
    ac = rng.standard_normal((64, 64)) + 1j * rng.standard_normal((64, 64))
    bc = rng.standard_normal((64, 64)) + 1j * rng.standard_normal((64, 64))
    got_z = tpu_ozaki_complex128(tpu_ozaki_matmul_f64, ac, bc, enable_outlier=False)
    ref_z = ac @ bc
    assert float(np.linalg.norm(got_z - ref_z) / np.linalg.norm(ref_z)) < 1e-14

    # 3. Native BF16/FP32 Governor passthrough modes
    _, m_dec = tpu_bf16_matmul(np.ones((16, 64), dtype=np.float32), np.ones((64, 64), dtype=np.float32), profile=GPU_PROFILES["TPU_V6E"])
    _, m_gov = tpu_bf16_matmul(np.ones((64, 64), dtype=np.float32), np.ones((64, 64), dtype=np.float32), profile=GPU_PROFILES["TPU_V6E"])
    assert m_dec == "dense_decode_fallback" and m_gov == "governor_dense_zero_regret"


def test_tpu_static_k1_and_zero_torch_cuda_imports() -> None:
    tbl15 = build_tpu_crt_tables(15)
    assert tbl15.q_limbs.shape == (15, 7) and tbl15.q_limbs.dtype == np.int32
    for fname in ("tpu_ozaki_consts.py", "tpu_ozaki_jax.py", "colab_tpu_bench.py"):
        src = (GK_DIR / fname).read_text(encoding="utf-8")
        lines = src.splitlines()
        assert len(lines) <= 135, f"K1 FAIL: {fname} has {len(lines)}L > 135L"
        assert "import torch" not in src and "from torch" not in src, f"Forbidden torch import in {fname}"
        assert "cuda_driver" not in src, f"Forbidden cuda_driver import in {fname}"
