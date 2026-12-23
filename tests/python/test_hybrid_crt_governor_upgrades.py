# SPDX-License-Identifier: MIT
"""Domain Tests for Universal wgpu FP64 CRT, Low-VRAM KS Ring, Adaptive Guards & JAX/XLA Fusion (`<= 150L`)."""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import torch

GK_DIR = pathlib.Path(__file__).resolve().parents[2] / "gpu_kernels"
if str(GK_DIR) not in sys.path:
    sys.path.insert(0, str(GK_DIR))

from apex_fmm import _apex_fmm_rs as rs
from apex_fmm._gpu_dispatch import try_wgpu_dispatch
from apex_fmm.torch_ops import apex_matmul
from cuda_workspace import get_ks_ring_buf
from gpu_governor import _ODD_PRIMES_53, select_adaptive_s_primes, select_s_primes
from tpu_ozaki_jax import tpu_bf16_matmul, tpu_ozaki_matmul_f64


def test_wgpu_f64_crt_live_metal_exact_odd_extreme_and_nan() -> None:
    if rs.wgpu_adapter_info() is None:
        return
    rng = np.random.default_rng(101)
    # 1. Square 64x64 + odd 37x41x29 through PyO3 + _gpu_dispatch + apex_matmul
    for m, n, k in ((64, 64, 64), (37, 29, 41)):
        a = torch.from_numpy(rng.standard_normal((m, k)))
        b = torch.from_numpy(rng.standard_normal((k, n)))
        ref = a @ b
        out, tel = apex_matmul(a, b, use_wgpu=True)
        assert tel["execution_backend"] == "wgpu" and tel["mode_used"] == "wgpu_f64_crt_i32"
        rel = float(torch.linalg.norm(out - ref) / torch.linalg.norm(ref))
        assert rel < 1e-14, f"wgpu f64 {(m, n, k)} rel={rel}"

    # 2. Extreme scale 1e200 @ 1e-200 and 1e-200 @ 1e100
    a0, b0 = rng.standard_normal((16, 16)), rng.standard_normal((16, 16))
    for sa, sb in ((1e200, 1e-200), (1e-200, 1e100)):
        at, bt = torch.from_numpy(a0 * sa), torch.from_numpy(b0 * sb)
        got, tel = try_wgpu_dispatch(at, bt) or (None, {})
        assert got is not None and tel["mode_used"] == "wgpu_f64_crt_i32"
        ref = at @ bt
        sc = float(ref.abs().max())
        assert float(torch.linalg.norm((got - ref) / sc) / torch.linalg.norm(ref / sc)) < 1e-14

    # 3. NaN propagation bypass
    a_nan = torch.ones((12, 12), dtype=torch.float64); a_nan[0, 0] = float("nan")
    b_one = torch.ones((12, 12), dtype=torch.float64)
    got_n, tel_n = try_wgpu_dispatch(a_nan, b_one) or (None, {})
    assert got_n is not None and tel_n["mode_used"] == "wgpu_f64_nonfinite_fallback"
    assert torch.isnan(got_n[0, 0]) and bool(torch.isfinite(got_n[1:]).all())


def test_quickselect_tau_separable_and_fuel_meter_outlier_gate() -> None:
    rng = np.random.default_rng(202)
    # Localized sparse spikes: high tau_separable -> enabled
    localized = rng.standard_normal(2048).astype(np.float64)
    localized[0], localized[512], localized[1024] = 1e4, -1e4, 1e4
    dec_loc = rs.probe_outlier_gate_py(localized, 0.005)
    assert dec_loc["enabled"] is True and dec_loc["tau_sep"] > 0.5 and dec_loc["recommended_extra_primes"] == 0

    # Delocalized uniform/Gaussian bulk: low tau_separable -> disabled (zero false activations)
    gauss = rng.standard_normal(2048).astype(np.float64)
    dec_g = rs.probe_outlier_gate_py(gauss, 0.005)
    assert dec_g["enabled"] is False and dec_g["tau_sep"] < 0.25

    # FuelMeter cap (> 2% spikes): disabled + recommends +2 CRT primes instead of sparse peeling
    dense_spikes = rng.standard_normal(1000).astype(np.float64)
    dense_spikes[:40] = 1e4  # 4% > 2% FuelMeter cap
    dec_fuel = rs.probe_outlier_gate_py(dense_spikes, 0.005)
    assert dec_fuel["enabled"] is False and dec_fuel["recommended_extra_primes"] == 2


def test_adaptive_s_primes_hysteresis_and_ep3_guard() -> None:
    assert select_s_primes(4096) == 15 and select_s_primes(16384) == 16
    for k in (64, 1024, 4096, 16384):
        for mb in (24, 36, 53):
            s_py = select_adaptive_s_primes(k, mb)
            s_rs = rs.select_adaptive_s_primes_py(k, mb)
            assert s_py == s_rs and 10 <= s_py <= 53
            log2_m_half = sum(math.log2(p) for p in _ODD_PRIMES_53[:s_py]) - 1.0
            assert log2_m_half > 2.0 * mb + math.log2(k) + 2.0
    assert select_adaptive_s_primes(1024, 24) == 10
    assert select_adaptive_s_primes(1024, 36) in (11, 12)

    # HysteresisGate enter/exit/cooldown + 36-byte Ep3Guard oscillation detection
    seq = [0.2, 1.2, 0.9, 0.6, 1.2, 1.2, 0.2, 1.2, 0.2, 1.2]
    gate_seq, ep3_seq, ep3_size = rs.adaptive_guard_probe_py(seq, 1.0, 1)
    assert ep3_size == 36
    assert gate_seq[0] is False and gate_seq[1] is True and gate_seq[2] is True  # 0.9 > 0.7 stays active
    assert gate_seq[3] is False and gate_seq[4] is False and gate_seq[5] is True  # cooldown=1 blocks index 4
    assert any(ep3_seq[-3:])  # A-B-A-B oscillation caught by Ep3Guard


def test_tpu_jax_xla_fusion_bitpacked_freivalds_and_low_vram_ring() -> None:
    # 1. Verify JAX/XLA zero-host-sync constructs in source + NumPy fallback exactness
    tpu_src = (GK_DIR / "tpu_ozaki_jax.py").read_text(encoding="utf-8")
    assert "jax.lax.Precision.HIGHEST" in tpu_src and "jax.lax.fori_loop" in tpu_src and "jax.lax.cond" in tpu_src
    rng = np.random.default_rng(303)
    a, b = rng.standard_normal((32, 32)), rng.standard_normal((32, 32))
    got = tpu_ozaki_matmul_f64(a, b, s_primes=15, enable_outlier=False)
    assert float(np.linalg.norm(got - (a @ b)) / np.linalg.norm(a @ b)) < 1e-14
    _, mode = tpu_bf16_matmul(np.ones((64, 64), dtype=np.float32), np.ones((64, 64), dtype=np.float32))
    assert mode in ("governor_dense_zero_regret", "tpu_dense_bf16")

    # 2. Verify bit-packed Rademacher Freivalds works on > 64 cols and catches sign-flips
    af, bf = rng.standard_normal((16, 80)), rng.standard_normal((80, 130))
    cf = af @ bf
    ok, failed, _ = rs.check_freivalds(af, bf, cf, 16, 130, 80, 2, 42)
    assert ok is True and failed == []
    cf_bad = cf.copy(); cf_bad[7, 129] = -cf_bad[7, 129]
    ok_b, failed_b, _ = rs.check_freivalds(af, bf, cf_bad, 16, 130, 80, 2, 42)
    assert ok_b is False and 7 in failed_b

    # 3. Verify 2-slot KS ring reuse on CPU device + 0-lvl fast path untouched
    r0 = get_ks_ring_buf(torch.device("cpu"), 0, "t", 64, torch.int8)
    r2 = get_ks_ring_buf(torch.device("cpu"), 2, "t", 64, torch.int8)
    assert r0.data_ptr() == r2.data_ptr()
    z_src = (GK_DIR / "cuda_ozaki_0lvl.py").read_text(encoding="utf-8")
    assert ".item()" not in z_src.split("if enable_outlier:", 1)[0]
