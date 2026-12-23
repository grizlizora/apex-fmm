# SPDX-License-Identifier: MIT
""" Global 15-Criteria Hardening Tests (`#10`, `#14`, `#15`, `<= 150L`, Tier 0 Local Mac)."""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest
import torch

GK_DIR = pathlib.Path(__file__).resolve().parents[2] / "gpu_kernels"
if str(GK_DIR) not in sys.path:
    sys.path.insert(0, str(GK_DIR))

import apex_fmm._gpu_dispatch as gd
from apex_fmm import _apex_fmm_rs as rs
from apex_fmm import build_capabilities
from apex_fmm.benchmark import run_benchmark_suite
from apex_fmm.colab_runner import _bundle_gpu_script
from apex_fmm.contracts import AblationFlags
from apex_fmm.torch_ops import apex_matmul
from gpu_profiles import gpu_profile_for_name
from rocm_driver import ozaki_ks_rocm
from tpu_ozaki_consts import build_tpu_crt_tables, freivalds_fp64
from tpu_ozaki_jax import tpu_bf16_matmul, tpu_ozaki_matmul_f64
from xpu_driver import xpu_lp_matmul, xpu_ozaki_matmul_f64


def test_extreme_scale_fp64_and_freivalds_nan_safety() -> None:
    rng = np.random.default_rng(10)
    a0, b0 = rng.standard_normal((16, 16)), rng.standard_normal((16, 16))
    for sa, sb in ((1e200, 1e-200), (1e-200, 1e100)):
        a, b = a0 * sa, b0 * sb
        ref = a @ b
        out_rs, tel_rs = apex_matmul(torch.from_numpy(a), torch.from_numpy(b))
        assert tel_rs["freivalds_passed"] is True
        assert float(np.linalg.norm(out_rs.numpy() - ref) / np.linalg.norm(ref)) < 1e-13
        out_tpu = tpu_ozaki_matmul_f64(a, b, s_primes=15)
        assert float(np.linalg.norm(out_tpu - ref) / np.linalg.norm(ref)) < 1e-13
        out_xpu, _ = xpu_ozaki_matmul_f64(torch.from_numpy(a), torch.from_numpy(b), s_primes=15, mm_device=torch.device("cpu"))
        assert float(np.linalg.norm(out_xpu.numpy() - ref) / np.linalg.norm(ref)) < 1e-13

    # Exact cancellation `[1e200, -1e200] @ [[1e200], [1e200]] = 0.0` (must NOT become NaN!).
    ac = np.array([[1e200, -1e200], [1e200, -1e200]], dtype=np.float64)
    bc = np.array([[1e200, 1e200], [1e200, 1e200]], dtype=np.float64)
    out_c, tel_c = apex_matmul(torch.from_numpy(ac), torch.from_numpy(bc))
    assert tel_c["freivalds_passed"] is True and np.all(out_c.numpy() == 0.0)
    assert np.all(tpu_ozaki_matmul_f64(ac, bc, s_primes=15) == 0.0)

    # `freivalds_fp64` MUST return False on NaN in c or a, and `build_tpu_crt_tables` bounds s_primes.
    c_nan = (a0 @ b0).copy(); c_nan[0, 0] = np.nan
    assert freivalds_fp64(np, a0, b0, c_nan) is False
    a_nan = a0.copy(); a_nan[0, 0] = np.nan
    assert freivalds_fp64(np, a_nan, b0, a0 @ b0) is False
    assert np.isnan(tpu_ozaki_matmul_f64(a_nan, b0)[0, 0])
    with pytest.raises(ValueError): build_tpu_crt_tables(0)
    with pytest.raises(ValueError): build_tpu_crt_tables(17)
    _, tpu_mode = tpu_bf16_matmul(np.ones((64, 64), dtype=np.float32), np.ones((64, 64), dtype=np.float32))
    assert tpu_mode in ("governor_dense_zero_regret", "tpu_dense_bf16") and tpu_mode != "hybrid_iib_exact_ks1_tpu"


def test_profile_matcher_sxm4_sxm2_m40_rust_python_parity() -> None:
    cases = [
        ("NVIDIA A100-SXM4-80GB", "A100"), ("NVIDIA A100-SXM4-40GB", "A100"),
        ("Tesla V100-SXM2-16GB", "L4"), ("Tesla M40", "L4"), ("Quadro M2000", "L4"),
        ("Apple M4 Max", "APPLE_M4_MAX"), ("Apple M3 Pro", "APPLE_SILICON"),
    ]
    for name, exp in cases:
        prof = gpu_profile_for_name(name)
        assert prof.name == exp and (prof.name != "APPLE_SILICON" or "Apple" in name)
        for dt in ("fp64", "bf16", "fp32"):
            assert rs.gpu_ks_levels_governor(8192, 8192, 8192, dt, name, True) >= 0
    assert rs.gpu_ks_levels_governor(8192, 8192, 8192, "fp64", "NVIDIA A100-SXM4-80GB", True) >= 1
    assert rs.gpu_ks_levels_governor(8192, 8192, 8192, "fp64", "NVIDIA A100-SXM4-40GB", True) >= 1


def test_pyo3_torch_ops_rocm_and_xpu_input_guards() -> None:
    a, b, c = np.ones((4, 4)), np.ones((4, 4)), np.ones((4, 4))
    with pytest.raises(ValueError): rs.check_freivalds(a, b, c, 8, 8, 8, 2, 42)
    with pytest.raises(ValueError): rs.check_freivalds(a, b, c, 0, 4, 4, 2, 42)
    with pytest.raises(ValueError): rs.plan_shape_metrics(64, 64, 64, 99, True)
    with pytest.raises(ValueError): rs.plan_shape_metrics(0, 64, 64, 1, True)
    with pytest.raises(ValueError): apex_matmul(torch.ones((4, 5)), torch.ones((6, 4)), mode="hybrid_iib")
    with pytest.raises(ValueError): apex_matmul(torch.ones((2, 4, 4)), torch.ones((4, 4)), mode="hybrid_iib")
    # Task 3 guards: `xpu_lp_matmul` rejects fp64; `ozaki_ks_rocm` rejects non-CUDA/bad shapes.
    with pytest.raises(ValueError): xpu_lp_matmul(torch.ones((40, 40), dtype=torch.float64), torch.ones((40, 40), dtype=torch.float64))
    with pytest.raises(ValueError): ozaki_ks_rocm(None, torch.ones((8, 8), dtype=torch.float64), torch.ones((8, 8), dtype=torch.float64))  # type: ignore[arg-type]


def test_live_mps_wgpu_nonfinite_noncontig_odd_and_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    caps = build_capabilities()
    # Live wgpu Metal: OOB rejection (no panic!), Inf KS-1 isolation, odd & non-contiguous, end-to-end dispatch!
    if rs.wgpu_adapter_info() is not None:
        assert caps["wgpu"]["available"] is True and caps["backends"]["wgpu"] is True
        with pytest.raises(ValueError): rs.wgpu_matmul_f32_py(np.ones(4, np.float32), np.ones(4, np.float32), 4, 4, 4, True)
        a_inf = np.ones((40, 40), dtype=np.float32); a_inf[0, 0] = np.inf
        b_one = np.ones((40, 40), dtype=np.float32)
        raw, wt = rs.wgpu_matmul_f32_py(a_inf, b_one, 40, 40, 40, True)
        c_inf = np.frombuffer(raw, dtype=np.float32).reshape(40, 40)
        assert wt["mode_used"] == "wgpu_nonfinite_dense" and np.all(np.isfinite(c_inf[1:]))
        a_nc = torch.randn((19, 17), dtype=torch.float32).T
        b_nc = torch.randn((19, 13), dtype=torch.float32)
        out_w, tel_w = apex_matmul(a_nc, b_nc, use_wgpu=True)
        assert tel_w["execution_backend"] == "wgpu" and torch.allclose(out_w, a_nc @ b_nc, atol=1e-4, rtol=1e-4)
        out_op_w = torch.ops.apex_fmm.matmul(a_nc, b_nc, device="wgpu")
        assert torch.allclose(out_op_w, a_nc @ b_nc, atol=1e-4, rtol=1e-4)
        bench_w = run_benchmark_suite(suites={"llm"}, device="wgpu", seed=42)
        assert any(r["backend"] == "wgpu" for r in bench_w["results"])

    # Live Apple MPS: Inf KS-1 isolation + non-contiguous + odd 1x1 & 17x19.
    if torch.backends.mps.is_available():
        from mps_driver import mps_matmul
        dev = torch.device("mps")
        a_m = torch.ones((40, 40), dtype=torch.float32, device=dev); a_m[0, 0] = float("inf")
        b_m = torch.ones((40, 40), dtype=torch.float32, device=dev)
        out_m, tel_m = mps_matmul(a_m, b_m, force_ks1=True)
        assert tel_m["mode_used"] == "nonfinite_dense_fallback" and bool(torch.isfinite(out_m[1:]).all().item())
        for sh in ((1, 1, 1), (17, 19, 13)):
            am = torch.randn((sh[2], sh[0]), dtype=torch.float32, device=dev).T
            bm = torch.randn((sh[2], sh[1]), dtype=torch.float32, device=dev)
            om, _ = mps_matmul(am, bm)
            assert torch.allclose(om.cpu(), (am.cpu() @ bm.cpu()), atol=1e-4, rtol=1e-4)

    # Bundler includes `apex_gpu_compat.h`, `fast_tel` is honest, missing `triton` keeps Ozaki alive, MPS fallback reason recorded!
    bundled = _bundle_gpu_script(GK_DIR / "colab_tier1_l4_verify.py")
    try: assert "apex_gpu_compat.h" in bundled.read_text(encoding="utf-8")
    finally: bundled.unlink(missing_ok=True)
    assert gd.fast_tel("m", "cuda")["freivalds_passed"] is False and gd.fast_tel("m", "cuda")["freivalds_checked"] is False
    gd._CACHE.pop("cuda", None)
    monkeypatch.setitem(sys.modules, "triton_outlier_bf16", None)
    monkeypatch.setattr(torch.version, "hip", None)
    assert gd.try_cuda_or_rocm_dispatch(torch.ones((4, 4), dtype=torch.float64), torch.ones((4, 4), dtype=torch.float64), "hybrid_iib", AblationFlags()) is None
    assert gd._CACHE.get("cuda") is not None and gd._CACHE["cuda"][1] is not None and gd._CACHE["cuda"][4] is None
    gd._CACHE.pop("cuda", None)
    monkeypatch.setitem(gd._CACHE, "mps", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert gd.try_mps_dispatch(torch.ones((4, 4), dtype=torch.float32), torch.ones((4, 4), dtype=torch.float32), "hybrid_iib") is None
    assert "mps_runtime_error" in (gd.pop_last_fallback_reason() or "")
    gd._CACHE.pop("mps", None)
