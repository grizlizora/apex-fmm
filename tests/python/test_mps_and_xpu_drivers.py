# SPDX-License-Identifier: MIT
"""Local Tier 0 Live Apple Silicon MPS & Mock-Free Intel XPU Tests (`<= 150L`, `< 5 s`)."""

from __future__ import annotations

import pathlib
import sys

import pytest
import torch

GK_DIR = pathlib.Path(__file__).resolve().parents[2] / "gpu_kernels"
if str(GK_DIR) not in sys.path:
    sys.path.insert(0, str(GK_DIR))

from apex_fmm.benchmark import run_benchmark_suite
from apex_fmm.contracts import detect_device, device_supports_fp64
from apex_fmm.torch_ops import apex_matmul
from mps_driver import mps_matmul
from xpu_driver import xpu_has_fp64, xpu_lp_matmul, xpu_ozaki_matmul_f64


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple Silicon MPS required")
def test_live_apple_silicon_mps_decode_zero_regret_ks1_and_benchmark() -> None:
    dev = torch.device("mps")
    torch.manual_seed(42)

    # 1. Decode M=16 fast-path on live MPS
    ad, bd = torch.randn((16, 64), dtype=torch.float32, device=dev), torch.randn((64, 64), dtype=torch.float32, device=dev)
    od, td = mps_matmul(ad, bd)
    assert td["mode_used"] == "dense_decode_fallback" and td["execution_backend"] == "mps"
    assert torch.allclose(od, torch.matmul(ad, bd), atol=1e-4)

    # 2. Zero-regret Governor dense on 256^2 & 1024^2 (FP32 and FP16)
    for n, dt, tol in ((256, torch.float32, 1e-4), (1024, torch.float32, 1e-3), (256, torch.float16, 2e-2)):
        a = torch.randn((n, n), dtype=dt, device=dev)
        b = torch.randn((n, n), dtype=dt, device=dev)
        out, tel = mps_matmul(a, b)
        assert tel["mode_used"] == "governor_dense_zero_regret" and tel["execution_backend"] == "mps"
        rel = float(torch.linalg.norm((out - torch.matmul(a, b)).float()) / torch.linalg.norm(torch.matmul(a, b).float()))
        assert rel < tol

    # 3. Exact 1-level KS + 3-strip dynamic peeling on odd non-multiple (129, 131, 133) in FP32 & FP16
    for dt, tol in ((torch.float32, 1e-5), (torch.float16, 2e-2)):
        a_odd = torch.randn((129, 133), dtype=dt, device=dev)
        b_odd = torch.randn((133, 131), dtype=dt, device=dev)
        out_k, tel_k = mps_matmul(a_odd, b_odd, force_ks1=True)
        ref_k = torch.matmul(a_odd.to("cpu").to(torch.float64), b_odd.to("cpu").to(torch.float64))
        rel_k = float(torch.linalg.norm(out_k.to("cpu").to(torch.float64) - ref_k) / torch.linalg.norm(ref_k))
        assert tel_k["mode_used"] == "hybrid_iib_exact_ks1_mps" and tel_k["execution_backend"] == "mps"
        assert rel_k < tol, f"MPS KS-1 odd {dt} rel={rel_k}"

    # 4. End-to-end `apex_matmul` + `run_benchmark_suite(device="mps")` with honest FP64 policy!
    out_api, tel_api = apex_matmul(ad, bd, mode="ozaki_ks_wrap")
    assert out_api.device.type == "mps" and tel_api["execution_backend"] == "mps"
    assert not device_supports_fp64("mps") and "MPS" in detect_device("mps").device_name

    report = run_benchmark_suite(suites={"hpl", "llm", "stress"}, device="mps", seed=42)
    by_dtype = {r["dtype"]: r for r in report["results"]}
    assert by_dtype["bfloat16"]["backend"] == "mps"
    assert by_dtype["float32"]["backend"] == "mps"
    assert by_dtype["float64"]["backend"] == "cpu"
    assert by_dtype["float64"]["extra"]["fp64_mps_policy"] == "cpu_accelerate_amx_no_metal_fp64"


def test_mock_free_xpu_ozaki_7x19_exactness_and_lp_ks1() -> None:
    torch.manual_seed(42)
    cpu = torch.device("cpu")
    assert isinstance(xpu_has_fp64(), bool)

    # 1. Gaussian 64^2 & non-multiple 77x93 @ 93x61 (`< 1e-14`)
    for m, n, k in ((64, 64, 64), (77, 61, 93)):
        a, b = torch.randn((m, k), dtype=torch.float64), torch.randn((k, n), dtype=torch.float64)
        got, tel = xpu_ozaki_matmul_f64(a, b, mm_device=cpu)
        ref = torch.matmul(a, b)
        rel = float(torch.linalg.norm(got - ref) / torch.linalg.norm(ref))
        assert tel["mode_used"] == "xpu_arc_ozaki_7x19" and rel < 1e-14, f"XPU {(m,n,k)} rel={rel}"

    # 2. Negative / heavy cancellation (`acc_hi == -1`)
    a_can = torch.zeros((32, 32), dtype=torch.float64)
    b_can = torch.zeros((32, 32), dtype=torch.float64)
    a_can[:, 0], a_can[:, 1], b_can[0, :], b_can[1, :] = 1.0, -1.0, 1.0, 1.0 + 1e-9
    got_c, _ = xpu_ozaki_matmul_f64(a_can, b_can, mm_device=cpu)
    ref_c = torch.matmul(a_can, b_can)
    assert float(torch.linalg.norm(got_c - ref_c) / torch.linalg.norm(ref_c)) < 1e-14

    # 3. SuiteSparse D=1e4 with (0, 0) spike
    a_sp, b_sp = torch.randn((96, 96), dtype=torch.float64), torch.randn((96, 96), dtype=torch.float64)
    a_sp[0, 0], a_sp[41, 23], b_sp[17, 55] = 1e4, -1e4, 1e4
    got_sp, _ = xpu_ozaki_matmul_f64(a_sp, b_sp, enable_outlier=True, mm_device=cpu)
    ref_sp = torch.matmul(a_sp, b_sp)
    assert float(torch.linalg.norm(got_sp - ref_sp) / torch.linalg.norm(ref_sp)) < 1e-14

    # 4. XPU LP KS-1 odd shape + decode fallback
    a_o, b_o = torch.randn((65, 69), dtype=torch.float32), torch.randn((69, 67), dtype=torch.float32)
    got_lp, tel_lp = xpu_lp_matmul(a_o, b_o, force_ks1=True)
    assert tel_lp["mode_used"] == "hybrid_iib_exact_ks1_xpu"
    assert float(torch.linalg.norm(got_lp - (a_o @ b_o)) / torch.linalg.norm(a_o @ b_o)) < 1e-5
    _, tel_dec = xpu_lp_matmul(torch.randn((16, 64)), torch.randn((64, 64)))
    assert tel_dec["mode_used"] == "dense_decode_fallback"


def test_static_k1_and_xpu_zero_forbidden_imports() -> None:
    xpu_src = (GK_DIR / "xpu_driver.py").read_text(encoding="utf-8")
    for bad in ("ipex", "triton", "cuda_driver", "import jax"):
        assert bad not in xpu_src, f"Forbidden import {bad!r} in xpu_driver.py"
    for fname in ("gpu_profiles.py", "gpu_governor.py", "rocm_driver.py", "mps_driver.py", "xpu_driver.py"):
        assert len((GK_DIR / fname).read_text(encoding="utf-8").splitlines()) <= 135
