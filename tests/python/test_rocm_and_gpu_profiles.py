# SPDX-License-Identifier: MIT
"""Local Tier 0 ROCm, Wave64, Compat Header & Multi-Vendor Profiles Tests (`<= 150L`)."""

from __future__ import annotations

import pathlib
import re
import sys

import pytest
import torch

GK_DIR = pathlib.Path(__file__).resolve().parents[2] / "gpu_kernels"
if str(GK_DIR) not in sys.path:
    sys.path.insert(0, str(GK_DIR))

import apex_fmm._gpu_dispatch as gd
from apex_fmm import _apex_fmm_rs as rs
from apex_fmm.contracts import AblationFlags
from gpu_governor import GPU_PROFILES, gpu_profile_for_name, select_gpu_ks_levels
from rocm_driver import get_hipcc_compile_cmd, get_rocm_gcn_arch
from test_gpu_abi_static_guard import _extract_extern_c_signatures


def test_multi_vendor_8_new_profiles_rust_python_exact_parity() -> None:
    cases = [
        ("AMD Instinct MI300X", "MI300X"),
        ("AMD Instinct MI250X", "MI250X"),
        ("AMD Radeon RX 7900 XTX", "RX7900XTX"),
        ("Apple M3 Pro", "APPLE_SILICON"),
        ("Apple M3 Max", "APPLE_M3_MAX"),
        ("Apple M4 Max", "APPLE_M4_MAX"),
        ("Intel Data Center GPU Max 1550", "INTEL_PVC_MAX1550"),
        ("Intel Arc A770", "INTEL_ARC"),
    ]
    shapes = [(16, 4096, 4096), (256, 256, 256), (1024, 1024, 1024), (4096, 4096, 4096), (8192, 8192, 8192), (16384, 16384, 16384)]
    for name, expected in cases:
        prof = gpu_profile_for_name(name)
        assert prof == GPU_PROFILES[expected], f"{name} resolved to {prof.name} != {expected}"
        for dt in ("fp64", "bf16", "fp16", "fp32"):
            for m, n, k in shapes:
                py_lvl = select_gpu_ks_levels(m, n, k, dtype=dt, profile=prof, enable_2lvl=True)
                rs_lvl = rs.gpu_ks_levels_governor(m, n, k, dt, name, True)
                assert py_lvl == rs_lvl, f"Parity mismatch on {name} {dt} {(m, n, k)}: py={py_lvl} vs rs={rs_lvl}"

    # Verify FP32 stays zero-regret below N* and triggers KS-1 above N* on Apple Silicon & Intel Arc.
    assert select_gpu_ks_levels(1024, 1024, 1024, dtype="fp32", profile=GPU_PROFILES["APPLE_SILICON"]) == 0
    assert select_gpu_ks_levels(16384, 16384, 16384, dtype="fp32", profile=GPU_PROFILES["APPLE_SILICON"]) == 1
    assert select_gpu_ks_levels(1024, 1024, 1024, dtype="fp32", profile=GPU_PROFILES["INTEL_ARC"]) == 0
    assert select_gpu_ks_levels(16384, 16384, 16384, dtype="fp32", profile=GPU_PROFILES["INTEL_ARC"]) == 1


def test_wave64_compat_header_and_portable_triton_rint() -> None:
    compat = (GK_DIR / "apex_gpu_compat.h").read_text(encoding="utf-8")
    assert len(compat.splitlines()) <= 90
    for tok in ("#ifdef __HIPCC__", "hipblasLtMatmul", "typedef uint64_t apex_mask_t;", "APEX_WARP_SIZE", "__popcll"):
        assert tok in compat

    for cu_file in sorted(GK_DIR.glob("*.cu")):
        src = cu_file.read_text(encoding="utf-8")
        assert '#include "apex_gpu_compat.h"' in src, f"{cu_file.name} missing apex_gpu_compat.h"
        for bad_inc in ("<cuda_runtime.h>", "<cuda_fp16.h>", "<cublasLt.h>"):
            assert bad_inc not in src, f"{cu_file.name} still has direct {bad_inc}"

    for wf in ("cuda_ks_ozaki_kernel.cu", "cuda_ozaki_proj.cu", "cuda_ozaki_amax_tau.cu"):
        src = (GK_DIR / wf).read_text(encoding="utf-8")
        assert "threadIdx.x & 31" not in src, f"Wave64 bug in {wf}: threadIdx.x & 31"
        assert "off = 16" not in src, f"Wave64 bug in {wf}: off = 16"
        assert "__ballot_sync" not in src and "__shfl_down_sync" not in src

    batched = (GK_DIR / "cuda_ozaki_batched.cu").read_text(encoding="utf-8")
    assert "#ifdef __HIPCC__" in batched and "if (found <= 0)" in batched

    tr_src = (GK_DIR / "triton_ks_ozaki.py").read_text(encoding="utf-8")
    assert "tl.floor(s_f32 * inv_p_f32 + 0.5)" in tr_src
    assert "tl.math.rint" not in tr_src and "tl.extra.cuda.libdevice.rint" not in tr_src


def test_rocm_driver_abi_parity_hipcc_cmd_and_hip_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    cu_sigs = _extract_extern_c_signatures()
    rocm_src = (GK_DIR / "rocm_driver.py").read_text(encoding="utf-8")
    assert len(rocm_src.splitlines()) <= 115
    arg_re = re.compile(r"lib\.([a-zA-Z0-9_]+)\.argtypes\s*=\s*\[([^\]]*)\]")
    ret_re = re.compile(r"lib\.([a-zA-Z0-9_]+)\.restype\s*=\s*([a-zA-Z0-9_]+)")
    py_sigs = {name: [t.strip() for t in body.split(",") if t.strip()] for name, body in arg_re.findall(rocm_src)}
    py_rets = dict(ret_re.findall(rocm_src))
    for name, (exp_ret, exp_params) in cu_sigs.items():
        assert py_sigs.get(name) == exp_params, f"ROCm ABI mismatch on {name}: {py_sigs.get(name)} vs {exp_params}"
        if exp_ret != "void":
            assert py_rets.get(name) == exp_ret, f"ROCm restype mismatch on {name}: {py_rets.get(name)} vs {exp_ret}"

    cmd = get_hipcc_compile_cmd("gfx942", pathlib.Path("/tmp/a.so"), [pathlib.Path("/tmp/k.cu")])
    assert cmd[:6] == ["hipcc", "-O3", "-x", "hip", "--offload-arch=gfx942", "-fPIC"] and "-lhipblaslt" in cmd

    class _FakeProps:
        gcnArchName = "gfx942:sramecc+:xnack-"

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx: _FakeProps())
    assert get_rocm_gcn_arch() == "gfx942"

    # Verify monkeypatched `torch.version.hip` routes `_gpu_dispatch` into `rocm` branch with honest Freivalds!
    called = {"rocm": False}
    def _fake_comp(): return object()
    def _fake_oz(_lib, a, b, **_kw):
        called["rocm"] = True
        return torch.matmul(a, b), 1024
    monkeypatch.setattr(torch.version, "hip", "6.2.0")
    monkeypatch.setitem(gd._CACHE, "rocm", (_fake_comp, _fake_oz, lambda *_a, **_k: 0, lambda _k: 15, None))
    a, b = torch.randn((8, 8), dtype=torch.float64), torch.randn((8, 8), dtype=torch.float64)
    res = gd.try_cuda_or_rocm_dispatch(a, b, "ozaki_ks_wrap", AblationFlags())
    assert res is not None and called["rocm"] is True
    assert res[1]["execution_backend"] == "rocm" and res[1]["freivalds_checked"] is True and res[1]["freivalds_passed"] is True
    assert res[1]["cob_fused"] is False and torch.allclose(res[0], a @ b)
    gd._CACHE.pop("rocm", None)
