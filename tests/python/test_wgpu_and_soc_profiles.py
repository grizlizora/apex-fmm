# SPDX-License-Identifier: MIT
"""Local Tier 0 Live `wgpu` Python-to-Rust & SoC/Mobile Profiles Tests (`<= 140L`)."""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
GK_DIR = REPO_ROOT / "gpu_kernels"
if str(GK_DIR) not in sys.path:
    sys.path.insert(0, str(GK_DIR))

from apex_fmm import _apex_fmm_rs as rs
from gpu_governor import GPU_PROFILES, gpu_profile_for_name, select_gpu_ks_levels


def test_soc_and_mobile_4_new_profiles_rust_python_exact_parity() -> None:
    cases = [
        ("NVIDIA GB10 DGX Spark", "DGX_SPARK"),
        ("DGX Spark", "DGX_SPARK"),
        ("AMD Radeon 8060S Strix Halo", "AMD_STRIX_HALO"),
        ("AMD Radeon 890M", "AMD_STRIX_HALO"),
        ("gfx1151", "AMD_STRIX_HALO"),
        ("Qualcomm Adreno X1-85 Snapdragon", "QUALCOMM_ADRENO"),
        ("ARM Immortalis-G925", "ARM_MALI"),
        ("Mali-G720", "ARM_MALI"),
    ]
    shapes = [(16, 4096, 4096), (256, 256, 256), (1024, 1024, 1024), (4096, 4096, 4096), (8192, 8192, 8192), (16384, 16384, 16384)]
    for name, expected in cases:
        prof = gpu_profile_for_name(name)
        assert prof == GPU_PROFILES[expected], f"{name} resolved to {prof.name} != {expected}"
        for dt in ("fp64", "bf16", "fp16", "fp32"):
            for m, n, k in shapes:
                py_lvl = select_gpu_ks_levels(m, n, k, dtype=dt, profile=prof, enable_2lvl=True)
                rs_lvl = rs.gpu_ks_levels_governor(m, n, k, dt, name, True)
                assert py_lvl == rs_lvl, f"Mismatch on {name} {dt} {(m, n, k)}: py={py_lvl} vs rs={rs_lvl}"

    # Verify AMD Radeon RX 7900 XTX still resolves cleanly after Strix Halo insertion!
    assert gpu_profile_for_name("AMD Radeon RX 7900 XTX") == GPU_PROFILES["RX7900XTX"]


def test_live_python_to_rust_wgpu_matmul_f32() -> None:
    info = rs.wgpu_adapter_info()
    if info is None:
        pytest.skip("No live wgpu GPU adapter available on headless host")
    adapter_name, backend_name = info
    assert adapter_name and backend_name

    rng = np.random.default_rng(42)
    # 1. Square 64x64 via wgpu (Metal on MacBook, Vulkan/DX12 on Linux/Windows)
    a64 = np.ascontiguousarray(rng.standard_normal((64, 64)).astype(np.float32))
    b64 = np.ascontiguousarray(rng.standard_normal((64, 64)).astype(np.float32))
    raw64, tel64 = rs.wgpu_matmul_f32_py(a64, b64, 64, 64, 64, False)
    c64 = np.frombuffer(raw64, dtype=np.float32).reshape(64, 64)
    ref64 = a64.astype(np.float64) @ b64.astype(np.float64)
    rel64 = float(np.linalg.norm(c64.astype(np.float64) - ref64) / np.linalg.norm(ref64))
    assert tel64["mode_used"] == "wgpu_governor_dense_zero_regret" and rel64 < 1e-5

    # 2. Odd (67, 73) @ (73, 71) with force_ks1=True (7 wgpu GEMMs + 3-strip peeling)
    ao = np.ascontiguousarray(rng.standard_normal((67, 73)).astype(np.float32))
    bo = np.ascontiguousarray(rng.standard_normal((73, 71)).astype(np.float32))
    rawo, telo = rs.wgpu_matmul_f32_py(ao, bo, 67, 71, 73, True)
    co = np.frombuffer(rawo, dtype=np.float32).reshape(67, 71)
    refo = ao.astype(np.float64) @ bo.astype(np.float64)
    relo = float(np.linalg.norm(co.astype(np.float64) - refo) / np.linalg.norm(refo))
    assert telo["mode_used"] == "wgpu_ks1_peeled" and telo["ks_levels"] == 1 and relo < 1e-5


def test_k1_line_limits() -> None:
    wgpu_dir = REPO_ROOT / "crates" / "apex-fmm-wgpu"
    for p in (
        wgpu_dir / "shaders" / "tiled_matmul_f32.wgsl",
        wgpu_dir / "src" / "context.rs",
        wgpu_dir / "src" / "lib.rs",
        REPO_ROOT / "crates" / "apex-fmm-core" / "src" / "gpu_profiles.rs",
        REPO_ROOT / "crates" / "apex-fmm-py" / "src" / "wgpu_py.rs",
        REPO_ROOT / "crates" / "apex-fmm-py" / "src" / "lib.rs",
        GK_DIR / "gpu_profiles.py",
    ):
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 135, f"K1 FAIL on {p}"
    assert len((wgpu_dir / "tests" / "gs1_wgpu_live.rs").read_text(encoding="utf-8").splitlines()) <= 150
