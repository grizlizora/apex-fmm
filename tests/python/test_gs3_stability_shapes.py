# SPDX-License-Identifier: MIT
"""GS-3, D1, D2, D4 & D8 Oracles: zero Freivalds repair, active Outlier Split, spectral U*S*V^T,
sign-flip Freivalds, determinism, 3-Tier Colab Guard, and MPS zero-crash dispatch.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from apex_fmm import _apex_fmm_rs as rs
from apex_fmm.colab_runner import colab_run_script, scrub_secrets
from apex_fmm.contracts import AblationFlags
from apex_fmm.suites import build_matrix_pair
from apex_fmm.torch_ops import apex_matmul


def test_d1_d2_gaussian_zero_regret_and_spectral_usvt_kappas() -> None:
    a_g, b_g = build_matrix_pair((32, 32, 32), "gaussian", seed=11)
    got_g, tel_g = apex_matmul(a_g, b_g)
    got_g2, _ = apex_matmul(a_g, b_g)
    assert torch.equal(got_g, got_g2), "D8 bit-exact determinism failed"
    ref_g = torch.matmul(a_g, b_g)
    assert tel_g["outlier_gate_active"] is False and tel_g["outlier_nnz_a"] == 0
    assert tel_g["freivalds_initial_passed"] is True and tel_g["freivalds_repaired_rows"] == 0
    assert float(torch.linalg.norm(got_g - ref_g) / torch.linalg.norm(ref_g)) < 1e-14

    # True spectral U*Sigma*V^T across kappa in {1e2, 1e6, 1e12} (D8).
    for kappa in ("1e2", "1e6", "1e12"):
        a_s, b_s = build_matrix_pair((28, 28, 28), f"spectral_kappa_{kappa}", seed=17)
        got_s, tel_s = apex_matmul(a_s, b_s)
        ref_s = torch.matmul(a_s, b_s)
        assert tel_s["outlier_gate_active"] is False, f"Zero-Regret must stay OFF on spectral kappa={kappa}"
        assert tel_s["freivalds_initial_passed"] is True and tel_s["freivalds_repaired_rows"] == 0
        assert float(torch.linalg.norm(got_s - ref_s) / torch.linalg.norm(ref_s)) < 1e-13


def test_d2_heavy_tail_outliers_save_primes_peeling_and_decode_guard() -> None:
    a_ht, b_ht = build_matrix_pair((37, 29, 41), "heavy_tail_1_over_r", seed=19)
    got_ht, tel_on = apex_matmul(a_ht, b_ht)
    _, tel_off = apex_matmul(a_ht, b_ht, flags=AblationFlags(enable_outlier_split=False))
    ref_ht = torch.matmul(a_ht, b_ht)
    assert tel_on["outlier_gate_active"] is True and tel_on["outlier_nnz_a"] > 0
    assert tel_on["num_primes"] + 2 <= tel_off["num_primes"]
    assert tel_on["freivalds_initial_passed"] is True and tel_on["freivalds_repaired_rows"] == 0
    assert float(torch.linalg.norm(got_ht - ref_ht) / torch.linalg.norm(ref_ht)) < 1e-13

    metrics = rs.plan_shape_metrics(777, 5120, 12288, 2, True)
    assert metrics["core_shape"] == [776, 5120, 12288] and metrics["waste_ratio"] == 0.0
    assert metrics["sm_utilization"] >= 0.94 and metrics["fixup_bytes"] <= 19_400_000

    a_dec, b_dec = build_matrix_pair((16, 64, 64), "gaussian", seed=21)
    _, tel_dec = apex_matmul(a_dec, b_dec, mode="hybrid_iib")
    assert tel_dec["mode_used"] == "dense_decode_fallback"


def test_d4_d8_freivalds_sign_flip_mps_zero_crash_and_guards(tmp_path: Path) -> None:
    a, b = build_matrix_pair((16, 16, 16), "gaussian", seed=33)
    c = torch.matmul(a, b)
    a_np, b_np, c_np = a.numpy(), b.numpy(), c.numpy()
    passed, failed, _ = rs.check_freivalds(a_np, b_np, c_np, 16, 16, 16, 3, 42)
    assert passed is True and failed == []

    # Sign-flip negative test (`U4`, `D8`).
    c_flip = c_np.copy()
    c_flip[7, 4] = -c_flip[7, 4]
    passed2, failed2, _ = rs.check_freivalds(a_np, b_np, c_flip, 16, 16, 16, 3, 42)
    assert passed2 is False and 7 in failed2

    # K4 scrubbing & 3-Tier Colab Guard check.
    leaked = 'Bearer ya29.secretToken123 {"refresh_token": "1//abcDEF456", "password": "pw"}'
    scrubbed = scrub_secrets(leaked)
    assert "ya29." not in scrubbed and "1//abcDEF456" not in scrubbed and '"pw"' not in scrubbed
    dummy = tmp_path / "gpu_kernels" / "dummy.py"
    dummy.parent.mkdir(parents=True)
    dummy.write_text("print('ok')\n", encoding="utf-8")
    with pytest.raises(PermissionError):
        colab_run_script(dummy, gpu="H100", allow_tier2=False)

    # D4 & F3: MPS zero-crash dispatch + numeric accuracy assertion when Apple Silicon MPS is available.
    if torch.backends.mps.is_available():
        am = a.to(dtype=torch.float32, device="mps")
        bm = b.to(dtype=torch.float32, device="mps")
        out_m, tel_m = apex_matmul(am, bm)
        assert out_m.device.type == "mps" and out_m.dtype == torch.float32
        assert tel_m["execution_backend"] == "mps"
        rel_m = float(torch.linalg.norm(out_m.to("cpu").to(torch.float64) - c) / torch.linalg.norm(c))
        assert rel_m < 1e-5, f"MPS output numeric accuracy failed: {rel_m}"
