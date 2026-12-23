# SPDX-License-Identifier: MIT
"""External Industry Proof & 100-Trial Property-Based Fuzzing (``, `<= 150L`, Tier 0 Local)."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

from apex_fmm.cli import main as cli_main
from apex_fmm.external_proof import (
    parse_matrix_market,
    verify_higham_gallery_decimal50,
    verify_matrix_market_fixture,
    verify_netlib_cblas_conformance,
)
from apex_fmm.torch_ops import apex_matmul

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_higham_nist_gallery_against_50_digit_decimal_oracle() -> None:
    res = verify_higham_gallery_decimal50(n=16)
    assert res["zero_posthoc_offset"] is True and res["passed"] is True
    assert set(res["matrices"].keys()) == {"hilbert", "wilkinson", "kahan", "pascal", "frank", "moler"}
    for name, info in res["matrices"].items():
        assert info["pass"] is True and info["freivalds_passed"] is True, f"Higham {name} failed: {info}"
        assert info["rel_fro_err"] < 1e-13, f"Higham {name} err={info['rel_fro_err']}"


def test_matrix_market_symmetric_and_general_formats(tmp_path: Path) -> None:
    # 1. Standard symmetric SPD Poisson 2D fixture
    sym_res = verify_matrix_market_fixture()
    assert sym_res["passed"] is True and sym_res["rel_fro_err"] < 1e-14 and sym_res["shape"] == [36, 36]
    assert sym_res["freivalds_passed"] is True

    # 2. General non-symmetric Matrix Market coordinate real format
    gen_mtx = tmp_path / "general_rect.mtx"
    gen_mtx.write_text(
        "%%MatrixMarket matrix coordinate real general\n"
        "% Non-symmetric sparse test matrix\n"
        "5 4 5\n"
        "1 1 2.5\n2 3 -1.25\n3 2 4.0\n4 4 3.5\n5 1 -0.75\n",
        encoding="utf-8",
    )
    a = parse_matrix_market(gen_mtx)
    assert a.shape == (5, 4) and a[0, 0] == 2.5 and a[1, 2] == -1.25 and a[2, 1] == 4.0
    b = np.eye(4, dtype=np.float64) * 2.0
    got, tel = apex_matmul(torch.from_numpy(a), torch.from_numpy(b))
    assert tel["freivalds_passed"] is True
    assert float(np.linalg.norm(got.numpy() - (a @ b)) / np.linalg.norm(a @ b)) < 1e-14


def test_netlib_cblas_level3_conformance_on_libapex_fmm_core() -> None:
    res = verify_netlib_cblas_conformance()
    assert res["available"] is True, "Build release libapex_fmm_core via `cargo build --release -p apex-fmm-core`"
    assert res["passed"] is True and res["cases_passed"] == 24 and res["max_abs_err"] < 1e-12


def test_property_based_fuzz_100_seeded_trials_extreme_scales_and_spikes() -> None:
    rng = np.random.default_rng(20261223)
    for trial in range(100):
        m = int(rng.integers(1, 38))
        n = int(rng.integers(1, 38))
        k = int(rng.integers(1, 38))
        exp_a = int(rng.integers(-200, 201))
        lo_b, hi_b = max(-200, -240 - exp_a), min(200, 240 - exp_a)
        exp_b = int(rng.integers(lo_b, hi_b + 1))
        a = rng.standard_normal((m, k)) * (10.0 ** exp_a)
        b = rng.standard_normal((k, n)) * (10.0 ** exp_b)
        if trial % 4 == 0:
            a[0, 0] *= 1e4
            b[0, 0] *= -1e3
        ref = a @ b
        got_t, tel = apex_matmul(torch.from_numpy(a), torch.from_numpy(b), mode="ozaki_ks_wrap")
        got = got_t.numpy()
        scale = float(np.max(np.abs(ref)))
        rel = 0.0 if scale == 0.0 else float(np.linalg.norm((got - ref) / scale) / np.linalg.norm(ref / scale))
        assert tel["freivalds_passed"] is True, f"trial={trial} shape={(m, n, k)} exp={(exp_a, exp_b)} freivalds failed"
        assert rel < 1e-13, f"trial={trial} shape={(m, n, k)} exp={(exp_a, exp_b)} rel={rel}"


def test_live_artifacts_integrity_and_cli_verify_roundtrip() -> None:
    l4 = json.loads((REPO_ROOT / "benchmarks/results/live_nvidia_l4_71587e9.json").read_text(encoding="utf-8"))
    xla = json.loads((REPO_ROOT / "benchmarks/results/live_jax_xla_l4.json").read_text(encoding="utf-8"))
    assert l4["commit"] == "71587e9" and l4["zero_posthoc_offset"] is True and l4["tier1_verify"]["tier1_verified"] is True
    assert any(b["suite"] == "hpl_fp64_auto_4096" and b["speedup_vs_cublas_fp64"] == 13.069 for b in l4["benchmarks"])
    assert l4["extreme_numerical_checks"]["l4_nan_propagated"] is True
    assert xla["zero_posthoc_offset"] is True and xla["freivalds_sign_flip_caught"] is True
    assert not (REPO_ROOT / "benchmarks/results/tier1_t4_verified.json").exists()

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli_main(["verify"])
    assert rc == 0
    report = json.loads(buf.getvalue())
    assert report["pass"] is True and report["external_proof"]["passed"] is True
