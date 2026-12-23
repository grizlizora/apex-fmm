# SPDX-License-Identifier: MIT
"""GS-2, GS-4, F2 & F3 Oracles: Full ablation (CoB, Outlier Split, Stream-K vs seq wave,
all FP64 rows < 1e-13 & 0 repairs), honest auto-MPS bench (with suitesparse & apex_ms > 0),
and in-process capabilities / PyTorch custom_op / CLI (`status`, `verify`) integration.
"""

from __future__ import annotations

import io
import json
import time
from contextlib import redirect_stdout
from pathlib import Path

import torch

from apex_fmm import build_capabilities, matmul
from apex_fmm.ablation import run_ablation_matrix
from apex_fmm.benchmark import run_benchmark_suite
from apex_fmm.cli import main as cli_main
from apex_fmm.colab_runner import scrub_secrets


def test_gs4_f2_f3_per_puzzle_ablation_and_streamk() -> None:
    rows = run_ablation_matrix(seed=42)
    assert len(rows) == 9
    by_key = {(r["variant"], r["dataset"]): r for r in rows}
    # F3: Assert 0 repairs & < 1e-13 across ALL intact FP64 rows; verify no_diagonal_scaling degrades kappa=1e12!
    for r in rows:
        assert float(r["rel_fro_err"]) < 1e-13
        if r["variant"] == "no_diagonal_scaling":
            assert r["verdict"] == "DEGRADED" and int(r["freivalds_repaired_rows"]) > 0
        else:
            assert r["verdict"] == "PASS"
            assert r["freivalds_initial_passed"] is True
            assert int(r["freivalds_repaired_rows"]) == 0

    full_ill = by_key[("full_ozaki_ks_wrap", "ill_conditioned_1e12")]
    no_diag = by_key[("no_diagonal_scaling", "ill_conditioned_1e12")]
    assert int(full_ill["num_primes"]) < int(no_diag["num_primes"])

    full_ht = by_key[("full_ozaki_ks_wrap", "heavy_tail_1_over_r")]
    no_out = by_key[("no_outlier_split", "heavy_tail_1_over_r")]
    no_cob = by_key[("no_cob_fusion", "heavy_tail_1_over_r")]
    no_peel = by_key[("no_dynamic_peeling", "heavy_tail_1_over_r")]
    assert full_ht["outlier_gate_active"] is True and int(full_ht["outlier_nnz_a"]) > 0
    assert int(full_ht["num_primes"]) + 2 <= int(no_out["num_primes"])
    assert int(full_ht["peak_workspace_bytes"]) < int(no_cob["peak_workspace_bytes"])
    assert full_ht["padded_shape"] == (36, 36, 36) and no_peel["padded_shape"] == (40, 40, 40)

    sk_row = [r for r in rows if r["variant"] == "streamk_vs_seq_wave"][0]
    assert float(sk_row["streamk_sm_utilization"]) >= 0.94


def test_gs2_f3_honest_bench_auto_mps_all_suites(tmp_path: Path) -> None:
    t0 = time.perf_counter()
    log_file = tmp_path / "tier0_auto.json"
    report = run_benchmark_suite(
        suites={"hpl", "suitesparse", "llm", "quantum", "stress"}, device="auto", seed=42, log_path=log_file
    )
    assert (time.perf_counter() - t0) < 10.0, "GS-5 Tier 0 benchmark exceeded 10 s"
    parsed = json.loads(log_file.read_text(encoding="utf-8"))
    assert len(parsed["results"]) == len(report["results"]) >= 10
    for rec in parsed["results"]:
        assert rec["apex_ms"] > 0.0 and rec["baseline_ms"] > 0.0
        assert rec["freivalds_initial_passed"] is True and rec["freivalds_passed"] is True
        assert rec["freivalds_repaired_rows"] == 0
        if rec["dtype"] in ("float64", "complex128"):
            assert rec["rel_fro_err"] < 1e-13
        elif rec["dtype"] == "bfloat16":
            assert rec["rel_fro_err"] < 2e-2
        else:
            assert rec["rel_fro_err"] < 1e-5


def test_in_process_capabilities_custom_op_cli_and_k4_scrub() -> None:
    caps = build_capabilities()
    assert caps["engine"] == "apex-fmm"
    assert set(caps["backends"].keys()) == {"cuda", "rocm", "tpu_jax", "mps", "xpu", "wgpu", "cpu_rust"}
    assert caps["backends"]["cpu_rust"] is True
    assert "c_abi" in caps and "wgpu" in caps and "rest_json" not in caps["interfaces"]

    # Direct in-process `apex_fmm.matmul` & `torch.ops.apex_fmm.matmul` roundtrip (FP64 + FP32).
    a64 = torch.tensor([[1.0, 2.0, 3.0, 4.0]] * 4, dtype=torch.float64)
    b64 = torch.tensor([[2.0, 0.0, 1.0, -1.0]] * 4, dtype=torch.float64)
    out64, tel64 = matmul(a64, b64)
    assert abs(float(out64[0, 0]) - 20.0) < 1e-12 and tel64["freivalds_repaired_rows"] == 0
    op_out = torch.ops.apex_fmm.matmul(a64, b64)
    assert torch.allclose(op_out, a64 @ b64, atol=1e-12, rtol=1e-12)

    # CLI `status` outputs valid JSON matching `build_capabilities()`.
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli_main(["status"])
    assert rc == 0
    cli_caps = json.loads(buf.getvalue())
    assert cli_caps["engine"] == "apex-fmm" and cli_caps["backends"]["cpu_rust"] is True

    # K4 token scrubbing check.
    leaked = scrub_secrets("error ya29.leakToken999 Bearer abc.def.ghi")
    assert "ya29." not in leaked and "abc.def" not in leaked and "[REDACTED]" in leaked
