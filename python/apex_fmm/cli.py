# SPDX-License-Identifier: MIT
"""1-Command Headless CLI (`K2`, 0% Docker, 0% HTTP/MCP): status, verify, bench, ablation, colab."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from apex_fmm import _apex_fmm_rs as rs
from apex_fmm.ablation import run_ablation_matrix
from apex_fmm.benchmark import run_benchmark_suite
from apex_fmm.capabilities import build_capabilities
from apex_fmm.colab_runner import colab_run_script, colab_status
from apex_fmm.external_proof import run_external_proof_suite
from apex_fmm.sympy_oracle import prove_ks_1lvl_symbolic, prove_ks_2lvl_kronecker_symbolic


def _cmd_verify() -> int:
    tested, errors = rs.verify_barrett_exhaustive()
    ks1 = prove_ks_1lvl_symbolic()
    ks2_ok = prove_ks_2lvl_kronecker_symbolic()
    ext = run_external_proof_suite()
    out = {
        "barrett_tested": tested,
        "barrett_errors": errors,
        "ks_1lvl_proof": ks1,
        "ks_2lvl_kronecker_exact": ks2_ok,
        "external_proof": ext,
        "pass": (errors == 0 and bool(ks1["exact_1lvl"]) and ks2_ok and bool(ext["passed"])),
    }
    print(json.dumps(out, indent=2))
    return 0 if out["pass"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="apex-fmm", description="APEX-FMM CLI (0% Docker)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="Show capabilities and hardware profile")
    sub.add_parser("verify", help="Run GS-1 algebraic + 3.47M Barrett verification")

    p_bench = sub.add_parser("bench", help="Run honest Tier 0 benchmark suite")
    p_bench.add_argument("--suite", default="hpl,suitesparse,llm,quantum,stress")
    p_bench.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "rocm", "mps", "xpu", "wgpu"])
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--log", default="")

    sub.add_parser("ablation", help="Run GS-4 per-puzzle ablation table")

    sub.add_parser("colab-status", help="Check Google Colab Ultra quota safely")
    p_cr = sub.add_parser("colab-run", help="Run GPU script on Colab with immediate teardown")
    p_cr.add_argument("--gpu", default="L4", choices=["T4", "L4", "G4", "A100", "H100"])
    p_cr.add_argument("--allow-tier2", action="store_true", help="Explicitly authorize Tier 2 GPU (A100/H100/G4)")
    p_cr.add_argument("--save-json", default="", help="Save parsed JSON stdout report to path")
    p_cr.add_argument("script")
    p_cr.add_argument("script_args", nargs="*")

    args = parser.parse_args(argv)
    if args.cmd == "status":
        print(json.dumps(build_capabilities(), indent=2))
        return 0
    if args.cmd == "verify":
        return _cmd_verify()
    if args.cmd == "bench":
        suites = {s.strip() for s in args.suite.split(",") if s.strip()}
        log_path = Path(args.log) if args.log else None
        print(json.dumps(run_benchmark_suite(suites=suites, device=args.device, seed=args.seed, log_path=log_path), indent=2))
        return 0
    if args.cmd == "ablation":
        print(json.dumps({"ablation": run_ablation_matrix()}, indent=2))
        return 0
    if args.cmd == "colab-status":
        print(json.dumps(colab_status(), indent=2))
        return 0
    if args.cmd == "colab-run":
        res = colab_run_script(args.script, gpu=args.gpu, script_args=args.script_args, allow_tier2=args.allow_tier2)
        if args.save_json and res["returncode"] == 0 and res["stdout"].strip():
            out_p = Path(args.save_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(res["stdout"].strip() + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2))
        return 0 if res["returncode"] == 0 else 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
