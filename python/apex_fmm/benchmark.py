# SPDX-License-Identifier: MIT
"""Honest End-to-End Benchmark Harness (`L4`, `GS-2`, `K8`, D1/D4 hardened).
Resolves git SHA from repo root, supports fp64/fp32/bf16/fp16 cleanly on CPU/MPS/CUDA,
and reports the true execution backend without MPS float64 crashes.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import torch

from apex_fmm.contracts import AblationFlags, BenchRecord, detect_device, device_supports_fp64, synchronize_device
from apex_fmm.suites import SuiteCase, build_matrix_pair, tier0_local_suite
from apex_fmm.torch_ops import apex_matmul, complex128_ozaki_matmul

REPO_ROOT = Path(__file__).resolve().parents[2]
_DTYPE_MAP = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "uncommitted"


def _measure_ms(fn, backend: str, warmup: int = 1, iters: int = 3) -> tuple[Any, float]:
    out = None
    for _ in range(warmup):
        out = fn()
        synchronize_device(backend)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
        synchronize_device(backend)
    return out, ((time.perf_counter() - t0) / max(1, iters)) * 1000.0


def _verify_freivalds_host(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, dt: torch.dtype, seed: int) -> bool:
    if not bool(torch.isfinite(c).all().item()): return False
    a64, b64 = a.to(torch.float64), b.to(torch.float64)
    k, n = a64.size(1), b64.size(1)
    u = float(torch.finfo(dt).eps) * 0.5
    tol = 4.0 * ((k * u) / max(1.0 - k * u, 0.1)) * (a64.abs() @ b64.abs().sum(dim=1)) + 1e-12
    gen = torch.Generator().manual_seed(seed)
    for _ in range(2):
        r = torch.randint(0, 2, (n,), generator=gen, dtype=torch.float64) * 2.0 - 1.0
        diff = ((a64 @ (b64 @ r)) - (c @ r)).abs()
        if not bool((torch.isfinite(diff) & (diff <= tol)).all().item()): return False
    return True


def run_case(
    case: SuiteCase, device_req: str = "cpu", flags: AblationFlags | None = None, seed: int = 42, iters: int = 2,
) -> BenchRecord:
    """Run one honest 1:1 benchmark case vs native torch.matmul."""
    dev = detect_device(device_req)
    a_cpu, b_cpu = build_matrix_pair(case.shape, case.kind, seed=seed)
    m, n, k = case.shape
    flops = 2.0 * m * n * k * (4.0 if case.dtype == "complex128" else 1.0)
    target_dtype = _DTYPE_MAP.get(case.dtype, torch.float64)

    if case.dtype == "complex128":
        actual_backend = "cpu"
        ref, base_ms = _measure_ms(lambda: torch.matmul(a_cpu, b_cpu), "cpu", warmup=1, iters=iters)
        (got, tel), apex_ms = _measure_ms(lambda: complex128_ozaki_matmul(a_cpu, b_cpu, flags=flags), "cpu", warmup=1, iters=iters)
    else:
        use_wgpu = dev.backend == "wgpu" and target_dtype in (torch.float32, torch.float16, torch.bfloat16)
        use_dev = "cpu" if (dev.backend == "wgpu" or (target_dtype == torch.float64 and not device_supports_fp64(dev.backend))) else dev.backend
        a_t, b_t = a_cpu.to(dtype=target_dtype).to(device=use_dev), b_cpu.to(dtype=target_dtype).to(device=use_dev)
        ref = torch.matmul(a_cpu.to(torch.float64), b_cpu.to(torch.float64))
        _, base_ms = _measure_ms(lambda: torch.matmul(a_t, b_t), use_dev, warmup=1, iters=iters)
        (got_raw, tel), apex_ms = _measure_ms(
            lambda: apex_matmul(a_t, b_t, mode=case.mode, flags=flags, use_wgpu=use_wgpu), use_dev, warmup=1, iters=iters
        )
        actual_backend = str(tel.get("execution_backend", use_dev))
        got = got_raw.detach().to("cpu").to(torch.float64)

    if tel.get("freivalds_checked") is False:
        f_ok = _verify_freivalds_host(a_cpu, b_cpu, got, target_dtype, seed)
        f_init, f_final = f_ok, f_ok
    else:
        f_init, f_final = bool(tel.get("freivalds_initial_passed", True)), bool(tel.get("freivalds_passed", True))
    diff = got - ref
    rel_fro = float(torch.linalg.norm(diff) / torch.linalg.norm(ref).clamp_min(1e-300))
    max_abs = float(diff.abs().max().item())
    return BenchRecord(
        suite=case.suite, case_name=case.name, shape=case.shape, dtype=case.dtype, backend=actual_backend,
        apex_ms=round(apex_ms, 4), baseline_ms=round(base_ms, 4),
        apex_tflops=round(flops / (max(apex_ms, 1e-6) * 1e9), 6),
        baseline_tflops=round(flops / (max(base_ms, 1e-6) * 1e9), 6),
        rel_fro_err=rel_fro, max_abs_err=max_abs,
        peak_workspace_bytes=int(tel.get("peak_workspace_bytes", 0)),
        freivalds_initial_passed=f_init, freivalds_passed=f_final,
        freivalds_repaired_rows=int(tel.get("freivalds_repaired_rows", 0)),
        mode_used=str(tel.get("mode_used", case.mode)), num_primes=int(tel.get("num_primes", 0)),
        outlier_gate_active=bool(tel.get("outlier_gate_active", False)), seed=seed,
        extra=(
            {"requested_device": dev.backend, "fp64_mps_policy": "cpu_accelerate_amx_no_metal_fp64"}
            if (dev.backend == "mps" and case.dtype == "float64")
            else {"requested_device": dev.backend}
        ),
    )


def run_benchmark_suite(
    suites: set[str] | None = None, device: str = "cpu", seed: int = 42, log_path: Path | None = None,
) -> dict[str, Any]:
    """Run filtered Tier 0 benchmark suite and optionally save an atomic JSON log (`K8`)."""
    cases = [c for c in tier0_local_suite() if not suites or c.suite in suites]
    records = [run_case(c, device_req=device, seed=seed) for c in cases]
    payload = {
        "git_sha": _git_sha(),
        "device": detect_device(device).__dict__,
        "seed": seed,
        "results": [r.to_dict() for r in records],
    }
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = log_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(log_path)
    return payload
