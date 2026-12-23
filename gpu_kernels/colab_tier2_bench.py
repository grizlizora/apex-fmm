# SPDX-License-Identifier: MIT
"""Tier 2 Global External Benchmark Suite (`W3` zero-jitter adaptive median harness, `<= 135L`)."""

from __future__ import annotations

import json
import statistics

import torch
from cuda_driver import compile_cuda_lib, ozaki_ks_cuda
from gpu_governor import detect_gpu_profile, select_gpu_ks_levels, select_s_primes
from triton_outlier_bf16 import hybrid_iib_exact_ks1_gpu


def _time_burst_ms(fn, iters: int) -> tuple[object, float]:
    ev0, ev1, out = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True), None
    ev0.record()
    for _ in range(iters): out = fn()
    ev1.record(); torch.cuda.synchronize()
    return out, ev0.elapsed_time(ev1) / iters


def _bench_pair_median(fn_ref, fn_apex, min_burst_ms: float = 25.0, trials: int = 5) -> tuple[object, float, object, float]:
    """Zero-jitter adaptive interleaved benchmark: calibrates burst >= 25 ms, reports median of 5 trials."""
    for _ in range(3): fn_ref(); fn_apex()
    torch.cuda.synchronize()
    _, probe_ms = _time_burst_ms(fn_ref, 3)
    iters = max(3, min(1000, int(min_burst_ms / max(probe_ms, 0.02)) + 1))
    ref_times, apex_times, ref_out, apex_out = [], [], None, None
    for t in range(trials):
        if t % 2 == 0: ref_out, rm = _time_burst_ms(fn_ref, iters); apex_out, am = _time_burst_ms(fn_apex, iters)
        else: apex_out, am = _time_burst_ms(fn_apex, iters); ref_out, rm = _time_burst_ms(fn_ref, iters)
        ref_times.append(rm); apex_times.append(am)
    return ref_out, statistics.median(ref_times), apex_out, statistics.median(apex_times)


def _gpu_freivalds_fp64(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> bool:
    if not bool(torch.isfinite(c).all().item()): return False
    _, k = a.shape
    u = float(torch.finfo(torch.float64).eps) * 0.5
    tol = 2.0 * ((k * u) / max(1.0 - k * u, 0.1)) * (a.abs() @ b.abs().sum(dim=1)) + 1e-300
    gen = torch.Generator(device=a.device).manual_seed(42)
    for _ in range(2):
        r = torch.randint(0, 2, (b.shape[1],), generator=gen, device=a.device, dtype=torch.float64) * 2.0 - 1.0
        diff = ((a @ (b @ r)) - (c @ r)).abs()
        if not bool((torch.isfinite(diff) & (diff <= tol)).all().item()): return False
    return True


def _complex128_gauss_ozaki(lib, a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, int]:
    ar, ai, br, bi = a.real.contiguous(), a.imag.contiguous(), b.real.contiguous(), b.imag.contiguous()
    p1, ws = ozaki_ks_cuda(lib, ar, br, ks_levels=0, enable_outlier_split=False)
    p2, _ = ozaki_ks_cuda(lib, ai, bi, ks_levels=0, enable_outlier_split=False)
    p3, _ = ozaki_ks_cuda(lib, ar + ai, br + bi, ks_levels=0, enable_outlier_split=False)
    return torch.complex(p1 - p2, p3 - p1 - p2), ws


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    dev = torch.device("cuda")
    lib = compile_cuda_lib()
    maj, min_cc = torch.cuda.get_device_capability(0)
    prof = detect_gpu_profile(dev)
    torch.manual_seed(42)
    lp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    report = {"gpu": torch.cuda.get_device_name(0), "profile": prof.name, "sm": f"sm_{maj}{min_cc}", "cuda": torch.version.cuda, "benchmarks": []}

    # 1. HPL/DGEMM (1024/2048/4096 auto-governor 0-lvl + clean 2048 w/ outlier probe + explicit 1-lvl at 4096)
    hpl_cases = [
        ("hpl_fp64_auto", 1024, None, False), ("hpl_fp64_auto", 2048, None, False),
        ("hpl_fp64_probe", 2048, None, True), ("hpl_fp64_auto", 4096, None, False),
        ("hpl_fp64_ks_l1", 4096, 1, False),
    ]
    for suite, n, lvl, en_out in hpl_cases:
        a, b = torch.randn((n, n), dtype=torch.float64, device=dev), torch.randn((n, n), dtype=torch.float64, device=dev)
        used_lvl = select_gpu_ks_levels(n, n, n, dtype="fp64", profile=prof) if lvl is None else lvl
        ref, base_ms, (got, ws), apex_ms = _bench_pair_median(
            lambda: torch.matmul(a, b),
            lambda: ozaki_ks_cuda(lib, a, b, ks_levels=lvl, enable_outlier_split=en_out),
        )
        rel, freiv_ok = float(torch.linalg.norm(got - ref) / torch.linalg.norm(ref)), _gpu_freivalds_fp64(a, b, got)
        assert rel < 1e-13 and freiv_ok, f"{suite} failed at n={n}: rel={rel}"
        flops = 2.0 * n**3
        report["benchmarks"].append({
            "suite": f"{suite}_{n}", "shape": [n, n, n], "ks_levels": used_lvl, "s_primes": select_s_primes(n),
            "outlier_probe": en_out, "rel_fro_err": rel, "freivalds_passed": freiv_ok, "peak_workspace_bytes": ws,
            "apex_ms": round(apex_ms, 3), "cublas_fp64_ms": round(base_ms, 3),
            "effective_tflops": round(flops / (apex_ms * 1e9), 2), "cublas_tflops": round(flops / (base_ms * 1e9), 2),
            "speedup_vs_cublas_fp64": round(base_ms / apex_ms, 3),
        })

    # 2. SuiteSparse Heavy-Tail (D=1e4 zero-copy fused outlier split at 2048x2048)
    a_sp, b_sp = torch.randn((2048, 2048), dtype=torch.float64, device=dev), torch.randn((2048, 2048), dtype=torch.float64, device=dev)
    a_sp[0, 0], a_sp[513, 257], b_sp[100, 200] = 1e4, -1e4, 1e4
    ref_sp, bsp_ms, (got_sp, ws_sp), asp_ms = _bench_pair_median(
        lambda: torch.matmul(a_sp, b_sp),
        lambda: ozaki_ks_cuda(lib, a_sp, b_sp, ks_levels=None, enable_outlier_split=True),
    )
    rel_sp = float(torch.linalg.norm(got_sp - ref_sp) / torch.linalg.norm(ref_sp))
    assert rel_sp < 1e-13 and _gpu_freivalds_fp64(a_sp, b_sp, got_sp)
    report["benchmarks"].append({
        "suite": "suitesparse_d1e4_2048", "shape": [2048, 2048, 2048], "rel_fro_err": rel_sp,
        "apex_ms": round(asp_ms, 3), "cublas_fp64_ms": round(bsp_ms, 3),
        "speedup_vs_cublas_fp64": round(bsp_ms / asp_ms, 3), "peak_workspace_bytes": ws_sp,
    })

    # 3. LLM BF16/FP16 Shapes (LLaMA-3 8B, Qwen-3 777, Decode M=16 -> zero-jitter >=25 ms median!)
    for name, shape in [("llama3_8b", (2048, 4096, 4096)), ("qwen3_nonmult_777", (777, 5120, 4096)), ("decode_m16", (16, 4096, 4096))]:
        a16, b16 = torch.randn((shape[0], shape[2]), dtype=lp_dtype, device=dev), torch.randn((shape[2], shape[1]), dtype=lp_dtype, device=dev)
        ref16, b_ms, (got16, mode), a_ms = _bench_pair_median(lambda: torch.matmul(a16, b16), lambda: hybrid_iib_exact_ks1_gpu(a16, b16, profile=prof))
        rel16 = float(torch.linalg.norm((got16 - ref16).float()) / torch.linalg.norm(ref16.float()))
        flops = 2.0 * shape[0] * shape[1] * shape[2]
        report["benchmarks"].append({
            "suite": name, "shape": list(shape), "mode": mode, "rel_fro_err": round(rel16, 6),
            "apex_ms": round(a_ms, 3), "cublas_ms": round(b_ms, 3),
            "effective_tflops": round(flops / (a_ms * 1e9), 2), "cublas_tflops": round(flops / (b_ms * 1e9), 2),
            "speedup": round(b_ms / a_ms, 3),
        })

    # 4. Quantum Complex128 1024x1024 via 3-mult Gauss + Ozaki-II 0-lvl
    ac = torch.complex(torch.randn((1024, 1024), dtype=torch.float64, device=dev), torch.randn((1024, 1024), dtype=torch.float64, device=dev))
    bc = torch.complex(torch.randn((1024, 1024), dtype=torch.float64, device=dev), torch.randn((1024, 1024), dtype=torch.float64, device=dev))
    ref_c, bc_ms, (got_c, ws_c), ac_ms = _bench_pair_median(lambda: torch.matmul(ac, bc), lambda: _complex128_gauss_ozaki(lib, ac, bc))
    rel_c = float(torch.linalg.norm(got_c - ref_c) / torch.linalg.norm(ref_c))
    assert rel_c < 1e-13, f"Quantum Complex128 failed: rel={rel_c}"
    report["benchmarks"].append({
        "suite": "quantum_complex128_1024", "shape": [1024, 1024, 1024], "rel_fro_err": rel_c,
        "apex_ms": round(ac_ms, 3), "cublas_zgemm_ms": round(bc_ms, 3),
        "speedup_vs_cublas_zgemm": round(bc_ms / ac_ms, 3), "peak_workspace_bytes": ws_c,
    })
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
