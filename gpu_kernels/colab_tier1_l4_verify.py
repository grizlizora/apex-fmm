# SPDX-License-Identifier: MIT
"""Tier 1 NVIDIA L4/T4 Full Triton + CUDA C++ 0-/1-/2-Level Ozaki Verification (`W2`, `GS-1..GS-4`)."""

from __future__ import annotations

import json

import torch
import triton
from cuda_driver import compile_cuda_lib, ozaki_ks_cuda
from triton_ks_ozaki import ODD_PRIMES_53, crt_wraparound_i128_kernel, prepare_crt_gpu_tables, triton_ks_sub_barrett, triton_proj_mod_p
from triton_outlier_bf16 import hybrid_iib_exact_ks1_gpu


def _bench_cuda(fn, warmup: int = 2, iters: int = 5) -> tuple[object, float]:
    out = None
    for _ in range(warmup): out = fn()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters): out = fn()
    ev1.record()
    torch.cuda.synchronize()
    return out, ev0.elapsed_time(ev1) / iters


def _gpu_freivalds_fp64(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, trials: int = 2) -> bool:
    if not bool(torch.isfinite(c).all().item()): return False
    _, k = a.shape
    u = float(torch.finfo(torch.float64).eps) * 0.5
    tol = 2.0 * ((k * u) / max(1.0 - k * u, 0.1)) * (a.abs() @ b.abs().sum(dim=1)) + 1e-300
    gen = torch.Generator(device=a.device).manual_seed(42)
    for _ in range(trials):
        r = torch.randint(0, 2, (b.shape[1],), generator=gen, device=a.device, dtype=torch.float64) * 2.0 - 1.0
        diff = ((a @ (b @ r)) - (c @ r)).abs()
        if not bool((torch.isfinite(diff) & (diff <= tol)).all().item()): return False
    return True


def _triton_ozaki_ks1_verify(a_f64: torch.Tensor, b_f64: torch.Tensor, s_primes: int = 16) -> torch.Tensor:
    dev, (m, k), n = a_f64.device, a_f64.shape, b_f64.shape[1]
    hm, hn, hk, b_shift = m // 2, n // 2, k // 2, 52
    ea = torch.floor(torch.log2(a_f64.abs().amax(dim=1).clamp_min(1e-300)))
    eb = torch.floor(torch.log2(b_f64.abs().amax(dim=0).clamp_min(1e-300)))
    row_s, col_s = torch.exp2(ea).contiguous(), torch.exp2(eb).contiguous()
    a_int = torch.round((a_f64 * torch.exp2(-ea)[:, None]) * (2.0 ** b_shift)).to(torch.int64)
    b_int = torch.round((b_f64 * torch.exp2(-eb)[None, :]) * (2.0 ** b_shift)).to(torch.int64)
    primes = ODD_PRIMES_53[:s_primes]
    p_t, y_t, qh_t, ql_t, m_hi, m_lo = prepare_crt_gpu_tables(primes, dev)
    res_buf = torch.empty((s_primes, m * n), dtype=torch.int32, device=dev)
    for idx, p in enumerate(primes):
        # W2: Single-pass fused Triton projection (eliminates triple a_int % p!).
        am, bm = triton_proj_mod_p(a_int, p), triton_proj_mod_p(b_int, p)
        def bc(x: torch.Tensor, r: int, c: int):
            t = triton_ks_sub_barrett(x[r:, c:], x[r:, :c], p)
            return x[:r, :c].contiguous(), triton_ks_sub_barrett(x[:r, c:], (-t).to(torch.int8), p), t, triton_ks_sub_barrett(x[:r, c:], (-x[r:, c:]).to(torch.int8), p)
        a0, a1, a2, a3 = bc(am, hm, hk)
        b0, b1, b2, b3 = bc(bm, hk, hn)
        us = [a3, a2, a1, a0, triton_ks_sub_barrett(a1, a2, p), triton_ks_sub_barrett(a1, a0, p), triton_ks_sub_barrett(a3, a1, p)]
        vs = [b3, b2, b1, b0, triton_ks_sub_barrett(b3, b1, p), triton_ks_sub_barrett(b1, b2, p), triton_ks_sub_barrett(b1, b0, p)]
        ps = [torch._int_mm(us[r].contiguous(), vs[r].contiguous()) for r in range(7)]
        y0, y1, y2, y3 = ps[3] + ps[4], ps[2] + ps[4] - ps[5] + ps[6], ps[1] + ps[6], ps[0] - ps[5]
        c1 = y1 - y2
        cp = torch.empty((m, n), dtype=torch.int32, device=dev)
        cp[:hm, :hn], cp[:hm, hn:], cp[hm:, :hn], cp[hm:, hn:] = y0, c1, y3 - y1, y3 - c1
        res_buf[idx] = cp.reshape(-1)
    c_flat = torch.empty(m * n, dtype=torch.float64, device=dev)
    scale = 2.0 ** (-2 * b_shift)
    crt_wraparound_i128_kernel[(triton.cdiv(m * n, 1024),)](
        res_buf, y_t, qh_t, ql_t, p_t, row_s, col_s, c_flat, m * n, n, s_primes, m_hi * scale, m_lo * scale, BLOCK=1024
    )
    return c_flat.view(m, n)


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    dev = torch.device("cuda")
    torch.manual_seed(42)
    lib = compile_cuda_lib()
    maj, min_cc = torch.cuda.get_device_capability(0)
    lp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    report = {"gpu": torch.cuda.get_device_name(0), "sm": f"sm_{maj}{min_cc}", "lp_dtype": str(lp_dtype), "triton": triton.__version__, "checks": {}}

    # 1. Fixed signed-magnitude Triton CRT^-1 + fused projection + negative sign-flip Freivalds (`W2`).
    a, b = torch.randn((1024, 1024), dtype=torch.float64, device=dev), torch.randn((1024, 1024), dtype=torch.float64, device=dev)
    ref, base_ms = _bench_cuda(lambda: torch.matmul(a, b))
    got_tr, tr_ms = _bench_cuda(lambda: _triton_ozaki_ks1_verify(a, b, s_primes=16))
    rel_tr = float(torch.linalg.norm(got_tr - ref) / torch.linalg.norm(ref))
    assert rel_tr < 1e-13 and _gpu_freivalds_fp64(a, b, got_tr)
    c_flip = got_tr.clone()
    c_flip[0, 0] = -c_flip[0, 0]
    assert not _gpu_freivalds_fp64(a, b, c_flip), "GPU sign-flip Freivalds MUST fail!"
    report["checks"]["triton_ozaki_ks1_1024"] = {"rel_fro_err": rel_tr, "apex_ms": round(tr_ms, 3), "cublas_fp64_ms": round(base_ms, 3), "freivalds_passed": True, "sign_flip_caught": True}

    # 2. CUDA C++ non-multiple 1027 (and 1028!) peeling + FP64 __ballot_sync outliers + atomic epilogue.
    for n_edge, lvl in ((1027, 2), (1028, 1)):
        a_ht, b_ht = torch.randn((n_edge, n_edge), dtype=torch.float64, device=dev), torch.randn((n_edge, n_edge), dtype=torch.float64, device=dev)
        a_ht[0, 0], a_ht[513, 257] = 1e4, -1e4
        got_ht, ws_ht = ozaki_ks_cuda(lib, a_ht, b_ht, s_primes=16, ks_levels=lvl, enable_outlier_split=True, force_atomic=True)
        ref_ht = torch.matmul(a_ht, b_ht)
        rel_ht = float(torch.linalg.norm(got_ht - ref_ht) / torch.linalg.norm(ref_ht))
        assert rel_ht < 1e-13 and _gpu_freivalds_fp64(a_ht, b_ht, got_ht)
        report["checks"][f"cuda_peel_outlier_atomic_{n_edge}"] = {"rel_fro_err": rel_ht, "peak_workspace_bytes": ws_ht, "freivalds_passed": True}

    # 3. Silicon-Peak 0-Level Strided-Batched cublasLt Ozaki-II at 2048^3 (`W1`).
    an, bn = torch.randn((2048, 2048), dtype=torch.float64, device=dev), torch.randn((2048, 2048), dtype=torch.float64, device=dev)
    ref_n, b_ms = _bench_cuda(lambda: torch.matmul(an, bn))
    (got_0, ws), c0_ms = _bench_cuda(lambda: ozaki_ks_cuda(lib, an, bn, s_primes=16, ks_levels=None))
    rel_0, freiv_ok = float(torch.linalg.norm(got_0 - ref_n) / torch.linalg.norm(ref_n)), _gpu_freivalds_fp64(an, bn, got_0)
    assert rel_0 < 1e-13 and freiv_ok
    flops = 2.0 * 2048**3
    report["checks"]["cuda_ozaki_0lvl_batched_2048"] = {
        "rel_fro_err": rel_0, "apex_ms": round(c0_ms, 3), "cublas_fp64_ms": round(b_ms, 3),
        "effective_tflops": round(flops / (c0_ms * 1e9), 2), "cublas_tflops": round(flops / (b_ms * 1e9), 2),
        "speedup_vs_cublas_fp64": round(b_ms / c0_ms, 3), "peak_workspace_bytes": ws, "freivalds_passed": freiv_ok,
    }

    # 4. Governor-gated Hybrid II-B BF16/FP16 (`governor_dense_zero_regret` on L4 + Decode M=16 fallback).
    a16, b16 = torch.randn((777, 2048), dtype=lp_dtype, device=dev), torch.randn((2048, 2048), dtype=lp_dtype, device=dev)
    (got16, mode16), a16_ms = _bench_cuda(lambda: hybrid_iib_exact_ks1_gpu(a16, b16))
    ref16, b16_ms = _bench_cuda(lambda: torch.matmul(a16, b16))
    rel16 = float(torch.linalg.norm((got16 - ref16).float()) / torch.linalg.norm(ref16.float()))
    assert rel16 < 5e-2
    report["checks"]["hybrid_iib_777x2048x2048"] = {"mode": mode16, "rel_fro_err": round(rel16, 6), "apex_ms": round(a16_ms, 3), "cublas_ms": round(b16_ms, 3)}
    _, dec_mode = hybrid_iib_exact_ks1_gpu(torch.randn((16, 1024), dtype=lp_dtype, device=dev), torch.randn((1024, 1024), dtype=lp_dtype, device=dev))
    assert dec_mode == "dense_decode_fallback"
    report["tier1_verified"] = True
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
