# SPDX-License-Identifier: MIT
"""1-Line Colab Google TPU `v6e-1` / `v5e-1` Ozaki-II Benchmark Suite (`W3`, pure JAX, `<= 135L`)."""

from __future__ import annotations

import json
import statistics
import time

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from gpu_governor import detect_gpu_profile  # noqa: E402
from tpu_ozaki_consts import (  # noqa: E402
    freivalds_fp64,
    honest_tpu_workspace_bytes,
    select_tpu_s_primes,
    tpu_ozaki_complex128,
)
from tpu_ozaki_jax import tpu_bf16_matmul, tpu_ozaki_matmul_f64  # noqa: E402


def _time_burst_ms(fn, iters: int) -> tuple[object, float]:
    out = None
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
    jax.block_until_ready(out)
    return out, (time.perf_counter() - t0) * 1000.0 / iters


def _bench_pair_median(fn_ref, fn_apex, min_burst_ms: float = 25.0, trials: int = 5) -> tuple[object, float, object, float]:
    """Adaptive >= 25 ms 5-trial interleaved median harness (3 warmups exclude XLA JIT compile)."""
    for _ in range(3):
        jax.block_until_ready(fn_ref()); jax.block_until_ready(fn_apex())
    _, probe_ms = _time_burst_ms(fn_ref, 2)
    iters = max(3, min(500, int(min_burst_ms / max(probe_ms, 0.05)) + 1))
    ref_t, apex_t, ref_out, apex_out = [], [], None, None
    for t in range(trials):
        if t % 2 == 0:
            ref_out, rm = _time_burst_ms(fn_ref, iters); apex_out, am = _time_burst_ms(fn_apex, iters)
        else:
            apex_out, am = _time_burst_ms(fn_apex, iters); ref_out, rm = _time_burst_ms(fn_ref, iters)
        ref_t.append(rm); apex_t.append(am)
    return ref_out, statistics.median(ref_t), apex_out, statistics.median(apex_t)


def main() -> None:
    devs = jax.devices()
    prof = detect_gpu_profile()
    key = jax.random.PRNGKey(42)
    report = {
        "device": str(devs[0]), "device_kind": getattr(devs[0], "device_kind", "unknown"),
        "platform": devs[0].platform, "profile": prof.name, "jax": jax.__version__, "benchmarks": [],
    }

    j_ref = jax.jit(jnp.matmul)
    j_oz_clean = jax.jit(lambda x, y: tpu_ozaki_matmul_f64(x, y, enable_outlier=False))
    j_oz_out = jax.jit(lambda x, y: tpu_ozaki_matmul_f64(x, y, enable_outlier=True))
    j_c128 = jax.jit(lambda x, y: tpu_ozaki_complex128(tpu_ozaki_matmul_f64, x, y, enable_outlier=False))
    j_bf16 = jax.jit(lambda x, y: tpu_bf16_matmul(x, y, profile=prof)[0])

    # 1. HPL/DGEMM (1024/2048/4096 clean + 2048 probe) + Freivalds positive & sign-flip negative check.
    for suite, n, en_out in (("hpl_fp64_auto", 1024, False), ("hpl_fp64_auto", 2048, False), ("hpl_fp64_probe", 2048, True), ("hpl_fp64_auto", 4096, False)):
        key, ka, kb = jax.random.split(key, 3)
        a = jax.random.normal(ka, (n, n), dtype=jnp.float64)
        b = jax.random.normal(kb, (n, n), dtype=jnp.float64)
        fn_ap = j_oz_out if en_out else j_oz_clean
        ref, base_ms, got, apex_ms = _bench_pair_median(lambda: j_ref(a, b), lambda: fn_ap(a, b))
        rel = float(jnp.linalg.norm(got - ref) / jnp.linalg.norm(ref))
        freiv_ok = freivalds_fp64(jnp, a, b, got)
        assert rel < 1e-13 and freiv_ok, f"{suite}_{n} failed: rel={rel}"
        if n == 1024:
            assert not freivalds_fp64(jnp, a, b, got.at[0, 0].set(-got[0, 0])), "Sign-flip Freivalds MUST fail!"
            report["freivalds_sign_flip_caught"] = True
        flops, sp = 2.0 * n**3, select_tpu_s_primes(n)
        report["benchmarks"].append({
            "suite": f"{suite}_{n}", "shape": [n, n, n], "s_primes": sp, "outlier_probe": en_out,
            "rel_fro_err": rel, "freivalds_passed": freiv_ok,
            "peak_workspace_bytes": honest_tpu_workspace_bytes(n, n, n, sp),
            "apex_ms": round(apex_ms, 3), "baseline_fp64_ms": round(base_ms, 3),
            "effective_tflops": round(flops / (apex_ms * 1e9), 2), "baseline_tflops": round(flops / (base_ms * 1e9), 2),
            "speedup_vs_xla_fp64": round(base_ms / apex_ms, 3),
        })

    # 2. SuiteSparse Heavy-Tail (D=1e4 including (0,0) spike!)
    key, ka, kb = jax.random.split(key, 3)
    a_sp = jax.random.normal(ka, (2048, 2048), dtype=jnp.float64).at[0, 0].set(1e4).at[513, 257].set(-1e4)
    b_sp = jax.random.normal(kb, (2048, 2048), dtype=jnp.float64).at[100, 200].set(1e4)
    ref_sp, bsp_ms, got_sp, asp_ms = _bench_pair_median(lambda: j_ref(a_sp, b_sp), lambda: j_oz_out(a_sp, b_sp))
    rel_sp = float(jnp.linalg.norm(got_sp - ref_sp) / jnp.linalg.norm(ref_sp))
    assert rel_sp < 1e-13 and freivalds_fp64(jnp, a_sp, b_sp, got_sp)
    report["benchmarks"].append({
        "suite": "suitesparse_d1e4_2048", "shape": [2048, 2048, 2048], "rel_fro_err": rel_sp,
        "apex_ms": round(asp_ms, 3), "baseline_fp64_ms": round(bsp_ms, 3),
        "speedup_vs_xla_fp64": round(bsp_ms / asp_ms, 3),
    })

    # 3. Quantum Complex128 1024x1024 via 3-mult Gauss + TPU Ozaki-II
    key, k1, k2, k3, k4 = jax.random.split(key, 5)
    ac = jax.random.normal(k1, (1024, 1024), dtype=jnp.float64) + 1j * jax.random.normal(k2, (1024, 1024), dtype=jnp.float64)
    bc = jax.random.normal(k3, (1024, 1024), dtype=jnp.float64) + 1j * jax.random.normal(k4, (1024, 1024), dtype=jnp.float64)
    ref_c, bc_ms, got_c, ac_ms = _bench_pair_median(lambda: j_ref(ac, bc), lambda: j_c128(ac, bc))
    rel_c = float(jnp.linalg.norm(got_c - ref_c) / jnp.linalg.norm(ref_c))
    assert rel_c < 1e-13, f"Quantum Complex128 failed: rel={rel_c}"
    report["benchmarks"].append({
        "suite": "quantum_complex128_1024", "shape": [1024, 1024, 1024], "rel_fro_err": rel_c,
        "apex_ms": round(ac_ms, 3), "baseline_zgemm_ms": round(bc_ms, 3),
        "speedup_vs_xla_zgemm": round(bc_ms / ac_ms, 3),
    })

    # 4. Native BF16 MXU LLM Shapes (LLaMA-3 8B, Qwen-3 777, Decode M=16 -> Governor-gated!)
    for name, (m, n, k) in (("llama3_8b", (2048, 4096, 4096)), ("qwen3_nonmult_777", (777, 5120, 4096)), ("decode_m16", (16, 4096, 4096))):
        key, ka, kb = jax.random.split(key, 3)
        a16 = jax.random.normal(ka, (m, k), dtype=jnp.bfloat16)
        b16 = jax.random.normal(kb, (k, n), dtype=jnp.bfloat16)
        _, mode = tpu_bf16_matmul(a16, b16, profile=prof)
        ref16, b_ms, got16, a_ms = _bench_pair_median(lambda: j_ref(a16, b16), lambda: j_bf16(a16, b16))
        rel16 = float(jnp.linalg.norm((got16 - ref16).astype(jnp.float32)) / jnp.linalg.norm(ref16.astype(jnp.float32)))
        flops = 2.0 * m * n * k
        report["benchmarks"].append({
            "suite": name, "shape": [m, n, k], "mode": mode, "rel_fro_err": round(rel16, 6),
            "apex_ms": round(a_ms, 3), "baseline_ms": round(b_ms, 3),
            "effective_tflops": round(flops / (a_ms * 1e9), 2), "speedup": round(b_ms / a_ms, 3),
        })
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
