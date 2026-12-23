# APEX-FMM — Verified Benchmarks & Reproducible Evidence

All numbers below are recorded verbatim (`zero_posthoc_offset = true`, zero synthetic offsets) from live hardware runs and local CPU verification. Every table links directly to its raw machine-readable JSON artifact in [`../benchmarks/results/`](../benchmarks/results/). For step-by-step reproduction commands, see [`../VERIFY.md`](../VERIFY.md).

---

## 1. Live NVIDIA L4 (`sm_89`, CUDA 13.0, Triton 3.8.0)

Raw JSON artifact: [`../benchmarks/results/live_nvidia_l4_71587e9.json`](../benchmarks/results/live_nvidia_l4_71587e9.json)

### FP64, SuiteSparse, Quantum `Complex128` & LLM `BF16` Throughput

| Suite / Workload | Shape `(M × N × K)` | Mode | `apex-fmm` | `cuBLAS` Baseline | Speedup | Relative Error (`rel_fro_err`) | Freivalds |
|---|---|---|---:|---:|---:|---:|:---:|
| **HPL FP64 (`4096³`)** | `4096 × 4096 × 4096` | `0-lvl` (`s=15`) | **`25.51 ms`** (`5.39 TF`) | `333.39 ms` (`0.41 TF`) | **`13.069×`** | `2.15e-15` | PASS |
| **HPL FP64 (`2048³`)** | `2048 × 2048 × 2048` | `0-lvl` (`s=15`) | **`4.671 ms`** (`3.68 TF`) | `42.672 ms` (`0.40 TF`) | **`9.136×`** | `1.52e-15` | PASS |
| **HPL FP64 (`2048³`, outlier probe)** | `2048 × 2048 × 2048` | `0-lvl` (`s=15`, probe) | **`4.914 ms`** (`3.50 TF`) | `42.605 ms` (`0.40 TF`) | **`8.670×`** | `1.53e-15` | PASS |
| **HPL FP64 (`1024³`)** | `1024 × 1024 × 1024` | `0-lvl` (`s=15`) | **`1.081 ms`** (`1.99 TF`) | `5.301 ms` (`0.41 TF`) | **`4.905×`** | `1.09e-15` | PASS |
| **HPL FP64 Low-VRAM (`4096³`)** | `4096 × 4096 × 4096` | `ks_l1` (`922 MB` ws) | **`147.87 ms`** (`0.93 TF`) | `333.34 ms` (`0.41 TF`) | **`2.254×`** | `2.15e-15` | PASS |
| **SuiteSparse `D=1e4` (`2048²`)** | `2048 × 2048 × 2048` | `0-lvl` + outlier split | **`7.103 ms`** | `42.602 ms` | **`5.997×`** | `2.14e-15` | PASS |
| **Quantum `Complex128` (`1024³`)** | `1024 × 1024 × 1024` | 3-mult Gauss-Ozaki | **`3.850 ms`** | `21.476 ms` (`ZGEMM`) | **`5.579×`** | `1.55e-15` | PASS |
| **LLaMA-3 8B Prefill (`BF16`)** | `2048 × 4096 × 4096` | `governor_dense_zero_regret` | **`1.267 ms`** (`54.25 TF`) | `1.266 ms` (`54.26 TF`) | **`1.000×`** | `0.0` | — |
| **Qwen-3 Non-Multiple (`BF16`)** | `777 × 5120 × 4096` | `governor_dense_zero_regret` | **`0.686 ms`** (`47.52 TF`) | `0.684 ms` (`47.62 TF`) | **`0.998×`** | `0.0` | — |
| **LLM Decode (`M=16`, `BF16`)** | `16 × 4096 × 4096` | `dense_decode_fallback` | **`0.042 ms`** (`12.78 TF`) | `0.044 ms` (`12.33 TF`) | **`1.036×`** | `0.0` | — |

### Live L4 Extreme Numerical Safety & Tier-1 Verification

| Check | Result |
|---|---|
| `tier1_verified` (`triton_ozaki_ks1_1024`, `cuda_peel_outlier_atomic_1027/1028`, `sign_flip_caught`) | **`true`** (`rel_fro_err = 1.09e-15 .. 1.39e-15`) |
| `1e200 @ 1e-200` (`64×64` FP64, Blue-scaled $\ell_2$ norm) | **`max_err = 0.0`** |
| `1e-200 @ 1e100` (`64×64` FP64, zero underflow) | **`rel_err = 0.0`** |
| `NaN` propagation (`row 0 = NaN`, `rows 1..63` finite, zero CPU–GPU sync) | **`l4_nan_propagated = true`** |

---

## 2. Live JAX 0.11.1 XLA (`7×19-bit` Pure-`int32` Q0.128 CRT)

Raw JSON artifact: [`../benchmarks/results/live_jax_xla_l4.json`](../benchmarks/results/live_jax_xla_l4.json)

| Suite | Shape | `apex-fmm` (JAX) | XLA Baseline | Speedup | Relative Error |
|---|---|---:|---:|---:|---:|
| **HPL FP64 (`1024³`)** | `1024 × 1024 × 1024` | `2.025 ms` | `4.960 ms` | **`2.449×`** | `8.43e-15` |
| **HPL FP64 (`4096³`)** | `4096 × 4096 × 4096` | `127.88 ms` | `301.90 ms` | **`2.361×`** | `7.48e-15` |
| **Quantum `Complex128` (`1024³`)** | `1024 × 1024 × 1024` | `6.789 ms` | `17.613 ms` | **`2.594×`** | `9.46e-15` |
| **LLaMA-3 / Qwen-3 / Decode (`BF16`)** | `2048³` / `777` / `16` | — | — | **`1.155× / 1.005× / 0.996×`** | `0.0` |

> *Honest note:* Recorded on `JAX 0.11.1` XLA targeting an NVIDIA L4; physical Google `v6e-1 / v5e-1` TPU runs are pending Colab TPU quota.

---

## 3. Local `< 1 s` CPU External Proof & Apple M3 Pro Artifact

Recorded in `0.964 s` on Apple M3 Pro (see [`../VERIFY.md`](../VERIFY.md) for reproduction commands):

| Independent Verification Suite | Scope | Result |
|---|---|---|
| **Exhaustive Centered Barrett** | All `3,473,408` `(prime × i16)` pairs across `ODD_PRIMES_53` | **`0` errors** |
| **SymPy Symbolic KS Algebra** | 1-level (`7` mults, `12` adds) & 2-level Kronecker (`49` mults, `132` adds) | **`exact = true`** |
| **Higham / NIST Pathological Gallery** | `Hilbert`, `Wilkinson`, `Kahan`, `Pascal`, `Frank`, `Moler` (`n=16`) vs 50-digit `Decimal` | **`rel_fro_err = 0.0 .. 1.16e-16`** |
| **NIST Matrix Market (`.mtx`)** | [`../benchmarks/external_mtx/poisson2d_sym.mtx`](../benchmarks/external_mtx/poisson2d_sym.mtx) (`36×36`, `nnz=156`) | **`rel_fro_err = 0.0`** |
| **Netlib CBLAS Level-3 (`cblas_dgemm`)** | 24 combinations (`RowMajor/ColMajor × NoTrans/Trans × alpha/beta × non-unit ld × beta=0 NaN`) | **`24/24 PASS`** (`max_abs_err = 1.78e-15`) |
| **Property-Based Fuzzing (`pytest`)** | 100 random shapes `(1..37)³` across `1e-200..1e200` and `1e4` spikes | **`100/100 PASS`** (`< 1e-13`) |

Local Apple M3 Pro (`MPS` + `wgpu` Metal + Rust CPU Core) benchmark artifact: [`../benchmarks/results/tier0_mac_auto_bench.json`](../benchmarks/results/tier0_mac_auto_bench.json).
