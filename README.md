# APEX-FMM — Practical Fast Matrix Multiplication ($\omega \to 2$) on Real GPUs & TPUs

[![CI](https://github.com/grizlizora/apex-fmm/actions/workflows/ci.yml/badge.svg)](https://github.com/grizlizora/apex-fmm/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/grizlizora/apex-fmm?color=blue)](https://github.com/grizlizora/apex-fmm/releases)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grizlizora/apex-fmm/blob/main/notebooks/colab_l4_demo.ipynb)
[![NVIDIA L4 FP64](https://img.shields.io/badge/NVIDIA%20L4%20FP64-13.07x%20vs%20cuBLAS-76B900?logo=nvidia&logoColor=white)](docs/BENCHMARKS.md)
[![Rust](https://img.shields.io/badge/Rust-2021-E43717?logo=rust&logoColor=white)](Cargo.toml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**TL;DR:** **APEX-FMM** is a zero-copy, in-process fast matrix multiplication engine in Rust, Python, CUDA/HIP, Triton, JAX/XLA, and WebGPU (`wgpu`) that uses integer Tensor Core / MXU Chinese Remainder Theorem (Ozaki-II) arithmetic and exact Karstadt–Schwartz bilinear schemes to accelerate `FP64`, `Complex128`, and large-matrix GEMM on real GPUs and TPUs while guaranteeing zero-regret dense fallback below the hardware crossover size $N^*$. On a live NVIDIA L4 (`sm_89`, CUDA 13.0), it achieves **`13.069×` speedup over `cuBLAS FP64`** (`25.51 ms` vs `333.39 ms` at `4096³`, `rel_fro_err = 2.15e-15`) and **`1.000×` parity** on `BF16` LLM workloads, with zero HTTP/MCP overhead and zero Docker.

![APEX-FMM Real Crossover & JAX XLA Latencies](docs/assets/apex-fmm-crossover.png)

---

## Documentation Index

- [**VERIFY.md**](VERIFY.md) — Step-by-step `< 10 s` local CPU skeptic verification (`./start.sh verify`) plus optional live CUDA & JAX/XLA commands.
- [**docs/BENCHMARKS.md**](docs/BENCHMARKS.md) — Full benchmark tables (Live NVIDIA L4, Live JAX XLA, Local CPU External Proof) linked to raw JSON artifacts.
- [**docs/INTEGRATION.md**](docs/INTEGRATION.md) — Copy-paste zero-copy integration guides for all 8 targets (CUDA, ROCm, TPU JAX, Apple MPS, Intel XPU, `wgpu`, C BLAS ABI, Rust).
- [**docs/FAQ.md**](docs/FAQ.md) — Technical FAQ (reproducibility, honest comparisons to `cuBLAS`/`ozIMMU`, numerical edge cases).
- [**notebooks/colab_l4_demo.ipynb**](notebooks/colab_l4_demo.ipynb) — 1-click Google Colab notebook to reproduce live NVIDIA GPU (`L4`/`T4`/`A100`/`H100`) benchmarks in the browser.
- [**llms.txt**](llms.txt) — Concise machine-readable index for AI search engines and coding agents.

---

## Architecture

```text
Input Matrices A(M,K), B(K,N) [dtype, device]
  └─► Knee-Point Governor (< 1 µs, roofline N vs N* & decode guard M <= 32)
        ├─► Below N* / Decode (BF16/FP16/FP32) ─► Zero-Regret Native Dense GEMM
        ├─► FP64 / Complex128 (0-lvl, VRAM ok) ─► Blue-Scaled L2 + 15-53 Prime INT8/INT32 CRT (cublasLt / MXU)
        └─► Above N* / Low-VRAM                ─► 1-/2-Level Karstadt-Schwartz (7/49 mults) + 3-Strip Peeling
              └─► Wraparound i128 / 7x19-bit int32 CRT⁻¹ + Optional Outlier Split ─► Freivalds-Verified Output
```

- **Zero-Copy Multi-Vendor Dispatch:** Calls stay in-process on caller memory (`torch.cuda`, ROCm `hip`, JAX/XLA HBM, Apple `mps`, Intel `xpu`, `wgpu` storage buffers, or raw C BLAS pointers).
- **Precision-Aware Roofline Governor:** Compares `(M, N, K, dtype)` against hardware profiles (`L4`, `H100`, `A100`, `MI300X`, `TPU_V6E`, `APPLE_M3_MAX`, etc.) so `BF16` prefill/decode never regresses (`1.000×` on LLaMA-3 8B).
- **Zero-Division Fast Path & Extreme-Scale Safety:** Normal inputs execute 1 FP64 division per row (`~97%` of L4 INT8 Tensor Core ceiling), switching on-demand to Blue-scaled $\ell_2$ clamping for `|x| >= 1e148` or `< 1e-148` (`0.0` error on `1e200 @ 1e-200`) with zero-sync IEEE-754 `NaN`/`Inf` propagation.
- **Self-Verifying Numerics:** `O(n²)` row-wise Higham Rademacher Freivalds checks detect silent corruption or sign flips without `O(n³)` overhead.

---

## 1-Command Quickstart (`0%` Docker)

```bash
# macOS / Linux (Windows: .\start.ps1 <cmd>)
./start.sh status                             # Inspect detected GPU/TPU/wgpu/C-ABI capabilities
./start.sh verify                             # < 1 s local proof (see VERIFY.md for full breakdown)
./start.sh bench --device auto                # Local suite: auto | cpu | cuda | rocm | mps | xpu | wgpu
./start.sh ablation                           # Per-puzzle ablation table (CoB, Outlier Split, Diagonal Scaling, Peeling)
```

```python
import torch, apex_fmm  # registers torch.ops.apex_fmm.matmul

A = torch.randn(2048, 2048, dtype=torch.float64, device="cuda")
B = torch.randn(2048, 2048, dtype=torch.float64, device="cuda")
C = torch.ops.apex_fmm.matmul(A, B)          # zero-copy dispatch follows tensor device
C, telemetry = apex_fmm.matmul(A, B)         # or return full runtime telemetry
```

---

## Verified Highlights

All numbers are recorded verbatim (`zero_posthoc_offset = true`). See [**docs/BENCHMARKS.md**](docs/BENCHMARKS.md) for complete tables and raw JSON artifacts.

| Target / Suite | Workload | `apex-fmm` | Baseline | Result / Accuracy |
|---|---|---:|---:|---|
| **Live NVIDIA L4 (`CUDA 13.0`)** | HPL `FP64` `4096³` (`s=15`) | `25.51 ms` (`5.39 TF`) | `333.39 ms` (`cuBLAS`) | **`13.069×`** (`rel_fro_err = 2.15e-15`, Freivalds PASS) |
| **Live NVIDIA L4 (`CUDA 13.0`)** | Quantum `Complex128` `1024³` | `3.850 ms` | `21.476 ms` (`ZGEMM`) | **`5.579×`** (`rel_fro_err = 1.55e-15`) |
| **Live NVIDIA L4 (`CUDA 13.0`)** | LLaMA-3 8B / Qwen-3 / Decode `BF16` | `1.27 / 0.69 / 0.042 ms` | `1.27 / 0.68 / 0.044 ms` | **`1.000× / 0.998× / 1.036×`** (`rel_fro_err = 0.0`) |
| **Live NVIDIA L4 (`CUDA 13.0`)** | Extreme scales `1e200 @ 1e-200`, `NaN` | Blue-scaled $\ell_2$ | IEEE-754 exact | **`0.0` error**, `NaN` propagated (`0` CPU–GPU sync) |
| **Live JAX `0.11.1` XLA** | `7×19-bit` pure-`int32` CRT (`1024³–4096³`) | `2.03 / 127.88 / 6.79 ms` | XLA `FP64` / `ZGEMM` | **`2.36×–2.59×`** (`rel_fro_err < 1e-14`) |
| **Local CPU (`./start.sh verify`)** | 3.47M Barrett + SymPy + 6 Higham + `.mtx` + 24 CBLAS | `0.964 s` (M3 Pro) | 50-digit `Decimal` / exact | **`100% PASS`** (`0` Barrett errs, `<= 1.16e-16` Higham) |

---

## Honest Scope & Limitations

- **Live Hardware Verified:** NVIDIA CUDA (`L4` `sm_89`, `CUDA 13.0`, `Triton 3.8.0`), Apple Silicon (`M3 Pro` MPS + `wgpu` Metal), JAX/XLA (`0.11.1` on L4), C/C++ BLAS ABI (`libapex_fmm_core`), and Rust CPU Core across 4-platform CI (`Linux x86_64`, `Linux ARM64`, `macOS ARM64`, `Windows x86_64`).
- **Static / ABI Verified (Awaiting Physical Hardware):** AMD ROCm (`MI300X`/`MI250X`/`RDNA` via `apex_gpu_compat.h` + Wave64), Intel XPU (`PVC`/`Arc`), physical Google TPU (`v6e-1`/`v5e-1`), and non-Metal `wgpu` (`Adreno`/`Mali`/`Vulkan`/`DX12`).
- **CPU vs GPU Boundary:** Local CPU commands (`./start.sh verify`, `pytest`, `cargo test`) prove algebraic exactness, numerical stability, and CBLAS conformance; the **`13.069×` FP64 speedup** physically requires an accelerator whose INT8 Tensor Core / MXU throughput exceeds native FP64.

---

## Design Inspirations & Mathematical Lineage

- **Ozaki-II / CRT Slicing on Integer Tensor Cores:** Adapts modular residue arithmetic over `ODD_PRIMES_53` (`<= 251`) with centered Barrett reduction and wraparound `i128` Q0.128 reconstruction (plus `7×19-bit` pure-`int32` limbs for hardware lacking native `int64`/`FP64` like TPU MXUs and Intel Arc).
- **Alternative-Basis Bilinear Recursion (Karstadt–Schwartz):** Adapts unimodular basis transforms (`BC`/`IBC`, $\det = -1$) to cut 2-level Strassen additions from `180` to `132` (`49` mults) while remaining exact over $\mathbb{Z}$ and $\mathbb{F}_p$, paired with 3-strip dynamic peeling for arbitrary non-power-of-two shapes.
- **Numerical Guardrails for Ill-Conditioned & Heavy-Tailed Matrices:** Combines Blue/LAPACK-scaled $\ell_2$ exponent clamping, sparse Zero-Regret Outlier Splitting, and row-wise Higham–Freivalds verification to prevent modular wraparound and catastrophic cancellation.
- **Adaptive Roofline Crossover Governance:** Treats theoretical sub-cubic algorithms ($\omega < 3$) as conditional accelerators rather than universal defaults—dispatching strictly above the measured compute-to-bandwidth knee point $N^*$ so small and memory-bound shapes incur zero overhead.

---

## References & Primary Literature

- **Ozaki-II / CRT GEMM on INT8 Tensor Cores:** K. Ozaki, T. Ogita, S. Oishi, S. M. Rump (2012); Y. Uchino, K. Ozaki, T. Imamura (2025), *Performance Enhancement of the Ozaki Scheme on Integer Matrix Multiplication Unit (`ozIMMU` / Ozaki-II CRT)*.
- **Alternative-Basis Fast Matrix Multiplication:** E. Karstadt & O. Schwartz (2020), *Matrix Multiplication, a Little Faster*, JACM 67(1) (`49` mults, `132` adds at 2 levels).
- **Numerical Verification & Standards:** N. J. Higham (2002), *Accuracy and Stability of Numerical Algorithms* (SIAM); R. Freivalds (1979); Netlib CBLAS Level-3 (`cblas_dgemm`); NIST Matrix Market (`.mtx`); IEEE 754-2019.

---

## License & Citation

Licensed under the [**MIT License**](LICENSE). Machine-readable citation and archival metadata are provided in [**CITATION.cff**](CITATION.cff), [**codemeta.json**](codemeta.json), and [**.zenodo.json**](.zenodo.json).
