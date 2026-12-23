# APEX-FMM — Frequently Asked Questions (FAQ)

## 1. What does APEX-FMM actually accelerate?
APEX-FMM accelerates IEEE-754 `FP64` and `Complex128` matrix multiplication on AI and consumer GPUs whose hardware `FP64` rate is throttled (`1/32`–`1/64`), by projecting inputs into 15–53 odd prime moduli and executing `INT8` Tensor Core GEMMs followed by wraparound `i128` Q0.128 Chinese Remainder Theorem (`CRT⁻¹`) reconstruction. On a live NVIDIA L4 (`sm_89`, CUDA 13.0), APEX-FMM reaches **`13.069×` speedup over `cuBLAS FP64`** at `4096³` (`25.51 ms` vs `333.39 ms`, `rel_fro_err = 2.15e-15`) and **`5.579×` over `cuBLAS ZGEMM`** at `1024³`.

## 2. How can I verify correctness locally on a standard laptop CPU in under 10 seconds?
Run a single command with zero Docker and zero GPU required:
```bash
./start.sh verify
```
In `< 1 s` on Apple M3 Pro (and `< 10 s` on standard x86_64 CPUs), it executes `3,473,408` exhaustive Centered Barrett checks (`0` errors), exact `SymPy` symbolic proofs of 1-level (`7` mults) and 2-level (`49` mults, `132` adds) Karstadt–Schwartz identities, 6 Higham/NIST pathological matrices (`Hilbert`, `Wilkinson`, `Kahan`, `Pascal`, `Frank`, `Moler`) against a 50-digit `Decimal` oracle (`rel_fro_err <= 1.16e-16`), a NIST Matrix Market `.mtx` sparse matrix, and a 24-case Netlib CBLAS Level-3 conformance suite against `libapex_fmm_core`. See [VERIFY.md](../VERIFY.md) and [docs/BENCHMARKS.md](BENCHMARKS.md) for full details.

## 3. Why doesn't APEX-FMM slow down `BF16` or `FP16` LLM workloads?
For dense `BF16`/`FP16` matrices below the hardware roofline knee point (and for all memory-bound LLM decode shapes with `M <= 32`), Strassen/Karstadt–Schwartz additions cost more memory bandwidth than they save. APEX-FMM uses a `< 1 µs` precision-aware Knee-Point Governor that routes those shapes straight to native dense Tensor Core GEMM, delivering **`1.000×`** on LLaMA-3 8B (`2048×4096×4096`), **`0.998×`** on Qwen-3 (`777×5120×4096`), and **`1.036×`** on Decode (`16×4096×4096`) with `rel_fro_err = 0.0`.

## 4. How does APEX-FMM compare honestly to `cuBLAS FP64` and `ozIMMU`?
Compared to native `cuBLAS FP64` on `L4`/`T4`/consumer GPUs, APEX-FMM is **`4.9×–13.07×` faster** (`1024³` to `4096³`) because `cuBLAS FP64` is capped at `0.41 TFLOPS` on L4. Compared to specialized NVIDIA-only Ozaki-II implementations (`ozIMMU` / CUDA 12.9+ FP64 emulation), peak NVIDIA `FP64` throughput is roughly comparable (`~90–100%` of the same `cublasLt` INT8 Tensor Core silicon ceiling), while APEX-FMM adds multi-vendor support (`ROCm`, `TPU JAX` pure-`int32` CRT, `Apple MPS`, `Intel XPU`, `wgpu`), a zero-regret LLM Governor, Blue-scaled `1e200`/`1e-200` safety, and Higham–Freivalds verification.

## 5. How does APEX-FMM handle extreme magnitudes (`1e200`, `1e-200`), outliers, and `NaN`/`Inf`?
The CUDA, TPU/JAX, and Intel XPU projection paths use Blue/LAPACK-scaled $\ell_2$ norm clamping (1 division per row on the normal fast path, on-demand per-element scaling when `|x| >= 1e148` or `< 1e-148`) plus optional Zero-Regret Outlier Splitting. On live NVIDIA L4, `1e200 @ 1e-200` and `1e-200 @ 1e100` achieve **`0.0` error**, and `NaN`/`Inf` propagate with IEEE-754 semantics and zero CPU–GPU pipeline stalls.

## 6. Which hardware backends are live-verified vs statically verified?
- **Live Hardware Verified:** NVIDIA CUDA (`L4` `sm_89`), Apple Silicon (`M3 Pro` MPS + `wgpu` Metal), JAX/XLA (`0.11.1` on L4), C/C++ BLAS ABI (`libapex_fmm_core`), and Rust CPU Core.
- **Static / ABI Verified (awaiting physical chip runs):** AMD ROCm (`MI300X`/`MI250X`/`RDNA`), Intel XPU (`PVC`/`Arc`), physical Google TPU (`v6e-1`/`v5e-1`), and non-Metal `wgpu` (`Adreno`/`Mali`/`Vulkan`/`DX12`).

## 7. How do I integrate APEX-FMM into PyTorch, JAX, C/C++, or Rust?
APEX-FMM is a pure in-process, zero-copy library (no HTTP server, no MCP wrapper, no Docker). In PyTorch, `import apex_fmm` registers `torch.ops.apex_fmm.matmul(A, B)` with automatic device dispatch; in C/C++/Fortran, link `libapex_fmm_core` (`apex_dgemm` / `apex_cblas_dgemm`); in JAX, call `tpu_ozaki_matmul_f64`. See [docs/INTEGRATION.md](INTEGRATION.md) for copy-paste examples for all 8 targets.
