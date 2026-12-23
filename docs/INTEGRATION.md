# APEX-FMM Multi-Vendor Zero-Copy Integration Guide

`apex-fmm` is an in-process matrix-multiplication library engineered so tensor buffers never cross JSON/HTTP/IPC serialization boundaries. Choose the integration guide matching your hardware target below.

---

## Vendor & Backend Comparison Matrix

| Vendor / Hardware | API Entrypoint | Zero-Copy Memory | Supported Dtypes | Math Engine | Key Difference / Caveat |
|---|---|---|---|---|---|
| **NVIDIA CUDA** (`H100`, `A100`, `L4`, `G4`, `DGX Spark GB10`, `T4`) | `torch.ops.apex_fmm.matmul(A, B)` / `ozaki_ks_cuda` | VRAM (`torch.cuda`) | `FP64`, `BF16`, `FP16`, `FP32` | `cublasLt` INT8 Tensor Cores (`0-lvl` Ozaki-II) + Governor (`1-/2-lvl` KS) | Verified **`13.069×` vs `cuBLAS FP64`** on L4 `4096³`; `1.00×` zero-regret `BF16/FP16`. |
| **AMD ROCm** (`MI300X`, `MI250X`, `RX 7900 XTX`, `Strix Halo gfx1151`) | `torch.ops.apex_fmm.matmul(A, B)` on `device="cuda"` | HBM/VRAM (`torch.version.hip`) | `FP64`, `BF16`, `FP16`, `FP32` | Single-source CUDA↔HIP (`apex_gpu_compat.h`, `hipcc`, `hipBLASLt`, Wave64) | Auto-detected via `torch.version.hip`; graceful dense fallback if `hipBLASLt` reports `found == 0`. |
| **Google TPU** (`v6e-1 Trillium`, `v5e-1`) | `tpu_ozaki_matmul_f64` / `tpu_bf16_matmul` (`gpu_kernels/tpu_ozaki_jax.py`) | TPU HBM (**JAX / XLA**) | `FP64` (emulated), `BF16`, `C128` | `7×19-bit` pure-`int32` Q0.128 CRT on INT8 MXU | **JAX/XLA only** (not PyTorch CUDA); zero `int64` / zero native FP64 hardware needed; verified **`2.36×–2.59×`**. |
| **Apple Silicon** (`M1–M4 / Pro / Max / Ultra`) | `torch.ops.apex_fmm.matmul(A, B)` on `device="mps"` | Unified Memory (`mps_driver.py`) | `FP32`, `FP16`, `BF16` (MPS); `FP64` (CPU) | Governor-gated MPS + KS-1 + 3-strip peeling | Metal lacks native `FP64`; `FP64` tensors automatically route to deterministic Rust CPU Core (`ozaki_ks_wrap`). |
| **Intel XPU** (`Data Center GPU Max PVC`, `Arc A770/B580`, iGPU) | `torch.ops.apex_fmm.matmul(A, B)` on `device="xpu"` | XPU device memory (`xpu_driver.py`) | `FP64`, `FP32`, `FP16`, `BF16` | PVC (`has_fp64=True`): native FP64; Arc/iGPU (`has_fp64=False`): `7×19-bit` `int32` Ozaki-II | Automatic runtime `has_fp64` split; `execution_backend` honestly reflects output tensor device. |
| **Universal `wgpu`** (`Qualcomm Adreno`, `ARM Mali`, `Vulkan`, `DX12`, `Metal`) | `apex_fmm_wgpu::wgpu_matmul_f32` / `torch.ops.apex_fmm.matmul(A, B, device="wgpu")` | GPU storage buffers (`adapter.limits()`) | `FP32` (native WGSL), `FP16/BF16` (f32 shader) | `16×16` tiled WGSL compute shader + KS-1 + 3-strip peeling | Works with **zero vendor SDKs** installed; WGSL has no portable `f64`, so `FP64` stays on Rust CPU Core. |
| **C / C++ / Fortran** | `libapex_fmm_core.{so,dylib,dll}` (`apex_dgemm`, `apex_cblas_dgemm`, `apex_hgemm`) | Raw caller pointers | `double`, `float` | Rust `ozaki_ks_wrap` / `hybrid_iib_ks1` | Full CBLAS RowMajor/ColMajor, NoTrans/Trans, arbitrary `lda/ldb/ldc` support. |
| **Rust Native Crate** | `apex_fmm_core::ozaki_ks_wrap::matmul_ozaki_ks_wrap` | Zero-copy `&[f64]` slices | `f64` | Full `M1–M7` + Higham Freivalds self-verification | Zero Python/PyTorch dependency; pair with `apex-fmm-wgpu` for native GPU `f32`. |

---

## 1. NVIDIA CUDA (`H100`, `A100`, `L4`, `G4`, `DGX Spark GB10`, `T4`)

Requires PyTorch with CUDA and `nvcc` (`-lcublasLt`) on `PATH`. The 5 `.cu` modules compile once per SM architecture and are mtime-cached.

```python
import torch
import apex_fmm  # registers torch.ops.apex_fmm.matmul

# Exact FP64 via INT8 Tensor Cores (0-level Ozaki-II below N*, 1-/2-level KS above N*)
a = torch.randn(4096, 4096, dtype=torch.float64, device="cuda")
b = torch.randn(4096, 4096, dtype=torch.float64, device="cuda")
c = torch.ops.apex_fmm.matmul(a, b)

# Low-precision BF16/FP16 via Knee-Point Governor (1.00x zero-regret below N*, KS-1 above N*)
a16 = torch.randn(2048, 4096, dtype=torch.bfloat16, device="cuda")
b16 = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda")
c16, tel = apex_fmm.matmul(a16, b16, mode="hybrid_iib")
print(tel["execution_backend"], tel["mode_used"])
```

Direct low-level CUDA driver call (bypassing PyTorch op dispatch):

```python
import sys, pathlib, torch
sys.path.insert(0, str(pathlib.Path("gpu_kernels").resolve()))
from cuda_driver import compile_cuda_lib, ozaki_ks_cuda

lib = compile_cuda_lib()
c, workspace_bytes = ozaki_ks_cuda(lib, a, b, enable_outlier_split=True)
```

---

## 2. AMD ROCm (`MI300X`, `MI250X`, `RX 7900 XTX`, `Strix Halo gfx1151`)

Requires ROCm-built PyTorch (`torch.version.hip is not None`) and `hipcc` (`-lhipblaslt`). In PyTorch, AMD GPUs use `device="cuda"` — `apex-fmm` detects `torch.version.hip` automatically and compiles the exact same single-source `.cu` kernels with `apex_gpu_compat.h` (Wave64 `uint64_t` masks + `hipBLASLt`).

```python
import torch
import apex_fmm

assert getattr(torch.version, "hip", None), "Install ROCm PyTorch for AMD GPUs"
a = torch.randn(2048, 2048, dtype=torch.float64, device="cuda")
b = torch.randn(2048, 2048, dtype=torch.float64, device="cuda")

# Automatically routes through rocm_driver.py (hipcc + hipBLASLt)
c, tel = apex_fmm.matmul(a, b)
assert tel["execution_backend"] == "rocm"
```

---

## 3. Google TPU (`v6e-1 Trillium`, `v5e-1`) — JAX / XLA

**Architectural difference:** Google TPUs are driven via **JAX / XLA**, not PyTorch CUDA. `tpu_ozaki_jax.py` implements a pure-`int32` `7×19-bit` Q0.128 CRT (`0` `int64` ops, `0` hardware FP64 required) directly on the INT8 MXU.

```python
import sys, pathlib
sys.path.insert(0, str(pathlib.Path("gpu_kernels").resolve()))

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from tpu_ozaki_jax import tpu_ozaki_matmul_f64, tpu_bf16_matmul
from tpu_ozaki_consts import tpu_ozaki_complex128, freivalds_fp64

# Exact FP64 on TPU INT8 MXU (with optional heavy-tail outlier split)
a = jax.random.normal(jax.random.PRNGKey(0), (2048, 2048), dtype=jnp.float64)
b = jax.random.normal(jax.random.PRNGKey(1), (2048, 2048), dtype=jnp.float64)
c = tpu_ozaki_matmul_f64(a, b, enable_outlier=True)
assert freivalds_fp64(jnp, a, b, c)

# Complex128 via 3-mult Gauss + TPU Ozaki-II
zc = tpu_ozaki_complex128(tpu_ozaki_matmul_f64, a + 1j * a, b - 1j * b)

# Governor-gated native BF16 MXU passthrough
c_bf16, mode = tpu_bf16_matmul(a.astype(jnp.bfloat16), b.astype(jnp.bfloat16))
```

---

## 4. Apple Silicon (`M1`, `M2`, `M3`, `M4` / Pro / Max / Ultra)

**Architectural difference:** Unified Memory enables zero-copy MPS execution for `FP32`, `FP16`, and `BF16`. Because Apple Metal does not provide native hardware `FP64`, `FP64` inputs automatically route to the deterministic Rust CPU Core (`ozaki_ks_wrap`, backed by Apple Silicon CPU/AMX).

```python
import torch
import apex_fmm

# Native MPS zero-copy (FP32 / FP16 / BF16)
a = torch.randn(1024, 1024, dtype=torch.float32, device="mps")
b = torch.randn(1024, 1024, dtype=torch.float32, device="mps")
c, tel = apex_fmm.matmul(a, b, mode="hybrid_iib")
assert tel["execution_backend"] == "mps"

# FP64 automatically runs on deterministic Rust CPU Core without Metal FP64 crashes
a64 = torch.randn(256, 256, dtype=torch.float64)
b64 = torch.randn(256, 256, dtype=torch.float64)
c64, tel64 = apex_fmm.matmul(a64, b64)
assert tel64["execution_backend"] == "cpu" and tel64["freivalds_passed"] is True
```

---

## 5. Intel XPU (`Data Center GPU Max PVC` vs `Arc A770/B580` & iGPU)

**Architectural difference:** Requires PyTorch 2.5+ with Intel XPU support. At runtime `xpu_has_fp64()` distinguishes Data Center PVC (`has_fp64=True`, native XPU FP64) from Consumer Arc / iGPU (`has_fp64=False`, `7×19-bit` `int32` Ozaki-II emulation).

```python
import torch
import apex_fmm

# Native XPU BF16 / FP16 / FP32 (Governor + KS-1 + 3-strip peeling)
a = torch.randn(1024, 1024, dtype=torch.bfloat16, device="xpu")
b = torch.randn(1024, 1024, dtype=torch.bfloat16, device="xpu")
c, tel = apex_fmm.matmul(a, b, mode="hybrid_iib")

# FP64: native on Intel PVC Max 1550; pure-int32 7x19-bit Ozaki-II on Arc
a64 = torch.randn(512, 512, dtype=torch.float64, device="xpu")
b64 = torch.randn(512, 512, dtype=torch.float64, device="xpu")
c64, tel64 = apex_fmm.matmul(a64, b64)
print(tel64["mode_used"], tel64["execution_backend"])
```

---

## 6. Universal `wgpu` (`Qualcomm Adreno`, `ARM Mali`, `Vulkan`, `DX12`, `Metal`)

**Architectural difference:** Runs on any Vulkan, DX12, Metal, or WebGPU adapter with **zero vendor SDKs installed**. Executes a `16×16` shared-memory tiled WGSL `f32` shader + KS-1 + 3-strip peeling, dynamically querying `adapter.limits()` (no 128 MiB cap).

**Python (via `torch.ops` or `apex_fmm.matmul`):**

```python
import torch
import apex_fmm

a = torch.randn(512, 512, dtype=torch.float32)
b = torch.randn(512, 512, dtype=torch.float32)

c = torch.ops.apex_fmm.matmul(a, b, device="wgpu")
c2, tel = apex_fmm.matmul(a, b, use_wgpu=True)
print(tel["execution_backend"], tel["wgpu_adapter"], tel["wgpu_backend"])
```

**Rust (`crates/apex-fmm-wgpu`):**

```rust
use apex_fmm_wgpu::wgpu_matmul_f32;

let (m, n, k) = (256, 256, 256);
let a = vec![1.0f32; m * k];
let b = vec![1.0f32; k * n];
let (c, tel) = wgpu_matmul_f32(&a, &b, m, n, k, false)?;
println!("{} on {} ({})", tel.mode_used, tel.adapter_name, tel.backend_name);
```

---

## 7. C / C++ / Fortran (HPC BLAS Drop-In ABI)

Build the shared library once with `cargo build --release -p apex-fmm-core` to produce `target/release/libapex_fmm_core.{so,dylib,dll}`.

```c
#include <stdint.h>
#include <stdio.h>

// Row-major FP64 GEMM: C = alpha * A * B + beta * C (Ozaki-KS-Wrap)
extern int32_t apex_dgemm(
    int32_t m, int32_t n, int32_t k,
    double alpha, const double* a, const double* b, double beta, double* c
);

// Full CBLAS-compatible FP64 GEMM (order: 101=RowMajor, 102=ColMajor; trans: 111=NoTrans, 112=Trans)
extern int32_t apex_cblas_dgemm(
    int32_t order, int32_t trans_a, int32_t trans_b,
    int32_t m, int32_t n, int32_t k, double alpha,
    const double* a, int32_t lda, const double* b, int32_t ldb,
    double beta, double* c, int32_t ldc
);

// Row-major FP32 GEMM via Hybrid II-B Exact 1-Level KS-Strassen
extern int32_t apex_hgemm(
    int32_t m, int32_t n, int32_t k,
    float alpha, const float* a, const float* b, float beta, float* c
);

int main(void) {
    double a[4] = {1, 2, 3, 4}, b[4] = {5, 6, 7, 8}, c[4] = {0};
    int32_t rc = apex_dgemm(2, 2, 2, 1.0, a, b, 0.0, c);
    printf("rc=%d c[0]=%.1f\n", rc, c[0]); // rc=0 c[0]=19.0
    return rc;
}
```

Compile & link (macOS/Linux):
```bash
cc example.c -Ltarget/release -lapex_fmm_core -Wl,-rpath,target/release -o example && ./example
```

---

## 8. Rust Native Crate (`apex-fmm-core`)

```rust
use apex_fmm_core::contracts::{AblationConfig, HardwareProfile, Layout, MatrixContract};
use apex_fmm_core::ks_hybrid_iib::matmul_hybrid_iib_ks1;
use apex_fmm_core::ozaki_ks_wrap::matmul_ozaki_ks_wrap;

let (m, n, k) = (64, 64, 64);
let a = vec![1.0f64; m * k];
let b = vec![2.0f64; k * n];
let contract = MatrixContract {
    m, n, k,
    layout_a: Layout::RowMajor, layout_b: Layout::RowMajor, layout_c: Layout::RowMajor,
};

let (c_ozaki, tel) = matmul_ozaki_ks_wrap(&a, &b, &contract, &HardwareProfile::cpu_local(), &AblationConfig::default())?;
assert!(tel.freivalds_passed);

let (c_ks1, _tel_ks1) = matmul_hybrid_iib_ks1(&a, &b, &contract, &AblationConfig::default())?;
```

---

## CLI Quick Reference

```bash
./start.sh status                                 # JSON hardware capabilities, backends, C ABI & wgpu adapter
./start.sh verify                                 # Exhaustive 3.47M Barrett + SymPy 1-/2-level KS algebraic proofs
./start.sh bench --device auto                    # Full Tier 0 benchmark suite (auto-selects CUDA/ROCm/XPU/MPS/CPU)
./start.sh bench --device wgpu --suite llm,stress # Benchmark universal wgpu backend
./start.sh bench --device mps --suite llm         # Benchmark Apple Silicon MPS backend
./start.sh ablation                               # GS-4 per-puzzle ablation table
```
