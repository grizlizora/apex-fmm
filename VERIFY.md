# Verifying APEX-FMM Locally (`< 10 s` on CPU) & on Live GPUs / XLA

Every mathematical claim in APEX-FMM can be audited locally on a standard laptop CPU with zero Docker and zero GPU, while GPU throughput claims can be reproduced on any NVIDIA CUDA GPU or JAX/XLA runtime.

---

## 1. Local Skeptic Verification (`< 10 s` on Any CPU)

Run the single-command external proof suite (executes in `0.964 s` on Apple M3 Pro):

```bash
./start.sh verify
```

`./start.sh verify` exits `0` with `"pass": true` only when all five independent checks succeed (`zero_posthoc_offset = true`):

| Check | What It Proves | Expected Result |
|---|---|---|
| **Exhaustive Centered Barrett** | Every `(prime × i16)` pair across all 53 odd primes `<= 251` (`3,473,408` cases) | `barrett_errors: 0` |
| **SymPy Symbolic KS Algebra** | Exact 1-level (`7` mults, `12` adds) and 2-level Kronecker (`49` mults, `132` adds) identities | `exact_1lvl: true`, `ks_2lvl_kronecker_exact: true` |
| **Higham / NIST Gallery (50-digit `Decimal`)** | `Hilbert`, `Wilkinson`, `Kahan`, `Pascal`, `Frank`, `Moler` (`n = 16`) vs exact 50-digit reference | `rel_fro_err <= 1.16e-16` |
| **NIST Matrix Market (`.mtx`)** | Standard coordinate real symmetric 2D Poisson SPD fixture (`benchmarks/external_mtx/poisson2d_sym.mtx`) | `rel_fro_err: 0.0` |
| **Netlib CBLAS Level-3 (`cblas_dgemm`)** | 24 combinations (`RowMajor/ColMajor`, `NoTrans/Trans`, `alpha/beta`, non-minimal `ld`, `beta=0` `NaN`) on `libapex_fmm_core` | `cases_passed: 24`, `max_abs_err <= 1.78e-15` |

### Full Local Test & Ablation Cascade

```bash
cargo build --release -p apex-fmm-core && cargo test --workspace
.venv/bin/pytest -q          # 45 tests including 100-trial 1e-200..1e200 property-based fuzzing
./start.sh ablation          # Per-puzzle ablation table (CoB, Outlier Split, Diagonal Scaling, Peeling)
./start.sh bench --device auto
```

---

## 2. Optional Live NVIDIA CUDA GPU Verification

Reproduce the live NVIDIA L4 results (`13.069×` vs `cuBLAS FP64` at `4096³`, `5.579×` vs `cuBLAS ZGEMM`, `1.000×` on `BF16` LLMs, `0.0` error on `1e200` / `1e-200`, `NaN` propagation) either via the 1-click Colab notebook ([notebooks/colab_l4_demo.ipynb](notebooks/colab_l4_demo.ipynb)) or directly on any CUDA host:

```bash
PYTHONPATH=gpu_kernels python3 gpu_kernels/colab_tier1_l4_verify.py
PYTHONPATH=gpu_kernels python3 gpu_kernels/colab_tier2_bench.py
```

Recorded verbatim NVIDIA L4 JSON: [`benchmarks/results/live_nvidia_l4_71587e9.json`](benchmarks/results/live_nvidia_l4_71587e9.json).

---

## 3. Optional Live JAX / XLA (`7×19-bit` Pure-`int32` CRT) Verification

Reproduce the JAX/XLA backend (`2.36×–2.59×` vs XLA FP64/ZGEMM) on a JAX-enabled GPU or Google TPU (`v6e-1` / `v5e-1`):

```bash
PYTHONPATH=gpu_kernels python3 gpu_kernels/colab_tpu_bench.py
```

Recorded verbatim JAX 0.11.1 XLA JSON: [`benchmarks/results/live_jax_xla_l4.json`](benchmarks/results/live_jax_xla_l4.json).
