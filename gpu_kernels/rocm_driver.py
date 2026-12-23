# SPDX-License-Identifier: MIT
"""AMD ROCm (`hipcc` + `hipBLASLt` + Wave64) Ozaki-KS-Wrap Driver (`W1`, `<= 115L`)."""

from __future__ import annotations

import ctypes
import pathlib
import subprocess

import torch
from cuda_driver import ozaki_ks_cuda
from gpu_governor import compute_align, detect_gpu_profile, select_gpu_ks_levels, select_s_primes

_ROCM_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_CU_FILES = ("cuda_ks_ozaki_kernel.cu", "cuda_streamk_epilogue.cu", "cuda_ozaki_amax_tau.cu", "cuda_ozaki_proj.cu", "cuda_ozaki_batched.cu")


def is_rocm_available() -> bool:
    """Return True iff PyTorch was built with AMD ROCm HIP and a GPU is available."""
    return bool(getattr(torch.version, "hip", None)) and torch.cuda.is_available()


def get_rocm_gcn_arch(device: torch.device | None = None) -> str:
    """Extract clean AMD GCN arch (e.g. `gfx942`, `gfx90a`, `gfx1100`), stripping `:sramecc+...`."""
    idx = device.index if (device is not None and device.index is not None) else 0
    props = torch.cuda.get_device_properties(idx)
    raw = str(getattr(props, "gcnArchName", "") or "gfx942")
    return raw.split(":", 1)[0].strip() or "gfx942"


def get_hipcc_compile_cmd(arch: str, so_path: pathlib.Path, cu_files: list[pathlib.Path]) -> list[str]:
    """Build exact single-source `hipcc` command compiling all 5 `.cu` modules as HIP + `hipBLASLt`."""
    return [
        "hipcc", "-O3", "-x", "hip", f"--offload-arch={arch}",
        "-fPIC", "-shared", "-o", str(so_path), *[str(c) for c in cu_files], "-lhipblaslt",
    ]


def _bind_rocm_argtypes(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp, ci, ci32, cu32, ci64, cu64, cd, cf, csz = (
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_uint32,
        ctypes.c_int64, ctypes.c_uint64, ctypes.c_double, ctypes.c_float, ctypes.c_size_t,
    )
    lib.apex_cublaslt_create.argtypes = []
    lib.apex_cublaslt_create.restype = vp
    lib.apex_cublaslt_destroy.argtypes = [vp]
    lib.apex_cublaslt_plan_create.argtypes = [vp, ci, ci, ci, ci, vp, vp, vp, vp, csz, vp]
    lib.apex_cublaslt_plan_create.restype = vp
    lib.apex_cublaslt_plan_exec.argtypes = [vp, vp, vp, vp, vp, vp, csz, vp]
    lib.apex_cublaslt_plan_exec.restype = ci
    lib.apex_cublaslt_plan_destroy.argtypes = [vp]
    lib.launch_row_col_amax_l2_f64.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, vp]
    lib.launch_compute_tau_and_clamp_exps_f64.argtypes = [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, cd, vp]
    lib.launch_proj_a_packed_i8.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, vp]
    lib.launch_proj_b_smem_transpose_i8.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, vp]
    lib.launch_accum_a_out_b_f64.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
    lib.launch_accum_a_sm_b_out_f64.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
    lib.launch_crt_fused_batched_i128_fp64.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, cd, cd, vp]
    lib.launch_fp16_hadd2_barrett.argtypes = [vp, vp, vp, ci, ci32, ci, vp]
    lib.launch_fused_proj_bc_mod.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, ci32, ci64, cu32, cu32, vp]
    lib.launch_bc_i8_quads_mod.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, ci32, ci64, vp]
    lib.launch_warp_ballot_outlier_split.argtypes = [vp, vp, vp, vp, vp, ci, cf, vp]
    lib.launch_warp_ballot_outlier_split_f64.argtypes = [vp, vp, vp, vp, vp, ci, cd, ci, vp]
    lib.launch_ks_w_ibc_recombine_s32.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
    lib.launch_crt_accumulate_prime_i128.argtypes = [vp, vp, vp, ci, ci32, ci32, cu32, cu64, cu64, vp]
    lib.launch_crt_finalize_i128_fp64.argtypes = [vp, vp, vp, vp, vp, ci, ci, cd, cd, vp]
    return lib


def compile_rocm_lib(device: torch.device | None = None) -> ctypes.CDLL:
    """Compile all 5 single-source `.cu` files via `hipcc` with mtime cache vs `apex_gpu_compat.h`."""
    arch = get_rocm_gcn_arch(device)
    here = pathlib.Path(__file__).resolve().parent
    so_path = here / f"libapex_rocm_{arch}.so"
    cus = [here / f for f in _CU_FILES]
    deps = [*cus, here / "apex_gpu_compat.h"]
    key = str(so_path)
    if key in _ROCM_LIB_CACHE:
        return _ROCM_LIB_CACHE[key]
    if not so_path.exists() or so_path.stat().st_mtime < max(c.stat().st_mtime for c in deps):
        subprocess.run(get_hipcc_compile_cmd(arch, so_path, cus), check=True)
    lib = _bind_rocm_argtypes(ctypes.CDLL(str(so_path)))
    _ROCM_LIB_CACHE[key] = lib
    return lib


def ozaki_ks_rocm(
    lib: ctypes.CDLL, a_f64: torch.Tensor, b_f64: torch.Tensor, s_primes: int | None = None,
    ks_levels: int | None = None, enable_outlier_split: bool = True,
) -> tuple[torch.Tensor, int]:
    """Run Ozaki-KS-Wrap on AMD ROCm via `hipBLASLt`, cleanly falling back to dense GEMM if `found==0`."""
    if not (a_f64.is_cuda and b_f64.is_cuda) or a_f64.device != b_f64.device:
        raise ValueError("ozaki_ks_rocm requires both tensors on the same ROCm device")
    if a_f64.dtype != torch.float64 or b_f64.dtype != torch.float64 or a_f64.ndim != 2 or b_f64.ndim != 2 or a_f64.size(1) != b_f64.size(0):
        raise ValueError(f"ozaki_ks_rocm requires compatible 2D float64 tensors, got {tuple(a_f64.shape)}/{a_f64.dtype} and {tuple(b_f64.shape)}/{b_f64.dtype}")
    m, k, n = a_f64.size(0), a_f64.size(1), b_f64.size(1)
    with torch.cuda.device(a_f64.device):
        lvl = select_gpu_ks_levels(m, n, k, dtype="fp64", profile=detect_gpu_profile(a_f64.device)) if ks_levels is None else ks_levels
        sp = select_s_primes(k) if s_primes is None else s_primes
        align = compute_align(lvl)
        if min(m - (m % align), n - (n % align), k - (k % align)) < 24 * (1 << lvl):
            return torch.matmul(a_f64, b_f64), m * n * 8
        try:
            return ozaki_ks_cuda(lib, a_f64, b_f64, s_primes=sp, ks_levels=lvl, enable_outlier_split=enable_outlier_split)
        except RuntimeError:
            return torch.matmul(a_f64, b_f64), m * n * 8
