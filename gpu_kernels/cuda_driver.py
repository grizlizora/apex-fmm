# SPDX-License-Identifier: MIT
"""CUDA C++ Compiler (`-lcublasLt`, mtime-cached) & Silicon-Ceiling 0-/1-/2-Lvl Ozaki Driver (`W1`/`W2`, `<= 135L`)."""

from __future__ import annotations

import ctypes
import pathlib
import subprocess

import torch
from cuda_ks_path import run_ozaki_ks12_cuda
from cuda_outlier_peel import accumulate_gpu_sparse_outliers_f64, gpu_zero_regret_outlier_split_f64
from cuda_ozaki_0lvl import run_ozaki_0lvl_fused
from cuda_workspace import honest_workspace_bytes
from gpu_governor import compute_align, detect_gpu_profile, get_cached_device_capability, select_gpu_ks_levels, select_s_primes

_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_CU_FILES = ("cuda_ks_ozaki_kernel.cu", "cuda_streamk_epilogue.cu", "cuda_ozaki_amax_tau.cu", "cuda_ozaki_proj.cu", "cuda_ozaki_batched.cu")


def compile_cuda_lib() -> ctypes.CDLL:
    """Compile all 5 CUDA modules targeting exact SM with `-lcublasLt` and mtime caching."""
    maj, min_cc = get_cached_device_capability()
    here = pathlib.Path(__file__).resolve().parent
    so_path = here / f"libapex_cuda_sm{maj}{min_cc}.so"
    cus = [here / f for f in _CU_FILES]
    deps = [*cus, here / "apex_gpu_compat.h"]
    key = str(so_path)
    if key in _LIB_CACHE:
        return _LIB_CACHE[key]
    if not so_path.exists() or so_path.stat().st_mtime < max(c.stat().st_mtime for c in deps):
        subprocess.run(
            ["nvcc", "-O3", f"-arch=sm_{maj}{min_cc}", "-shared", "-Xcompiler", "-fPIC",
             "-o", str(so_path), *[str(c) for c in cus], "-lcublasLt"], check=True,
        )
    lib = ctypes.CDLL(str(so_path))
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
    _LIB_CACHE[key] = lib
    return lib


def _complete_peeled_borders(c_core: torch.Tensor, a: torch.Tensor, b: torch.Tensor, cm: int, cn: int, ck: int) -> torch.Tensor:
    m, k, n = a.size(0), a.size(1), b.size(1)
    if cm == m and cn == n and ck == k:
        return c_core
    c_out = torch.empty((m, n), dtype=torch.float64, device=a.device)
    c_out[:cm, :cn] = c_core
    if ck < k: c_out[:cm, :cn].add_(torch.matmul(a[:cm, ck:], b[ck:, :cn]))
    if cn < n: c_out[:cm, cn:] = torch.matmul(a[:cm, :], b[:, cn:])
    if cm < m: c_out[cm:, :] = torch.matmul(a[cm:, :], b)
    return c_out


def ozaki_ks_cuda(
    lib: ctypes.CDLL, a_f64: torch.Tensor, b_f64: torch.Tensor, s_primes: int | None = None,
    ks_levels: int | None = None, enable_outlier_split: bool = True, force_atomic: bool = False,
) -> tuple[torch.Tensor, int]:
    """End-to-end CUDA C++ «Ozaki-KS-Wrap» (`0-lvl` zero-copy fused / `1-2 lvl` KS) + 3-strip peeling."""
    if not (a_f64.is_cuda and b_f64.is_cuda) or a_f64.device != b_f64.device:
        raise ValueError("ozaki_ks_cuda requires both tensors on the same CUDA/ROCm device")
    if a_f64.dtype != torch.float64 or b_f64.dtype != torch.float64 or a_f64.ndim != 2 or b_f64.ndim != 2 or a_f64.size(1) != b_f64.size(0):
        raise ValueError(f"ozaki_ks_cuda requires compatible 2D float64 tensors, got {tuple(a_f64.shape)}/{a_f64.dtype} and {tuple(b_f64.shape)}/{b_f64.dtype}")
    dev, (m, k), n = a_f64.device, a_f64.shape, b_f64.shape[1]
    with torch.cuda.device(dev):
        lvl = select_gpu_ks_levels(m, n, k, dtype="fp64", profile=detect_gpu_profile(dev)) if ks_levels is None else ks_levels
        sp = select_s_primes(k) if s_primes is None else s_primes
        align = compute_align(lvl)
        cm, cn, ck = m - (m % align), n - (n % align), k - (k % align)
        if min(cm, cn, ck) < 24 * (1 << lvl):
            return torch.matmul(a_f64, b_f64), m * n * 8
        if lvl == 0:
            c_core, ws = run_ozaki_0lvl_fused(lib, a_f64[:cm, :ck], b_f64[:ck, :cn], sp, enable_outlier_split, torch.cuda.current_stream(dev))
            return _complete_peeled_borders(c_core, a_f64, b_f64, cm, cn, ck), ws
        a_sm, a_ov, a_oi, _ = gpu_zero_regret_outlier_split_f64(lib, a_f64) if enable_outlier_split else (a_f64, None, None, 0)
        b_sm, b_ov, b_oi, _ = gpu_zero_regret_outlier_split_f64(lib, b_f64) if enable_outlier_split else (b_f64, None, None, 0)
        maj, _ = get_cached_device_capability(dev)
        c_core = run_ozaki_ks12_cuda(lib, a_sm[:cm, :ck], b_sm[:ck, :cn], sp, lvl, 1 if (force_atomic or maj >= 9) else 0, torch.cuda.current_stream(dev).cuda_stream)
        c_out = _complete_peeled_borders(c_core, a_sm, b_sm, cm, cn, ck)
        accumulate_gpu_sparse_outliers_f64(c_out, a_ov, a_oi, b_f64, a_sm, b_ov, b_oi)
        return c_out, honest_workspace_bytes(cm, cn, ck, sp, lvl)
