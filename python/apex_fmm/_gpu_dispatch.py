# SPDX-License-Identifier: MIT
"""Multi-Vendor Lazy GPU Dispatch Router: CUDA / ROCm / MPS / XPU / wgpu (`W3`, `<= 135L`)."""

from __future__ import annotations

import pathlib
import sys
from typing import Any

import numpy as np
import torch

from apex_fmm import _apex_fmm_rs as rs
from apex_fmm.contracts import AblationFlags

_GK_LOADED = False
_CACHE: dict[str, Any] = {}
_LAST_FALLBACK_REASON: str | None = None


def pop_last_fallback_reason() -> str | None:
    global _LAST_FALLBACK_REASON
    r, _LAST_FALLBACK_REASON = _LAST_FALLBACK_REASON, None; return r
def _ensure_gk_path() -> bool:
    global _GK_LOADED
    if _GK_LOADED: return True
    here = pathlib.Path(__file__).resolve()
    for base in (here.parents[2], here.parents[1]):
        if (gk_dir := base / "gpu_kernels").is_dir():
            if str(gk_dir) not in sys.path: sys.path.insert(0, str(gk_dir))
            _GK_LOADED = True; return True
    return False


def fast_tel(
    mode_used: str, backend: str, lvl: int = 0, s_primes: int = 0, ws: int = 0,
    cob: bool = False, out_gate: bool = False, freivalds_checked: bool = False,
    freivalds_passed: bool = False, fallback_reason: str | None = None,
) -> dict[str, Any]:
    tel: dict[str, Any] = {
        "mode_used": mode_used, "num_primes": s_primes, "ks_levels": lvl, "governor_recommended_levels": lvl,
        "cob_fused": cob, "outlier_gate_active": out_gate, "freivalds_checked": freivalds_checked,
        "freivalds_initial_passed": freivalds_passed, "freivalds_passed": freivalds_passed,
        "freivalds_repaired_rows": 0, "peak_workspace_bytes": ws, "execution_backend": backend,
    }
    if fallback_reason: tel["fallback_reason"] = fallback_reason
    return tel
def _torch_freivalds_fp64(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, seed: int = 42) -> bool:
    if not bool(torch.isfinite(c).all().item()): return False
    k, n, u = a.size(1), b.size(1), float(torch.finfo(torch.float64).eps) * 0.5
    tol = 2.0 * ((k * u) / max(1.0 - k * u, 0.1)) * (a.abs() @ b.abs().sum(dim=1)) + 1e-300
    gen = torch.Generator(device=a.device).manual_seed(seed)
    for _ in range(2):
        r = torch.randint(0, 2, (n,), generator=gen, device=a.device, dtype=torch.float64) * 2.0 - 1.0
        diff = ((a @ (b @ r)) - (c @ r)).abs()
        if not bool((torch.isfinite(diff) & (diff <= tol)).all().item()): return False
    return True


def try_cuda_or_rocm_dispatch(a: torch.Tensor, b: torch.Tensor, mode: str, cfg: AblationFlags) -> tuple[torch.Tensor, dict[str, Any]] | None:
    """Route `device.type == 'cuda'` to AMD ROCm (`rocm_driver`) if `torch.version.hip`, else NVIDIA CUDA."""
    global _LAST_FALLBACK_REASON
    if not _ensure_gk_path(): return None
    is_hip = bool(getattr(torch.version, "hip", None)); backend = key = "rocm" if is_hip else "cuda"
    if key not in _CACHE:
        try:
            from gpu_governor import select_gpu_ks_levels, select_s_primes
            if is_hip: from rocm_driver import compile_rocm_lib as comp_fn, ozaki_ks_rocm as oz_fn
            else: from cuda_driver import compile_cuda_lib as comp_fn, ozaki_ks_cuda as oz_fn
            try: from triton_outlier_bf16 import hybrid_iib_exact_ks1_gpu as hyb_fn
            except Exception: hyb_fn = None
            _CACHE[key] = (comp_fn, oz_fn, select_gpu_ks_levels, select_s_primes, hyb_fn)
        except Exception as exc: _LAST_FALLBACK_REASON = f"{backend}_import_error: {exc}"; _CACHE[key] = None
    disp = _CACHE[key]
    if disp is None: return None
    comp_fn, oz_fn, select_gpu_ks_levels, select_s_primes, hyb_fn = disp
    try:
        m, k, n = a.size(0), a.size(1), b.size(1)
        if mode == "hybrid_iib":
            if hyb_fn is None: _LAST_FALLBACK_REASON = f"{backend}_triton_unavailable"; return None
            out, mode_used = hyb_fn(a, b)
            return out, fast_tel(mode_used, backend, lvl=1 if mode_used == "hybrid_iib_exact_ks1_gpu" else 0)
        lib, s_primes = comp_fn(), (cfg.force_primes if cfg.force_primes is not None else select_s_primes(k))
        lvl = select_gpu_ks_levels(m, n, k, dtype="fp64", enable_2lvl=cfg.enable_ks_2lvl)
        a64, b64 = a.to(torch.float64), b.to(torch.float64)
        out_f64, ws = oz_fn(lib, a64, b64, s_primes=s_primes, ks_levels=lvl, enable_outlier_split=cfg.enable_outlier_split)
        f_chk = bool(cfg.enable_freivalds)
        f_ok = _torch_freivalds_fp64(a64, b64, out_f64, seed=cfg.seed) if f_chk else False
        return out_f64.to(dtype=a.dtype), fast_tel(f"{backend}_ozaki_l{lvl}", backend, lvl=lvl, s_primes=s_primes, ws=ws, cob=(lvl >= 1 and cfg.enable_cob_fusion), out_gate=cfg.enable_outlier_split, freivalds_checked=f_chk, freivalds_passed=f_ok)
    except Exception as exc: _LAST_FALLBACK_REASON = f"{backend}_runtime_error: {exc}"; return None


def try_mps_dispatch(a: torch.Tensor, b: torch.Tensor, mode: str) -> tuple[torch.Tensor, dict[str, Any]] | None:
    global _LAST_FALLBACK_REASON
    if a.dtype not in (torch.float16, torch.bfloat16, torch.float32) or not _ensure_gk_path(): return None
    if "mps" not in _CACHE:
        try: from mps_driver import mps_matmul; _CACHE["mps"] = mps_matmul
        except Exception as exc: _LAST_FALLBACK_REASON = f"mps_import_error: {exc}"; _CACHE["mps"] = None
    if _CACHE["mps"] is None: return None
    try: return _CACHE["mps"](a, b, mode=mode)
    except Exception as exc: _LAST_FALLBACK_REASON = f"mps_runtime_error: {exc}"; return None
def try_xpu_dispatch(a: torch.Tensor, b: torch.Tensor, mode: str, cfg: AblationFlags) -> tuple[torch.Tensor, dict[str, Any]] | None:
    global _LAST_FALLBACK_REASON
    if not _ensure_gk_path(): return None
    if "xpu" not in _CACHE:
        try: from xpu_driver import xpu_matmul_dispatch; _CACHE["xpu"] = xpu_matmul_dispatch
        except Exception as exc: _LAST_FALLBACK_REASON = f"xpu_import_error: {exc}"; _CACHE["xpu"] = None
    if _CACHE["xpu"] is None: return None
    try: return _CACHE["xpu"](a, b, mode=mode, enable_outlier=cfg.enable_outlier_split, force_primes=cfg.force_primes)
    except Exception as exc: _LAST_FALLBACK_REASON = f"xpu_runtime_error: {exc}"; return None


def try_wgpu_dispatch(a: torch.Tensor, b: torch.Tensor, force_ks1: bool = False) -> tuple[torch.Tensor, dict[str, Any]] | None:
    """Route f64 (emulated CRT) and f32/f16/bf16 matmul to universal Rust `wgpu` GPU."""
    global _LAST_FALLBACK_REASON
    ok_dt = (torch.float64, torch.float32, torch.float16, torch.bfloat16)
    if a.dtype not in ok_dt or b.dtype != a.dtype or rs.wgpu_adapter_info() is None: return None
    try:
        m, k, n = a.size(0), a.size(1), b.size(1)
        if a.dtype == torch.float64:
            a_np, b_np = np.ascontiguousarray(a.detach().to("cpu").numpy(), dtype=np.float64), np.ascontiguousarray(b.detach().to("cpu").numpy(), dtype=np.float64)
            raw, wt = rs.wgpu_matmul_f64_py(a_np, b_np, m, n, k)
            out = torch.from_numpy(np.frombuffer(raw, dtype=np.float64).reshape(m, n).copy()).to(device=a.device)
            ws, sp = (m * k + k * n + m * n) * 8, (15 if k <= 8192 else 16)
        else:
            a_np, b_np = np.ascontiguousarray(a.detach().to("cpu").to(torch.float32).numpy(), dtype=np.float32), np.ascontiguousarray(b.detach().to("cpu").to(torch.float32).numpy(), dtype=np.float32)
            raw, wt = rs.wgpu_matmul_f32_py(a_np, b_np, m, n, k, force_ks1)
            out = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).reshape(m, n).copy()).to(device=a.device, dtype=a.dtype)
            ws, sp = (m * k + k * n + m * n) * 4, 0
        tel = fast_tel(str(wt["mode_used"]), "wgpu", lvl=int(wt["ks_levels"]), s_primes=sp, ws=ws)
        tel["wgpu_adapter"], tel["wgpu_backend"] = str(wt["adapter_name"]), str(wt["backend_name"])
        return out, tel
    except Exception as exc:
        _LAST_FALLBACK_REASON = f"wgpu_runtime_error: {exc}"; return None
