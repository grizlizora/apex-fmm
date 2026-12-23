# SPDX-License-Identifier: MIT
"""Persistent Workspace Pool, Cached CRT Tables, Autotuned CublasLtPlans & Aux Streams (`W1`, `<= 135L`)."""

from __future__ import annotations

import atexit
import ctypes
import math
from dataclasses import dataclass
from fractions import Fraction

import torch
from gpu_governor import get_cached_device_capability

ODD_PRIMES_53 = (251,241,239,233,229,227,223,211,199,197,193,191,181,179,173,167,163,157,151,149,139,137,131,127,113,109,107,103,101,97,89,83,79,73,71,67,61,59,53,47,43,41,37,31,29,23,19,17,13,11,7,5,3)


@dataclass(frozen=True)
class CachedCrtTables:
    primes: list[int]; y_cpu: list[int]; mu32_cpu: list[int]; pow2_24_cpu: list[int]; qh_cpu: list[int]; ql_cpu: list[int]
    p_t: torch.Tensor; y_t: torch.Tensor; mu32_t: torch.Tensor; pow2_24_t: torch.Tensor; qh_t: torch.Tensor; ql_t: torch.Tensor
    m_hi: float; m_lo: float; half_log2_m_half: float


_CRT_CACHE: dict[tuple[int, int], CachedCrtTables] = {}
_LT_HANDLES: dict[int, tuple[ctypes.CDLL, int]] = {}
_LT_PLANS: dict[tuple[int, int, int, int, int, int], tuple[ctypes.CDLL, int]] = {}
_BUF_POOL: dict[tuple[int, str], torch.Tensor] = {}
_AUX_STREAMS: dict[int, tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event]] = {}


def get_lt_workspace_bytes(device: torch.device) -> int:
    maj, _ = get_cached_device_capability(device)
    return (4 if maj < 8 else 64) * 1024 * 1024


def get_cached_crt_tables(s_primes: int, device: torch.device) -> CachedCrtTables:
    if not (1 <= s_primes <= len(ODD_PRIMES_53)):
        raise ValueError(f"s_primes must be in 1..{len(ODD_PRIMES_53)}, got {s_primes}")
    dev_idx = device.index if device.index is not None else 0
    key = (dev_idx, s_primes)
    if (cached := _CRT_CACHE.get(key)) is not None:
        return cached
    primes, two_128 = list(ODD_PRIMES_53[:s_primes]), 1 << 128
    m_prod = math.prod(primes)
    y_cpu, mu32_cpu, p24_cpu, qh_cpu, ql_cpu = [], [], [], [], []
    for p in primes:
        y_cpu.append(pow((m_prod // p) % p, -1, p))
        mu32_cpu.append((1 << 32) // p)
        p24_cpu.append((1 << 24) % p)
        q, r = divmod(two_128, p)
        q128 = q + (1 if r > p // 2 else 0)
        qh_cpu.append((q128 >> 64) & ((1 << 64) - 1)); ql_cpu.append(q128 & ((1 << 64) - 1))
    ef = Fraction(m_prod, two_128)
    m_hi = float(ef)
    entry = CachedCrtTables(
        primes=primes, y_cpu=y_cpu, mu32_cpu=mu32_cpu, pow2_24_cpu=p24_cpu, qh_cpu=qh_cpu, ql_cpu=ql_cpu,
        p_t=torch.tensor(primes, dtype=torch.int32, device=device), y_t=torch.tensor(y_cpu, dtype=torch.int32, device=device),
        mu32_t=torch.tensor(mu32_cpu, dtype=torch.uint32, device=device), pow2_24_t=torch.tensor(p24_cpu, dtype=torch.uint32, device=device),
        qh_t=torch.tensor(qh_cpu, dtype=torch.uint64, device=device), ql_t=torch.tensor(ql_cpu, dtype=torch.uint64, device=device),
        m_hi=m_hi, m_lo=float(ef - Fraction(m_hi)), half_log2_m_half=0.5 * (math.log2(float(m_prod)) - 1.0) - 0.05,
    )
    _CRT_CACHE[key] = entry; return entry


def get_cublaslt_handle(lib: ctypes.CDLL, device: torch.device) -> int:
    dev_idx = device.index if device.index is not None else 0
    if dev_idx not in _LT_HANDLES:
        h = lib.apex_cublaslt_create()
        if not h: raise RuntimeError("cublasLtCreate failed")
        _LT_HANDLES[dev_idx] = (lib, int(h))
    return _LT_HANDLES[dev_idx][1]


def get_cublaslt_plan(
    lib: ctypes.CDLL, device: torch.device, m: int, n: int, k: int, batch_s: int,
    a_ptr: int, b_ptr: int, c_ptr: int, ws_ptr: int, ws_bytes: int, stream: int,
) -> int:
    dev_idx = device.index if device.index is not None else 0
    key = (dev_idx, m, n, k, batch_s, ws_bytes)
    if (hit := _LT_PLANS.get(key)) is not None:
        return hit[1]
    plan = lib.apex_cublaslt_plan_create(get_cublaslt_handle(lib, device), m, n, k, batch_s, a_ptr, b_ptr, c_ptr, ws_ptr, ws_bytes, stream)
    if not plan: raise RuntimeError(f"apex_cublaslt_plan_create failed for {(m, n, k, batch_s)}")
    _LT_PLANS[key] = (lib, int(plan))
    return int(plan)


def get_aux_stream(device: torch.device) -> tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event]:
    dev_idx = device.index if device.index is not None else 0
    if dev_idx not in _AUX_STREAMS:
        _AUX_STREAMS[dev_idx] = (torch.cuda.Stream(device=device), torch.cuda.Event(), torch.cuda.Event())
    return _AUX_STREAMS[dev_idx]


def get_workspace_buf(device: torch.device, name: str, numel: int, dtype: torch.dtype) -> torch.Tensor:
    key = (device.index if device.index is not None else 0, name)
    buf = _BUF_POOL.get(key)
    if buf is None or buf.dtype != dtype or buf.numel() < numel:
        buf = torch.empty(numel, dtype=dtype, device=device)
        _BUF_POOL[key] = buf
    return buf[:numel]


def get_ks_ring_buf(device: torch.device, slot: int, name: str, numel: int, dtype: torch.dtype) -> torch.Tensor:
    """2-slot bounded ring allocator with 0.9 * free_vram admission guard for low-VRAM KS."""
    ring_key = f"ks_ring_{slot & 1}_{name}"
    key = (device.index if device.index is not None else 0, ring_key)
    buf = _BUF_POOL.get(key)
    if buf is None or buf.dtype != dtype or buf.numel() < numel:
        need_bytes = numel * torch.empty((), dtype=dtype).element_size()
        if device.type == "cuda" and torch.cuda.is_available():
            free_b, _ = torch.cuda.mem_get_info(device)
            if need_bytes > int(0.9 * free_b):
                raise RuntimeError(f"KS ring buffer '{ring_key}' ({need_bytes} B) exceeds 0.9 * free VRAM ({free_b} B)")
        buf = torch.empty(numel, dtype=dtype, device=device)
        _BUF_POOL[key] = buf
    return buf[:numel]


def honest_workspace_bytes(m: int, n: int, k: int, s_primes: int, ks_levels: int, lt_ws_bytes: int = 64 * 1024 * 1024) -> int:
    return (s_primes * (m * k + k * n + m * n * 4) + m * n * 8 + (m + n) * 44 + lt_ws_bytes) if ks_levels == 0 else (m * n * 28 + 7 * (m // 2) * (n // 2) * 4 + (m * k + k * n) * 10)


def _cleanup_resources() -> None:
    for lib, p in list(_LT_PLANS.values()):
        try: lib.apex_cublaslt_plan_destroy(p)
        except Exception: pass
    for lib, h in list(_LT_HANDLES.values()):
        try: lib.apex_cublaslt_destroy(h)
        except Exception: pass
    _LT_PLANS.clear(); _LT_HANDLES.clear()
atexit.register(_cleanup_resources)
