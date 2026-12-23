# SPDX-License-Identifier: MIT
"""Fused Low-VRAM 1-/2-Level CUDA C++ Karstadt-Schwartz Path (2-slot ring + batched CublasLtPlan, <= 135L)."""

from __future__ import annotations

import ctypes

import torch
from cuda_workspace import (
    get_cached_crt_tables,
    get_cublaslt_handle,
    get_cublaslt_plan,
    get_ks_ring_buf,
    get_lt_workspace_bytes,
    get_workspace_buf,
)


def _ks1_i8_ring(
    lib: ctypes.CDLL, a_i8: torch.Tensor, b_i8: torch.Tensor, p: int, mu: int, use_atomic: int, stream: int, slot: int,
) -> torch.Tensor:
    dev, (m, k), n = a_i8.device, a_i8.shape, b_i8.shape[1]
    hm, hn, hk = m // 2, n // 2, k // 2
    at = [get_ks_ring_buf(dev, slot, f"at{j}", hm * hk, torch.int8).view(hm, hk) for j in range(4)]
    bt = [get_ks_ring_buf(dev, slot, f"bt{j}", hk * hn, torch.int8).view(hk, hn) for j in range(4)]
    lib.launch_bc_i8_quads_mod(a_i8.data_ptr(), *(x.data_ptr() for x in at), hm, hk, k, p, mu, stream)
    lib.launch_bc_i8_quads_mod(b_i8.data_ptr(), *(x.data_ptr() for x in bt), hk, hn, n, p, mu, stream)
    u4, u5, u6 = [get_ks_ring_buf(dev, slot, f"u{j}", hm * hk, torch.int8).view(hm, hk) for j in range(3)]
    v4, v5, v6 = [get_ks_ring_buf(dev, slot, f"v{j}", hk * hn, torch.int8).view(hk, hn) for j in range(3)]
    for x, y, o, sz in (
        (at[1], at[2], u4, hm * hk), (at[1], at[0], u5, hm * hk), (at[3], at[1], u6, hm * hk),
        (bt[3], bt[1], v4, hk * hn), (bt[1], bt[2], v5, hk * hn), (bt[1], bt[0], v6, hk * hn),
    ):
        lib.launch_fp16_hadd2_barrett(x.data_ptr(), y.data_ptr(), o.data_ptr(), sz, p, -1, stream)
    ps = [torch._int_mm(u, v) for u, v in zip((at[3], at[2], at[1], at[0], u4, u5, u6), (bt[3], bt[2], bt[1], bt[0], v4, v5, v6))]
    c_p = get_ks_ring_buf(dev, slot, "cp", m * n, torch.int32).view(m, n)
    if use_atomic: c_p.zero_()
    lib.launch_ks_w_ibc_recombine_s32(*(x.data_ptr() for x in ps), c_p.data_ptr(), hm, hn, n, use_atomic, stream)
    return c_p


def _proj_quads_pair(
    lib: ctypes.CDLL, a_int: torch.Tensor, b_int: torch.Tensor, a_dsts, b_dsts,
    hm: int, hn: int, hk: int, ck: int, cn: int, p: int, mu: int, mu32: int, p24: int, stream: int,
) -> None:
    lib.launch_fused_proj_bc_mod(a_int.data_ptr(), *(x.data_ptr() for x in a_dsts), hm, hk, ck, p, mu, mu32, p24, stream)
    lib.launch_fused_proj_bc_mod(b_int.data_ptr(), *(x.data_ptr() for x in b_dsts), hk, hn, cn, p, mu, mu32, p24, stream)


def _run_ks_l1_batched(
    lib: ctypes.CDLL, a_int: torch.Tensor, b_int: torch.Tensor, row_s: torch.Tensor, col_s: torch.Tensor,
    crt, cm: int, cn: int, ck: int, use_atomic: int, stream: int,
) -> torch.Tensor:
    """Fused 1-level KS using 2-slot ring buffers + 7 batched CublasLtPlans across s_primes."""
    dev, s = a_int.device, len(crt.primes)
    hm, hn, hk = cm // 2, cn // 2, ck // 2
    at_b = [get_ks_ring_buf(dev, 0, f"atb{j}", s * hm * hk, torch.int8).view(s, hm, hk) for j in range(4)]
    bt_b = [get_ks_ring_buf(dev, 0, f"btb{j}", s * hk * hn, torch.int8).view(s, hk, hn) for j in range(4)]
    for i, p in enumerate(crt.primes):
        mu = (1 << 32) // p + (1 if ((1 << 32) % p) > (p // 2) else 0)
        _proj_quads_pair(lib, a_int, b_int, [x[i] for x in at_b], [x[i] for x in bt_b], hm, hn, hk, ck, cn, p, mu, crt.mu32_cpu[i], crt.pow2_24_cpu[i], stream)
    bt_t = [get_ks_ring_buf(dev, 1, f"btt{j}", s * hn * hk, torch.int8).view(s, hn, hk) for j in range(4)]
    for j in range(4): bt_t[j].copy_(bt_b[j].transpose(1, 2))
    u_ring = get_ks_ring_buf(dev, 1, "u_sub", s * hm * hk, torch.int8).view(s, hm, hk)
    v_ring = get_ks_ring_buf(dev, 1, "v_sub", s * hn * hk, torch.int8).view(s, hn, hk)
    ps_b = [get_ks_ring_buf(dev, j & 1, f"p{j}", s * hm * hn, torch.int32).view(s, hm, hn) for j in range(7)]
    h, lt_bytes = get_cublaslt_handle(lib, dev), get_lt_workspace_bytes(dev)
    lt_ws = get_workspace_buf(dev, "lt_ws", lt_bytes, torch.uint8)
    plan = get_cublaslt_plan(lib, dev, hm, hn, hk, s, at_b[3].data_ptr(), bt_t[3].data_ptr(), ps_b[0].data_ptr(), lt_ws.data_ptr(), lt_bytes, stream)
    direct = ((at_b[3], bt_t[3]), (at_b[2], bt_t[2]), (at_b[1], bt_t[1]), (at_b[0], bt_t[0]))
    for b_idx, (u_t, v_t) in enumerate(direct):
        if (rc := lib.apex_cublaslt_plan_exec(h, plan, u_t.data_ptr(), v_t.data_ptr(), ps_b[b_idx].data_ptr(), lt_ws.data_ptr(), lt_bytes, stream)) != 0:
            raise RuntimeError(f"ks_l1 cublasLt plan_exec failed: branch={b_idx}, rc={rc}")
    diff_specs = ((at_b[1], at_b[2], bt_t[3], bt_t[1]), (at_b[1], at_b[0], bt_t[1], bt_t[2]), (at_b[3], at_b[1], bt_t[1], bt_t[0]))
    for off, (ax, ay, bx, by) in enumerate(diff_specs):
        for i, p in enumerate(crt.primes):
            lib.launch_fp16_hadd2_barrett(ax[i].data_ptr(), ay[i].data_ptr(), u_ring[i].data_ptr(), hm * hk, p, -1, stream)
            lib.launch_fp16_hadd2_barrett(bx[i].data_ptr(), by[i].data_ptr(), v_ring[i].data_ptr(), hn * hk, p, -1, stream)
        if (rc := lib.apex_cublaslt_plan_exec(h, plan, u_ring.data_ptr(), v_ring.data_ptr(), ps_b[4 + off].data_ptr(), lt_ws.data_ptr(), lt_bytes, stream)) != 0:
            raise RuntimeError(f"ks_l1 cublasLt plan_exec failed: branch={4 + off}, rc={rc}")
    c_i32 = get_workspace_buf(dev, "c_i32", s * cm * cn, torch.int32).view(s, cm, cn)
    if use_atomic: c_i32.zero_()
    for i in range(s):
        lib.launch_ks_w_ibc_recombine_s32(*(pb[i].data_ptr() for pb in ps_b), c_i32[i].data_ptr(), hm, hn, cn, use_atomic, stream)
    c_core = torch.empty((cm, cn), dtype=torch.float64, device=dev)
    scale = 2.0 ** (-104)
    lib.launch_crt_fused_batched_i128_fp64(c_i32.data_ptr(), crt.p_t.data_ptr(), crt.y_t.data_ptr(), crt.mu32_t.data_ptr(), crt.qh_t.data_ptr(), crt.ql_t.data_ptr(), row_s.data_ptr(), col_s.data_ptr(), c_core.data_ptr(), cm, cn, s, crt.m_hi * scale, crt.m_lo * scale, stream)
    return c_core


def run_ozaki_ks12_cuda(
    lib: ctypes.CDLL, a_c: torch.Tensor, b_c: torch.Tensor,
    s_primes: int, lvl: int, use_atomic: int, stream: int,
) -> torch.Tensor:
    """Run 1- or 2-level Karstadt-Schwartz CUDA path with 2-slot ring + batched CublasLtPlan."""
    dev, (cm, ck), cn = a_c.device, a_c.shape, b_c.shape[1]
    if not bool((torch.isfinite(a_c).all() & torch.isfinite(b_c).all()).item()):
        return torch.matmul(a_c, b_c)
    crt = get_cached_crt_tables(s_primes, dev)
    ax, bx = a_c.abs(), b_c.abs()
    am, bm = ax.amax(dim=1), bx.amax(dim=0)
    sam, sbm = torch.where(am > 0.0, am, 1.0), torch.where(bm > 0.0, bm, 1.0)
    l2a = torch.log2(sam) + 0.5 * torch.log2((ax / sam[:, None]).square().sum(dim=1).clamp_min(1.0))
    l2b = torch.log2(sbm) + 0.5 * torch.log2((bx / sbm[None, :]).square().sum(dim=0).clamp_min(1.0))
    sig_a = torch.where(am == 0.0, 0.0, torch.minimum(torch.floor(crt.half_log2_m_half - l2a), 52.0 - torch.floor(torch.log2(sam))))
    sig_b = torch.where(bm == 0.0, 0.0, torch.minimum(torch.floor(crt.half_log2_m_half - l2b), 52.0 - torch.floor(torch.log2(sbm))))
    row_s, col_s = torch.where(am == 0.0, 0.0, torch.exp2(52.0 - sig_a)).contiguous(), torch.where(bm == 0.0, 0.0, torch.exp2(52.0 - sig_b)).contiguous()
    a_int = torch.round(torch.ldexp(a_c, sig_a.to(torch.int32)[:, None])).to(torch.int64).contiguous()
    b_int = torch.round(torch.ldexp(b_c, sig_b.to(torch.int32)[None, :])).to(torch.int64).contiguous()
    if lvl == 1:
        return _run_ks_l1_batched(lib, a_int, b_int, row_s, col_s, crt, cm, cn, ck, use_atomic, stream)
    hm, hn, hk = cm // 2, cn // 2, ck // 2
    acc_hi = get_workspace_buf(dev, "acc_hi", cm * cn, torch.uint64).zero_()
    acc_lo = get_workspace_buf(dev, "acc_lo", cm * cn, torch.uint64).zero_()
    c_p = get_ks_ring_buf(dev, 0, "cp_l2", cm * cn, torch.int32).view(cm, cn)
    at = [get_ks_ring_buf(dev, 0, f"at{j}", hm * hk, torch.int8).view(hm, hk) for j in range(4)]
    bt = [get_ks_ring_buf(dev, 0, f"bt{j}", hk * hn, torch.int8).view(hk, hn) for j in range(4)]
    u4, u5, u6 = [get_ks_ring_buf(dev, 0, f"u{j}", hm * hk, torch.int8).view(hm, hk) for j in range(3)]
    v4, v5, v6 = [get_ks_ring_buf(dev, 0, f"v{j}", hk * hn, torch.int8).view(hk, hn) for j in range(3)]
    for i, p in enumerate(crt.primes):
        mu = (1 << 32) // p + (1 if ((1 << 32) % p) > (p // 2) else 0)
        mu32, p24 = crt.mu32_cpu[i], crt.pow2_24_cpu[i]
        _proj_quads_pair(lib, a_int, b_int, at, bt, hm, hn, hk, ck, cn, p, mu, mu32, p24, stream)
        for x, y, o, sz in ((at[1], at[2], u4, hm * hk), (at[1], at[0], u5, hm * hk), (at[3], at[1], u6, hm * hk), (bt[3], bt[1], v4, hk * hn), (bt[1], bt[2], v5, hk * hn), (bt[1], bt[0], v6, hk * hn)):
            lib.launch_fp16_hadd2_barrett(x.data_ptr(), y.data_ptr(), o.data_ptr(), sz, p, -1, stream)
        ps = [_ks1_i8_ring(lib, u, v, p, mu, use_atomic, stream, slot=1).clone() for u, v in zip((at[3], at[2], at[1], at[0], u4, u5, u6), (bt[3], bt[2], bt[1], bt[0], v4, v5, v6))]
        if use_atomic: c_p.zero_()
        lib.launch_ks_w_ibc_recombine_s32(*(x.data_ptr() for x in ps), c_p.data_ptr(), hm, hn, cn, use_atomic, stream)
        lib.launch_crt_accumulate_prime_i128(c_p.data_ptr(), acc_hi.data_ptr(), acc_lo.data_ptr(), cm * cn, p, crt.y_cpu[i], mu32, crt.qh_cpu[i], crt.ql_cpu[i], stream)
    c_core = torch.empty((cm, cn), dtype=torch.float64, device=dev)
    scale = 2.0 ** (-104)
    lib.launch_crt_finalize_i128_fp64(acc_hi.data_ptr(), acc_lo.data_ptr(), row_s.data_ptr(), col_s.data_ptr(), c_core.data_ptr(), cm, cn, crt.m_hi * scale, crt.m_lo * scale, stream)
    return c_core
