# SPDX-License-Identifier: MIT
"""Silicon-Ceiling 0-Level Zero-Copy Fused Ozaki-II Path (split from `cuda_driver.py` for `K1 <= 135L`)."""

from __future__ import annotations

import ctypes

import torch
from cuda_workspace import (
    get_aux_stream,
    get_cached_crt_tables,
    get_cublaslt_handle,
    get_cublaslt_plan,
    get_lt_workspace_bytes,
    get_workspace_buf,
    honest_workspace_bytes,
)


def run_ozaki_0lvl_fused(
    lib: ctypes.CDLL, a_c: torch.Tensor, b_c: torch.Tensor,
    s_primes: int, enable_outlier: bool, stream_obj: torch.cuda.Stream,
) -> tuple[torch.Tensor, int]:
    """Run coalesced amax + SMEM transpose proj + autotuned CublasLtPlan + int4/double2 CRT + 0-atomic outliers."""
    dev, (cm, ck), cn = a_c.device, a_c.shape, b_c.shape[1]
    if not (1 <= s_primes <= 32):
        raise ValueError(f"s_primes must be in 1..32, got {s_primes}")
    ac, bc, st0 = a_c.contiguous(), b_c.contiguous(), stream_obj.cuda_stream
    crt, lt_bytes = get_cached_crt_tables(s_primes, dev), get_lt_workspace_bytes(dev)
    a_rm, a_l2, a_sp = get_workspace_buf(dev, "a_rm", cm, torch.float64), get_workspace_buf(dev, "a_l2", cm, torch.float64), get_workspace_buf(dev, "a_sp", 2 * cm, torch.float64)
    b_rm, b_l2, b_sp = get_workspace_buf(dev, "b_rm", cn, torch.float64), get_workspace_buf(dev, "b_l2", cn, torch.float64), get_workspace_buf(dev, "b_sp", 2 * cn, torch.float64)
    row_s, col_s = get_workspace_buf(dev, "row_s", cm, torch.float64), get_workspace_buf(dev, "col_s", cn, torch.float64)
    row_sh, col_sh = get_workspace_buf(dev, "row_sh", cm, torch.int32), get_workspace_buf(dev, "col_sh", cn, torch.int32)
    tau_a, tau_b = get_workspace_buf(dev, "tau_a", 1, torch.float64), get_workspace_buf(dev, "tau_b", 1, torch.float64)
    gnnz_a, gnnz_b = get_workspace_buf(dev, "gnnz_a", 1, torch.int32), get_workspace_buf(dev, "gnnz_b", 1, torch.int32)
    max_oa, max_ob = max(64, (cm * ck) // 50), max(64, (ck * cn) // 50)
    a_ov, a_oi = get_workspace_buf(dev, "a_ov", max_oa, torch.float64), get_workspace_buf(dev, "a_oi", max_oa, torch.int64)
    b_ov, b_oi = get_workspace_buf(dev, "b_ov", max_ob, torch.float64), get_workspace_buf(dev, "b_oi", max_ob, torch.int64)
    a_i8, b_i8 = get_workspace_buf(dev, "a_i8", s_primes * cm * ck, torch.int8), get_workspace_buf(dev, "b_i8_t", s_primes * cn * ck, torch.int8)
    c_i32, lt_ws = get_workspace_buf(dev, "c_i32", s_primes * cm * cn, torch.int32), get_workspace_buf(dev, "lt_ws", lt_bytes, torch.uint8)

    en = 1 if enable_outlier else 0
    lib.launch_row_col_amax_l2_f64(ac.data_ptr(), bc.data_ptr(), a_rm.data_ptr(), a_l2.data_ptr(), a_sp.data_ptr(), b_rm.data_ptr(), b_l2.data_ptr(), b_sp.data_ptr(), cm, cn, ck, st0)
    lib.launch_compute_tau_and_clamp_exps_f64(a_rm.data_ptr(), a_l2.data_ptr(), a_sp.data_ptr(), row_s.data_ptr(), row_sh.data_ptr(), tau_a.data_ptr(), gnnz_a.data_ptr(), cm, ck, en, crt.half_log2_m_half, st0)
    lib.launch_compute_tau_and_clamp_exps_f64(b_rm.data_ptr(), b_l2.data_ptr(), b_sp.data_ptr(), col_s.data_ptr(), col_sh.data_ptr(), tau_b.data_ptr(), gnnz_b.data_ptr(), cn, ck, en, crt.half_log2_m_half, st0)
    h = get_cublaslt_handle(lib, dev)

    if cm * cn >= 2048 * 2048 and s_primes >= 4:
        s1_obj, ev0, ev1 = get_aux_stream(dev)
        c0, c1, half_ws, st1 = s_primes // 2, s_primes - (s_primes // 2), lt_bytes // 2, s1_obj.cuda_stream
        ev0.record(stream_obj); s1_obj.wait_event(ev0)
        try:
            lib.launch_proj_a_packed_i8(ac.data_ptr(), row_sh.data_ptr(), tau_a.data_ptr(), crt.p_t.data_ptr(), crt.mu32_t.data_ptr(), crt.pow2_24_t.data_ptr(), a_i8.data_ptr(), a_ov.data_ptr(), a_oi.data_ptr(), gnnz_a.data_ptr(), cm, ck, c0, 0, max_oa, en, st0)
            lib.launch_proj_b_smem_transpose_i8(bc.data_ptr(), col_sh.data_ptr(), tau_b.data_ptr(), crt.p_t.data_ptr(), crt.mu32_t.data_ptr(), crt.pow2_24_t.data_ptr(), b_i8.data_ptr(), b_ov.data_ptr(), b_oi.data_ptr(), gnnz_b.data_ptr(), ck, cn, c0, 0, max_ob, en, st0)
            lib.launch_proj_a_packed_i8(ac.data_ptr(), row_sh.data_ptr(), tau_a.data_ptr(), crt.p_t.data_ptr(), crt.mu32_t.data_ptr(), crt.pow2_24_t.data_ptr(), a_i8.data_ptr(), a_ov.data_ptr(), a_oi.data_ptr(), gnnz_a.data_ptr(), cm, ck, c1, c0, max_oa, 0, st1)
            lib.launch_proj_b_smem_transpose_i8(bc.data_ptr(), col_sh.data_ptr(), tau_b.data_ptr(), crt.p_t.data_ptr(), crt.mu32_t.data_ptr(), crt.pow2_24_t.data_ptr(), b_i8.data_ptr(), b_ov.data_ptr(), b_oi.data_ptr(), gnnz_b.data_ptr(), ck, cn, c1, c0, max_ob, 0, st1)
            p0 = get_cublaslt_plan(lib, dev, cm, cn, ck, c0, a_i8.data_ptr(), b_i8.data_ptr(), c_i32.data_ptr(), lt_ws.data_ptr(), half_ws, st0)
            rc0 = lib.apex_cublaslt_plan_exec(h, p0, a_i8.data_ptr(), b_i8.data_ptr(), c_i32.data_ptr(), lt_ws.data_ptr(), half_ws, st0)
            a1_p, b1_p, c1_p, w1_p = a_i8.data_ptr() + c0 * cm * ck, b_i8.data_ptr() + c0 * cn * ck, c_i32.data_ptr() + c0 * cm * cn * 4, lt_ws.data_ptr() + half_ws
            p1 = get_cublaslt_plan(lib, dev, cm, cn, ck, c1, a1_p, b1_p, c1_p, w1_p, half_ws, st1)
            rc1 = lib.apex_cublaslt_plan_exec(h, p1, a1_p, b1_p, c1_p, w1_p, half_ws, st1)
            if rc0 != 0 or rc1 != 0:
                raise RuntimeError(f"cublasLt plan_exec failed: rc0={rc0}, rc1={rc1}")
        finally:
            ev1.record(s1_obj); stream_obj.wait_event(ev1)
    else:
        lib.launch_proj_a_packed_i8(ac.data_ptr(), row_sh.data_ptr(), tau_a.data_ptr(), crt.p_t.data_ptr(), crt.mu32_t.data_ptr(), crt.pow2_24_t.data_ptr(), a_i8.data_ptr(), a_ov.data_ptr(), a_oi.data_ptr(), gnnz_a.data_ptr(), cm, ck, s_primes, 0, max_oa, en, st0)
        lib.launch_proj_b_smem_transpose_i8(bc.data_ptr(), col_sh.data_ptr(), tau_b.data_ptr(), crt.p_t.data_ptr(), crt.mu32_t.data_ptr(), crt.pow2_24_t.data_ptr(), b_i8.data_ptr(), b_ov.data_ptr(), b_oi.data_ptr(), gnnz_b.data_ptr(), ck, cn, s_primes, 0, max_ob, en, st0)
        plan = get_cublaslt_plan(lib, dev, cm, cn, ck, s_primes, a_i8.data_ptr(), b_i8.data_ptr(), c_i32.data_ptr(), lt_ws.data_ptr(), lt_bytes, st0)
        if (rc := lib.apex_cublaslt_plan_exec(h, plan, a_i8.data_ptr(), b_i8.data_ptr(), c_i32.data_ptr(), lt_ws.data_ptr(), lt_bytes, st0)) != 0:
            raise RuntimeError(f"cublasLt plan_exec failed: rc={rc}")

    c_core = torch.empty((cm, cn), dtype=torch.float64, device=dev)
    scale = 2.0 ** (-104)
    lib.launch_crt_fused_batched_i128_fp64(c_i32.data_ptr(), crt.p_t.data_ptr(), crt.y_t.data_ptr(), crt.mu32_t.data_ptr(), crt.qh_t.data_ptr(), crt.ql_t.data_ptr(), row_s.data_ptr(), col_s.data_ptr(), c_core.data_ptr(), cm, cn, s_primes, crt.m_hi * scale, crt.m_lo * scale, st0)
    if enable_outlier:
        if int(gnnz_a.item()) > max_oa or int(gnnz_b.item()) > max_ob:
            return torch.matmul(ac, bc), honest_workspace_bytes(cm, cn, ck, s_primes, 0, lt_bytes)
        lib.launch_accum_a_out_b_f64(c_core.data_ptr(), a_ov.data_ptr(), a_oi.data_ptr(), gnnz_a.data_ptr(), bc.data_ptr(), cm, cn, ck, max_oa, st0)
        lib.launch_accum_a_sm_b_out_f64(c_core.data_ptr(), ac.data_ptr(), tau_a.data_ptr(), b_ov.data_ptr(), b_oi.data_ptr(), gnnz_b.data_ptr(), cm, cn, ck, max_ob, st0)
    return c_core, honest_workspace_bytes(cm, cn, ck, s_primes, 0, lt_bytes)
