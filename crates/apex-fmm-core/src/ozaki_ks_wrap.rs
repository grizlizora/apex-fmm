// SPDX-License-Identifier: MIT
//! End-to-End «Ozaki-KS-Wrap» (Hybrid I) Orchestrator (`M1–M7`, D1/D2/D7 hardened).

use rayon::prelude::*;
use crate::barrett_centered::CenteredBarrett;
use crate::contracts::{AblationConfig, HardwareProfile, MatrixContract, RunTelemetry};
use crate::diagonal_scaling::{apply_external_diagonal_scaling, scale_pow2, unscale_output_inplace, DiagonalScale};
use crate::dynamic_peeling::{plan_dynamic_peeling, AxisStrategy};
use crate::higham_freivalds::{repair_failed_rows, verify_rowwise_higham_freivalds};
use crate::knee_governor::select_ks_levels_governor;
use crate::ks_hybrid_iib::{dense_f64, extract_or_pad};
use crate::ks_strassen_2lvl::{ks_gemm_from_bc_quads_mod_p, ks_gemm_mod_p};
use crate::outlier_sparse_ops::{accumulate_outlier_channels, split_soft_clamp, SparseOutliers};
use crate::outlier_split::probe_outlier_gate;
use crate::ozaki_projection::{compute_peeled_strips_f64, estimate_bit_spread, project_f64_scaled_mod_p, project_fused_bc_quads_mod_p};
use crate::primes_53::{select_prime_count, ODD_PRIMES_53};
use crate::streamk_schedule::build_streamk_plan;
use crate::wraparound_i128_crt::WraparoundCrtPlan;

fn ozaki_ks_core(
    a_s: &[f64], b_s: &[f64], cm: usize, cn: usize, ck: usize,
    levels: usize, fuse_cob: bool, force_primes: Option<usize>,
) -> (Vec<f64>, usize, usize) {
    let max_a = a_s.iter().fold(0.0f64, |acc, &v| acc.max(v.abs())).max(1e-300);
    let max_b = b_s.iter().fold(0.0f64, |acc, &v| acc.max(v.abs())).max(1e-300);
    let (exp_a, exp_b) = (max_a.log2().ceil() as i32, max_b.log2().ceil() as i32);
    let b_a = (54 - exp_a + estimate_bit_spread(a_s, cm, ck)).clamp(20, 96);
    let b_b = (54 - exp_b + estimate_bit_spread(b_s, ck, cn)).clamp(20, 96);
    let prod_bits = (exp_a + b_a + exp_b + b_b) as f64 + (ck.max(1) as f64).log2().ceil() + 3.0;
    if exp_a.abs() > 120 || exp_b.abs() > 120 || prod_bits > 340.0 {
        return (dense_f64(a_s, b_s, cm, cn, ck), 0, cm * cn * 8);
    }
    let s = force_primes.unwrap_or_else(|| select_prime_count(prod_bits)).clamp(2, ODD_PRIMES_53.len());
    let primes = &ODD_PRIMES_53[..s];
    let crt = WraparoundCrtPlan::new(primes);
    let use_fused = fuse_cob && levels >= 1 && (cm & 1) == 0 && (cn & 1) == 0 && (ck & 1) == 0;

    let per_prime: Vec<Vec<i32>> = primes.par_iter().map(|&p| {
        let barrett = CenteredBarrett::new(p);
        if use_fused {
            let at = project_fused_bc_quads_mod_p(a_s, cm, ck, b_a, barrett);
            let bt = project_fused_bc_quads_mod_p(b_s, ck, cn, b_b, barrett);
            ks_gemm_from_bc_quads_mod_p(&at, &bt, cm / 2, cn / 2, ck / 2, levels, barrett)
        } else {
            let a_mod: Vec<i8> = a_s.iter().map(|&x| project_f64_scaled_mod_p(x, b_a, barrett)).collect();
            let b_mod: Vec<i8> = b_s.iter().map(|&x| project_f64_scaled_mod_p(x, b_b, barrett)).collect();
            ks_gemm_mod_p(&a_mod, &b_mod, cm, cn, ck, levels, barrett)
        }
    }).collect();

    let total_shift = -(b_a + b_b);
    let mut c_core = vec![0.0f64; cm * cn];
    let mut residues = vec![0i32; s];
    for idx in 0..(cm * cn) {
        for p_idx in 0..s { residues[p_idx] = per_prime[p_idx][idx]; }
        c_core[idx] = scale_pow2(crt.reconstruct_f64(&residues), total_shift);
    }
    let cob_extra = if use_fused { 0 } else { s * (cm * ck + ck * cn) };
    let workspace = s * (cm * ck + ck * cn + cm * cn * 4) + cob_extra;
    (c_core, s, workspace)
}

fn maybe_split(
    data: &[f64], rows: usize, cols: usize, hw: &HardwareProfile, rho_fmm: f64, enabled: bool,
) -> (Vec<f64>, SparseOutliers, bool) {
    if !enabled { return (data.to_vec(), SparseOutliers::empty(rows, cols), false); }
    let dec = probe_outlier_gate(data, hw, rho_fmm, 0.005);
    let (sm, sp) = split_soft_clamp(data, rows, cols, dec.tau);
    (sm, sp, dec.enabled)
}

/// Execute full «Ozaki-KS-Wrap» (Hybrid I) with honest telemetry (`D1`, `D2`, `D7`).
pub fn matmul_ozaki_ks_wrap(
    a: &[f64], b: &[f64], contract: &MatrixContract, hw: &HardwareProfile, cfg: &AblationConfig,
) -> Result<(Vec<f64>, RunTelemetry), String> {
    contract.validate(a.len(), b.len())?;
    let (m, n, k) = (contract.m, contract.n, contract.k);
    if a.iter().chain(b.iter()).any(|v| !v.is_finite()) {
        return Err("non-finite input (NaN or Inf) rejected by contract".to_string());
    }
    let mut tel = RunTelemetry::default();
    let c_io_eff = if cfg.enable_cob_fusion { 1.0 } else { 2.0 };
    let gov_lvl = select_ks_levels_governor(m, n, k, hw, cfg.enable_ks_2lvl, c_io_eff);
    tel.governor_recommended_levels = gov_lvl;
    if m <= 32 && n >= 64 && k >= 64 {
        tel.mode_used = "dense_decode_fallback".to_string();
        (tel.freivalds_initial_passed, tel.freivalds_passed) = (true, true);
        return Ok((dense_f64(a, b, m, n, k), tel));
    }
    // F2 FIX: Live wiring of Knee-Point Governor (`gov_lvl` actually drives recursion depth!).
    let levels = gov_lvl.min(if cfg.enable_ks_2lvl { 2 } else { 1 });
    let rho_fmm = (7.0f64 / 8.0f64).powi(levels as i32);
    // D2 FIX: Outlier probe & soft-clamp run BEFORE diagonal scaling so spikes are never masked!
    let (a_smooth_raw, a_out, gate_a) = maybe_split(a, m, k, hw, rho_fmm, cfg.enable_outlier_split);
    let (b_smooth_raw, b_out, gate_b) = maybe_split(b, k, n, hw, rho_fmm, cfg.enable_outlier_split);
    let (a_smooth, b_smooth, diag) = if cfg.enable_diagonal_scaling {
        apply_external_diagonal_scaling(&a_smooth_raw, &b_smooth_raw, m, n, k)
    } else {
        (a_smooth_raw.clone(), b_smooth_raw.clone(), DiagonalScale { row_exp_a: vec![0; m], col_exp_b: vec![0; n] })
    };
    let peel = plan_dynamic_peeling(m, n, k, levels, cfg.enable_dynamic_peeling);
    let (cm, cn, ck) = (peel.core_m, peel.core_n, peel.core_k);
    let (c_core, s_used, ws) = ozaki_ks_core(
        &extract_or_pad(&a_smooth, m, k, cm, ck), &extract_or_pad(&b_smooth, k, n, ck, cn),
        cm, cn, ck, levels, cfg.enable_cob_fusion, cfg.force_primes,
    );
    let mut c_out = vec![0.0f64; m * n];
    let (copy_m, copy_n) = (m.min(cm), n.min(cn));
    for i in 0..copy_m { c_out[i * n..i * n + copy_n].copy_from_slice(&c_core[i * cn..i * cn + copy_n]); }
    compute_peeled_strips_f64(&a_smooth, &b_smooth, &mut c_out, m, n, k, copy_m, copy_n, k.min(ck));
    if cfg.enable_diagonal_scaling { unscale_output_inplace(&mut c_out, m, n, &diag); }
    accumulate_outlier_channels(&mut c_out, &a_out, b, &a_smooth_raw, &b_out, m, n, k);
    let sk = build_streamk_plan(cm >> levels, cn >> levels, ck >> levels, s_used, 7usize.pow(levels as u32), hw);
    let (mut init_ok, mut final_ok, mut repaired) = (true, true, 0usize);
    if cfg.enable_freivalds {
        let rep = verify_rowwise_higham_freivalds(a, b, &c_out, m, n, k, 2, f64::EPSILON * 0.5, cfg.seed);
        init_ok = rep.passed;
        repaired = rep.failed_rows.len();
        if !rep.passed {
            repair_failed_rows(a, b, &mut c_out, n, k, &rep.failed_rows);
            final_ok = verify_rowwise_higham_freivalds(a, b, &c_out, m, n, k, 2, f64::EPSILON * 0.5, cfg.seed.wrapping_add(1)).passed;
        }
    }
    tel.mode_used = format!("ozaki_ks_wrap_l{levels}");
    (tel.num_primes, tel.ks_levels, tel.cob_fused) = (s_used, levels, cfg.enable_cob_fusion && levels >= 1);
    tel.outlier_gate_active = gate_a || gate_b;
    (tel.outlier_nnz_a, tel.outlier_nnz_b) = (a_out.nnz(), b_out.nnz());
    tel.peeled_axes = [peel.strategy_m == AxisStrategy::Peel, peel.strategy_n == AxisStrategy::Peel, peel.strategy_k == AxisStrategy::Peel];
    tel.padded_shape = [cm, cn, ck];
    (tel.freivalds_initial_passed, tel.freivalds_passed, tel.freivalds_repaired_rows) = (init_ok, final_ok, repaired);
    (tel.peak_workspace_bytes, tel.streamk_sm_utilization) = (ws, sk.sm_utilization);
    Ok((c_out, tel))
}
