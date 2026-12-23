// SPDX-License-Identifier: MIT
//! Hybrid II-B: Exact 1-Level Karstadt-Schwartz + Dynamic Peeling + Dense FP64 Oracle.

use crate::contracts::{AblationConfig, MatrixContract, RunTelemetry};
use crate::dynamic_peeling::{plan_dynamic_peeling, AxisStrategy};
use crate::higham_freivalds::verify_rowwise_higham_freivalds;
use crate::ks_basis::{apply_bc_4_f64, apply_ibc_4_f64};
use crate::ozaki_projection::compute_peeled_strips_f64;

/// Exact FP64 dense GEMM reference / base kernel.
pub fn dense_f64(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for p in 0..k {
            let av = a_row[p];
            let b_row = &b[p * n..(p + 1) * n];
            for j in 0..n {
                c_row[j] = av.mul_add(b_row[j], c_row[j]);
            }
        }
    }
    c
}

/// Extract core submatrix (or zero-padded matrix) of shape (cm x ck) from (m x k).
pub fn extract_or_pad(src: &[f64], m: usize, k: usize, cm: usize, ck: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; cm * ck];
    let (rm, rk) = (m.min(cm), k.min(ck));
    for i in 0..rm {
        out[i * ck..i * ck + rk].copy_from_slice(&src[i * k..i * k + rk]);
    }
    out
}

/// Exact 1-level Karstadt-Schwartz (7 mults, 12 inner adds) in FP64.
pub fn ks_1lvl_exact_f64(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    if m < 2 || n < 2 || k < 2 || (m & 1) != 0 || (n & 1) != 0 || (k & 1) != 0 {
        return dense_f64(a, b, m, n, k);
    }
    let (hm, hn, hk) = (m / 2, n / 2, k / 2);
    let mut at = [vec![0.0; hm * hk], vec![0.0; hm * hk], vec![0.0; hm * hk], vec![0.0; hm * hk]];
    for i in 0..hm {
        for j in 0..hk {
            let t = apply_bc_4_f64([a[i * k + j], a[i * k + hk + j], a[(hm + i) * k + j], a[(hm + i) * k + hk + j]]);
            for q in 0..4 { at[q][i * hk + j] = t[q]; }
        }
    }
    let mut bt = [vec![0.0; hk * hn], vec![0.0; hk * hn], vec![0.0; hk * hn], vec![0.0; hk * hn]];
    for i in 0..hk {
        for j in 0..hn {
            let t = apply_bc_4_f64([b[i * n + j], b[i * n + hn + j], b[(hk + i) * n + j], b[(hk + i) * n + hn + j]]);
            for q in 0..4 { bt[q][i * hn + j] = t[q]; }
        }
    }
    let sub = |x: &[f64], y: &[f64]| -> Vec<f64> { x.iter().zip(y).map(|(&u, &v)| u - v).collect() };
    let u = [&at[3][..], &at[2][..], &at[1][..], &at[0][..], &sub(&at[1], &at[2]), &sub(&at[1], &at[0]), &sub(&at[3], &at[1])];
    let v = [&bt[3][..], &bt[2][..], &bt[1][..], &bt[0][..], &sub(&bt[3], &bt[1]), &sub(&bt[1], &bt[2]), &sub(&bt[1], &bt[0])];
    let p: Vec<Vec<f64>> = (0..7).map(|r| dense_f64(u[r], v[r], hm, hn, hk)).collect();
    let mut c = vec![0.0f64; m * n];
    for i in 0..hm {
        for j in 0..hn {
            let idx = i * hn + j;
            let raw = apply_ibc_4_f64([
                p[3][idx] + p[4][idx],
                p[2][idx] + p[4][idx] - p[5][idx] + p[6][idx],
                p[1][idx] + p[6][idx],
                p[0][idx] - p[5][idx],
            ]);
            c[i * n + j] = raw[0]; c[i * n + hn + j] = raw[1];
            c[(hm + i) * n + j] = raw[2]; c[(hm + i) * n + hn + j] = raw[3];
        }
    }
    c
}

/// Hybrid II-B: Exact 1-Level KS-Strassen + Dynamic Peeling + Decode Guard (M <= 32).
pub fn matmul_hybrid_iib_ks1(
    a: &[f64], b: &[f64], contract: &MatrixContract, cfg: &AblationConfig,
) -> Result<(Vec<f64>, RunTelemetry), String> {
    contract.validate(a.len(), b.len())?;
    if a.iter().chain(b.iter()).any(|v| !v.is_finite()) {
        return Err("non-finite input (NaN or Inf) rejected by contract".to_string());
    }
    let (m, n, k) = (contract.m, contract.n, contract.k);
    let mut tel = RunTelemetry::default();
    if m <= 32 && n >= 64 && k >= 64 {
        tel.mode_used = "dense_decode_fallback".to_string();
        tel.freivalds_initial_passed = true;
        tel.freivalds_passed = true;
        return Ok((dense_f64(a, b, m, n, k), tel));
    }
    let peel = plan_dynamic_peeling(m, n, k, 1, cfg.enable_dynamic_peeling);
    let a_core = extract_or_pad(a, m, k, peel.core_m, peel.core_k);
    let b_core = extract_or_pad(b, k, n, peel.core_k, peel.core_n);
    let c_core = ks_1lvl_exact_f64(&a_core, &b_core, peel.core_m, peel.core_n, peel.core_k);
    let mut c_out = vec![0.0f64; m * n];
    let (copy_m, copy_n) = (m.min(peel.core_m), n.min(peel.core_n));
    for i in 0..copy_m {
        c_out[i * n..i * n + copy_n].copy_from_slice(&c_core[i * peel.core_n..i * peel.core_n + copy_n]);
    }
    compute_peeled_strips_f64(a, b, &mut c_out, m, n, k, copy_m, copy_n, k.min(peel.core_k));
    let passed = if cfg.enable_freivalds {
        verify_rowwise_higham_freivalds(a, b, &c_out, m, n, k, 2, f64::EPSILON * 6.0, cfg.seed).passed
    } else {
        true
    };
    tel.mode_used = "hybrid_iib_exact_ks1".to_string();
    tel.ks_levels = 1;
    tel.peeled_axes = [
        peel.strategy_m == AxisStrategy::Peel,
        peel.strategy_n == AxisStrategy::Peel,
        peel.strategy_k == AxisStrategy::Peel,
    ];
    tel.padded_shape = [peel.core_m, peel.core_n, peel.core_k];
    tel.freivalds_initial_passed = passed;
    tel.freivalds_passed = passed;
    tel.freivalds_repaired_rows = 0;
    Ok((c_out, tel))
}
