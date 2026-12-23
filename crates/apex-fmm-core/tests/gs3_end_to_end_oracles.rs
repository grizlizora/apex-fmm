// SPDX-License-Identifier: MIT
//! GS-3, F2 & F3 Rust Oracles: zero Freivalds repair masking, active Outlier Split with prime
//! reduction, live Knee-Point Governor depth selection, CoB fusion workspace, and determinism.

use apex_fmm_core::contracts::{AblationConfig, HardwareProfile, Layout, MatrixContract};
use apex_fmm_core::dynamic_peeling::plan_dynamic_peeling;
use apex_fmm_core::knee_governor::{adaptive_knee_horizon, select_ks_levels_governor};
use apex_fmm_core::ks_hybrid_iib::dense_f64;
use apex_fmm_core::ozaki_ks_wrap::matmul_ozaki_ks_wrap;
use apex_fmm_core::streamk_schedule::build_streamk_plan;

fn splitmix_f64(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
}

fn rel_fro_err(got: &[f64], want: &[f64]) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want.iter()) {
        let d = g - w;
        num += d * d;
        den += w * w;
    }
    num.sqrt() / den.sqrt().max(1e-300)
}

#[test]
fn gs3_d1_d2_gaussian_zero_regret_ill_conditioned_and_live_governor() {
    let hw = HardwareProfile::cpu_local();
    let cfg = AblationConfig::default();
    let mut rng = 101u64;
    let (m, n, k) = (32usize, 32usize, 32usize);
    let a: Vec<f64> = (0..m * k).map(|_| splitmix_f64(&mut rng)).collect();
    let b: Vec<f64> = (0..k * n).map(|_| splitmix_f64(&mut rng)).collect();
    let contract = MatrixContract { m, n, k, layout_a: Layout::RowMajor, layout_b: Layout::RowMajor, layout_c: Layout::RowMajor };
    let (c, tel) = matmul_ozaki_ks_wrap(&a, &b, &contract, &hw, &cfg).unwrap();
    let (c2, _) = matmul_ozaki_ks_wrap(&a, &b, &contract, &hw, &cfg).unwrap();
    assert_eq!(c, c2, "D8 bit-exact determinism failed");
    assert_eq!(tel.ks_levels, tel.governor_recommended_levels, "F2 governor must drive live ks_levels");
    assert_eq!(tel.ks_levels, 2, "32x32 on cpu_local must select 2-level KS");
    assert!(!tel.outlier_gate_active && tel.outlier_nnz_a == 0);
    assert!(tel.freivalds_initial_passed && tel.freivalds_repaired_rows == 0);
    assert!(rel_fro_err(&c, &dense_f64(&a, &b, m, n, k)) < 1e-14);

    // F2: Tiny 8x8 on cpu_local -> governor selects levels == 0 (below roofline crossover).
    let tiny = MatrixContract { m: 8, n: 8, k: 8, layout_a: Layout::RowMajor, layout_b: Layout::RowMajor, layout_c: Layout::RowMajor };
    let (_, tel_tiny) = matmul_ozaki_ks_wrap(&a[..64], &b[..64], &tiny, &hw, &cfg).unwrap();
    assert_eq!(tel_tiny.ks_levels, 0);

    // Row/col ill-conditioned (kappa = 1e12): zero repair, Zero-Regret OFF, < 1e-13 accuracy.
    let (mut a_ill, mut b_ill) = (a.clone(), b.clone());
    for i in 0..m {
        let s = 10.0f64.powf(-6.0 + 12.0 * (i as f64) / ((m - 1) as f64));
        for p in 0..k { a_ill[i * k + p] *= s; }
    }
    for j in 0..n {
        let s = 10.0f64.powf(6.0 - 12.0 * (j as f64) / ((n - 1) as f64));
        for p in 0..k { b_ill[p * n + j] *= s; }
    }
    let (c_ill, tel_ill) = matmul_ozaki_ks_wrap(&a_ill, &b_ill, &contract, &hw, &cfg).unwrap();
    assert!(!tel_ill.outlier_gate_active, "F3 Zero-Regret must stay OFF on row/col scaling");
    assert!(tel_ill.freivalds_initial_passed && tel_ill.freivalds_repaired_rows == 0);
    assert!(rel_fro_err(&c_ill, &dense_f64(&a_ill, &b_ill, m, n, k)) < 1e-13);
}

#[test]
fn gs3_d2_active_outlier_split_saves_primes_cob_fusion_and_peeling() {
    let hw = HardwareProfile::cpu_local();
    let mut rng = 777u64;
    let (m, n, k) = (37usize, 35usize, 41usize);
    let mut a: Vec<f64> = (0..m * k).map(|_| splitmix_f64(&mut rng)).collect();
    let b: Vec<f64> = (0..k * n).map(|_| splitmix_f64(&mut rng)).collect();
    a[0] = 1e4;
    a[5 * k + 7] = -1e4;
    a[19 * k + 31] = 1e4;
    let contract = MatrixContract { m, n, k, layout_a: Layout::RowMajor, layout_b: Layout::RowMajor, layout_c: Layout::RowMajor };
    let (c_on, tel_on) = matmul_ozaki_ks_wrap(&a, &b, &contract, &hw, &AblationConfig::default()).unwrap();
    let cfg_off = AblationConfig { enable_outlier_split: false, ..AblationConfig::default() };
    let (_, tel_off) = matmul_ozaki_ks_wrap(&a, &b, &contract, &hw, &cfg_off).unwrap();
    assert!(tel_on.outlier_gate_active && tel_on.outlier_nnz_a == 3);
    assert!(tel_on.num_primes + 2 <= tel_off.num_primes);
    assert!(tel_on.freivalds_initial_passed && tel_on.freivalds_repaired_rows == 0);
    assert!(rel_fro_err(&c_on, &dense_f64(&a, &b, m, n, k)) < 1e-13);

    // CoB fusion ablation: fused uses strictly less workspace than unfused!
    let cfg_unfused = AblationConfig { enable_cob_fusion: false, ..AblationConfig::default() };
    let (_, tel_u) = matmul_ozaki_ks_wrap(&a, &b, &contract, &hw, &cfg_unfused).unwrap();
    assert!(tel_on.cob_fused && !tel_u.cob_fused && tel_on.peak_workspace_bytes < tel_u.peak_workspace_bytes);

    let h100 = HardwareProfile::default();
    let peel = plan_dynamic_peeling(777, 5120, 12288, 2, true);
    assert_eq!((peel.core_m, peel.waste_ratio), (776, 0.0));
    let sk = build_streamk_plan(776 / 4, 5120 / 4, 12288 / 4, 18, 49, &h100);
    assert!(sk.sm_utilization >= 0.94 && sk.fixup_bytes <= 19_400_000);
    assert!(plan_dynamic_peeling(16, 4096, 4096, 2, true).decode_fallback);
    assert_eq!(adaptive_knee_horizon(&[1.0, 0.2, 0.19, 0.185], 4), 2);
    assert_eq!(select_ks_levels_governor(1024, 1024, 1024, &h100, true, 2.0), 0);
    assert!(select_ks_levels_governor(8192, 8192, 8192, &h100, true, 2.0) >= 1);
}
