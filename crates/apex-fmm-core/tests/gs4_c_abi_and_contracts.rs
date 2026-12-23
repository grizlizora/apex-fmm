// SPDX-License-Identifier: MIT
//! F3 Restored Rust Oracles: NaN/Inf rejection, apex_dgemm, CBLAS NoTrans+lda>k, ColMajor (102),
//! TransA/TransB (112), exact minimal CBLAS span (F4), apex_hgemm, Freivalds sign-flip, decode accuracy.

use apex_fmm_core::c_abi_blas::{apex_cblas_dgemm, apex_dgemm, apex_hgemm, APEX_ERR_SHAPE, APEX_OK};
use apex_fmm_core::contracts::{AblationConfig, HardwareProfile, Layout, MatrixContract};
use apex_fmm_core::higham_freivalds::verify_rowwise_higham_freivalds;
use apex_fmm_core::ks_hybrid_iib::{dense_f64, matmul_hybrid_iib_ks1};
use apex_fmm_core::ozaki_ks_wrap::matmul_ozaki_ks_wrap;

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
fn f3_nan_inf_rejection_freivalds_sign_flip_and_decode_accuracy() {
    let (m, n, k) = (12usize, 14usize, 16usize);
    let mut rng = 555u64;
    let a: Vec<f64> = (0..m * k).map(|_| splitmix_f64(&mut rng)).collect();
    let b: Vec<f64> = (0..k * n).map(|_| splitmix_f64(&mut rng)).collect();
    let contract = MatrixContract { m, n, k, layout_a: Layout::RowMajor, layout_b: Layout::RowMajor, layout_c: Layout::RowMajor };
    let hw = HardwareProfile::cpu_local();
    let cfg = AblationConfig::default();

    let mut a_nan = a.clone();
    a_nan[3] = f64::NAN;
    assert!(matmul_ozaki_ks_wrap(&a_nan, &b, &contract, &hw, &cfg).is_err());
    let mut b_inf = b.clone();
    b_inf[5] = f64::INFINITY;
    assert!(matmul_ozaki_ks_wrap(&a, &b_inf, &contract, &hw, &cfg).is_err());

    let c_ref = dense_f64(&a, &b, m, n, k);
    let mut c_flip = c_ref.clone();
    c_flip[5 * n + 3] = -c_flip[5 * n + 3];
    let bad = verify_rowwise_higham_freivalds(&a, &b, &c_flip, m, n, k, 3, f64::EPSILON * 0.5, 42);
    assert!(!bad.passed && bad.failed_rows.contains(&5));

    // Decode M=16 numeric accuracy check (F3).
    let (dm, dn, dk) = (16usize, 64usize, 64usize);
    let ad: Vec<f64> = (0..dm * dk).map(|_| splitmix_f64(&mut rng)).collect();
    let bd: Vec<f64> = (0..dk * dn).map(|_| splitmix_f64(&mut rng)).collect();
    let dc = MatrixContract { m: dm, n: dn, k: dk, layout_a: Layout::RowMajor, layout_b: Layout::RowMajor, layout_c: Layout::RowMajor };
    let (cd, tel_d) = matmul_hybrid_iib_ks1(&ad, &bd, &dc, &cfg).unwrap();
    assert_eq!(tel_d.mode_used, "dense_decode_fallback");
    assert!(tel_d.freivalds_initial_passed && tel_d.freivalds_repaired_rows == 0);
    assert!(rel_fro_err(&cd, &dense_f64(&ad, &bd, dm, dn, dk)) < 1e-14);
}

#[test]
fn f3_f4_c_abi_dgemm_hgemm_notrans_transb_colmajor_exact_span() {
    let (m, n, k) = (12usize, 14usize, 16usize);
    let mut rng = 999u64;
    let a: Vec<f64> = (0..m * k).map(|_| splitmix_f64(&mut rng)).collect();
    let b: Vec<f64> = (0..k * n).map(|_| splitmix_f64(&mut rng)).collect();
    let c_ref = dense_f64(&a, &b, m, n, k);

    // 1. apex_dgemm direct test
    let mut c_d = vec![0.0f64; m * n];
    assert_eq!(unsafe { apex_dgemm(m as i32, n as i32, k as i32, 1.0, a.as_ptr(), b.as_ptr(), 0.0, c_d.as_mut_ptr()) }, APEX_OK);
    assert!(rel_fro_err(&c_d, &c_ref) < 1e-14);

    // 2. RowMajor (101) + NoTrans (111) + TransB (112) with padded lda > k, ldb > k, exact minimal span!
    let (lda, ldb, ldc) = (k + 3, k + 2, n + 4);
    let mut a_p = vec![77.0; (m - 1) * lda + k];
    for i in 0..m { for p in 0..k { a_p[i * lda + p] = a[i * k + p]; } }
    let mut bt_p = vec![66.0; (n - 1) * ldb + k];
    for j in 0..n { for p in 0..k { bt_p[j * ldb + p] = b[p * n + j]; } }
    let mut c_p = vec![2.0; (m - 1) * ldc + n];
    assert_eq!(
        unsafe { apex_cblas_dgemm(101, 111, 112, m as i32, n as i32, k as i32, 2.5, a_p.as_ptr(), lda as i32, bt_p.as_ptr(), ldb as i32, -0.75, c_p.as_mut_ptr(), ldc as i32) },
        APEX_OK
    );
    let mut got = vec![0.0; m * n];
    for i in 0..m { for j in 0..n { got[i * n + j] = c_p[i * ldc + j]; } }
    let want: Vec<f64> = c_ref.iter().map(|&v| 2.5 * v - 1.5).collect();
    assert!(rel_fro_err(&got, &want) < 1e-13);

    // 3. ColMajor (102) + NoTrans/NoTrans with padded lda > m, ldb > k, ldc > m
    let (clda, cldb, cldc) = (m + 2, k + 3, m + 1);
    let mut ac = vec![0.0; (k - 1) * clda + m];
    for i in 0..m { for p in 0..k { ac[p * clda + i] = a[i * k + p]; } }
    let mut bc = vec![0.0; (n - 1) * cldb + k];
    for p in 0..k { for j in 0..n { bc[j * cldb + p] = b[p * n + j]; } }
    let mut cc = vec![0.0; (n - 1) * cldc + m];
    assert_eq!(
        unsafe { apex_cblas_dgemm(102, 111, 111, m as i32, n as i32, k as i32, 1.0, ac.as_ptr(), clda as i32, bc.as_ptr(), cldb as i32, 0.0, cc.as_mut_ptr(), cldc as i32) },
        APEX_OK
    );
    for i in 0..m { for j in 0..n { got[i * n + j] = cc[j * cldc + i]; } }
    assert!(rel_fro_err(&got, &c_ref) < 1e-13);
    assert_eq!(unsafe { apex_cblas_dgemm(101, 111, 111, m as i32, n as i32, k as i32, 1.0, a.as_ptr(), 1, b.as_ptr(), n as i32, 0.0, c_d.as_mut_ptr(), n as i32) }, APEX_ERR_SHAPE);

    // 4. apex_hgemm value verification
    let (af, bf): (Vec<f32>, Vec<f32>) = (a.iter().map(|&v| v as f32).collect(), b.iter().map(|&v| v as f32).collect());
    let mut cf = vec![0.0f32; m * n];
    assert_eq!(unsafe { apex_hgemm(m as i32, n as i32, k as i32, 1.0, af.as_ptr(), bf.as_ptr(), 0.0, cf.as_mut_ptr()) }, APEX_OK);
    assert!(rel_fro_err(&cf.iter().map(|&v| v as f64).collect::<Vec<_>>(), &c_ref) < 1e-5);
}
