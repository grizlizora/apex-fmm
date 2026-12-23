// SPDX-License-Identifier: MIT
//! GS-1 & GS-5 Tier 0 Oracle: Exhaustive 3.47M Barrett, i128 Q0.128 CRT^-1 (40-bit cancellation),
//! and Exact 1-Level / 2-Level Karstadt-Schwartz algebraic identity over all 53 primes.

use apex_fmm_core::barrett_centered::{fp16_exact_integer_bound_holds, CenteredBarrett};
use apex_fmm_core::ks_basis::{ks_inner_add_count, BC, IBC};
use apex_fmm_core::ks_strassen_2lvl::{dense_gemm_mod_p, ks_gemm_mod_p};
use apex_fmm_core::primes_53::{select_prime_count, ODD_PRIMES_53};
use apex_fmm_core::wraparound_i128_crt::{half_even_div, WraparoundCrtPlan};

#[test]
fn gs1_exhaustive_barrett_3_47m_zero_errors() {
    assert_eq!(ODD_PRIMES_53.len(), 53);
    assert!(fp16_exact_integer_bound_holds(4, 125));
    let mut total = 0usize;
    for &p in &ODD_PRIMES_53 {
        assert!(p <= 251 && (p & 1) == 1);
        let b = CenteredBarrett::new(p);
        let p32 = p as i32;
        let hp = (p32 - 1) / 2;
        for x in i16::MIN..=i16::MAX {
            let xi = x as i32;
            let got = b.reduce_i32(xi) as i32;
            let fp = b.reduce_fp32_pipeline(xi) as i32;
            let mut want = xi % p32;
            if want > hp { want -= p32; } else if want < -hp { want += p32; }
            assert_eq!(got, want, "Barrett mismatch for p={p}, x={xi}");
            assert_eq!(fp, want, "FP32 Barrett mismatch for p={p}, x={xi}");
            assert!(got >= -hp && got <= hp);
            total += 1;
        }
    }
    assert_eq!(total, 3_473_408);
}

#[test]
fn gs1_i128_wraparound_crt_40bit_cancellation_and_falsification() {
    // Verify half_even_div exact tie-to-even contract.
    assert_eq!(half_even_div(5, 2).unwrap(), 2);
    assert_eq!(half_even_div(7, 2).unwrap(), 4);
    assert_eq!(half_even_div(-5, 2).unwrap(), -2);
    assert!(half_even_div(1, 0).is_err());

    // Case A: 14 primes (M ~ 2^108 < 2^118.7): even v = 1 has <= 0.5 integer error!
    let crt14 = WraparoundCrtPlan::new(&ODD_PRIMES_53[..14]);
    assert!(crt14.guaranteed_fractional_bits() >= 118.0);
    for &v in &[0i128, 1, -1, 42, -987_654_321, (1i128 << 53) - 3, -(1i128 << 85)] {
        let res: Vec<i32> = crt14.primes.iter().map(|&p| (v.rem_euclid(p as i128)) as i32).collect();
        let rec = crt14.reconstruct_f64(&res);
        assert!((rec - v as f64).abs() <= (v.unsigned_abs() as f64 * f64::EPSILON * 2.0).max(0.05));
    }

    // Case B: 18 primes (M ~ 2^138): 40-bit & 60-bit catastrophic cancellation <= 2 ULP FP64!
    let s = select_prime_count(135.0);
    let crt = WraparoundCrtPlan::new(&ODD_PRIMES_53[..s]);
    assert!(crt.guaranteed_fractional_bits() >= 117.5);
    for &v in &[(1i128 << 95) + 12345, -((1i128 << 78) + 98765), (1i128 << 120) - 7] {
        let res: Vec<i32> = crt.primes.iter().map(|&p| (v.rem_euclid(p as i128)) as i32).collect();
        let rec = crt.reconstruct_f64(&res);
        let expected = v as f64;
        let ulp_diff = (rec - expected).abs() / (expected.abs() * f64::EPSILON);
        assert!(ulp_diff <= 2.0, "v={v}, rec={rec}, expected={expected}, ulp={ulp_diff}");
    }

    // U4 Falsification: corrupting ONE residue MUST fail reconstruction!
    let v: i128 = (1i128 << 95) + 42;
    let mut corrupted: Vec<i32> = crt.primes.iter().map(|&p| (v.rem_euclid(p as i128)) as i32).collect();
    corrupted[0] = (corrupted[0] + 1) % (crt.primes[0] as i32);
    let bad = crt.reconstruct_f64(&corrupted);
    assert!((bad - (v as f64)).abs() > 1e20, "corrupted residue must be detected");
}

#[test]
fn gs1_ks_1lvl_and_2lvl_exact_over_all_53_primes() {
    // Check BC * IBC == I_4
    for i in 0..4 {
        for j in 0..4 {
            let dot: i32 = (0..4).map(|k| (BC[i][k] as i32) * (IBC[k][j] as i32)).sum();
            assert_eq!(dot, if i == j { 1 } else { 0 });
        }
    }
    assert_eq!(ks_inner_add_count(1), 12);
    assert_eq!(ks_inner_add_count(2), 132);

    // Deterministic 8x12 * 12x8 test across ALL 53 primes for both 1-level and 2-level KS.
    let (m, k, n) = (8usize, 12usize, 8usize);
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next_i32 = || -> i32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 33) as i32) - (1 << 30)
    };
    let raw_a: Vec<i32> = (0..m * k).map(|_| next_i32()).collect();
    let raw_b: Vec<i32> = (0..k * n).map(|_| next_i32()).collect();

    for &p in &ODD_PRIMES_53 {
        let barrett = CenteredBarrett::new(p);
        let a_mod: Vec<i8> = raw_a.iter().map(|&x| barrett.reduce_i64(x as i64)).collect();
        let b_mod: Vec<i8> = raw_b.iter().map(|&x| barrett.reduce_i64(x as i64)).collect();
        let ref_c = dense_gemm_mod_p(&a_mod, &b_mod, m, n, k, barrett);
        let ks1 = ks_gemm_mod_p(&a_mod, &b_mod, m, n, k, 1, barrett);
        let ks2 = ks_gemm_mod_p(&a_mod, &b_mod, m, n, k, 2, barrett);
        assert_eq!(ks1, ref_c, "KS-1lvl mismatch for p={p}");
        assert_eq!(ks2, ref_c, "KS-2lvl mismatch for p={p}");
    }
}
