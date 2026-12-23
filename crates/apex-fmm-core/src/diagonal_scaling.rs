// SPDX-License-Identifier: MIT
//! External Diagonal Power-of-2 Scaling (`M4`).
//! A = D_R * A_tilde, B = B_tilde * D_C with D_{R,ii} = 2^{e_i}, D_{C,jj} = 2^{e_j}.
//! Zero rounding error (pure exponent shift); preserves global FMM+CRT compatibility.

/// Extract exact power-of-2 exponent e = floor(log2(max_abs)) so scaled entries lie in [-2, 2).
#[inline]
fn power_of_two_exp(max_abs: f64) -> i32 {
    if !max_abs.is_finite() || max_abs == 0.0 {
        return 0;
    }
    let bits = max_abs.to_bits();
    let biased_exp = ((bits >> 52) & 0x7ff) as i32;
    if biased_exp == 0 {
        let norm_bits = (max_abs * (64.0f64).exp2()).to_bits();
        (((norm_bits >> 52) & 0x7ff) as i32) - 1023 - 64
    } else {
        biased_exp - 1023
    }
}

/// Exact ldexp(x, exp) = x * 2^exp via exact power-of-2 multiplication without precision loss.
#[inline(always)]
pub fn scale_pow2(x: f64, exp: i32) -> f64 {
    if x == 0.0 || exp == 0 {
        return x;
    }
    if exp > 1020 || exp < -1020 {
        let half = exp / 2;
        (x * (half as f64).exp2()) * ((exp - half) as f64).exp2()
    } else {
        x * (exp as f64).exp2()
    }
}

/// Row/column power-of-2 scaling factors for external diagonal scaling.
#[derive(Debug, Clone)]
pub struct DiagonalScale {
    pub row_exp_a: Vec<i32>,
    pub col_exp_b: Vec<i32>,
}

/// Compute exact power-of-2 row exponents for A (m x k) and col exponents for B (k x n).
pub fn apply_external_diagonal_scaling(
    a: &[f64],
    b: &[f64],
    m: usize,
    n: usize,
    k: usize,
) -> (Vec<f64>, Vec<f64>, DiagonalScale) {
    let mut row_exp_a = vec![0i32; m];
    let mut a_tilde = vec![0.0f64; m * k];
    for i in 0..m {
        let row = &a[i * k..(i + 1) * k];
        let max_v = row.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        let e = power_of_two_exp(max_v);
        row_exp_a[i] = e;
        let out_row = &mut a_tilde[i * k..(i + 1) * k];
        for p in 0..k {
            out_row[p] = scale_pow2(row[p], -e);
        }
    }
    let mut col_max = vec![0.0f64; n];
    for p in 0..k {
        let row_b = &b[p * n..(p + 1) * n];
        for j in 0..n {
            col_max[j] = col_max[j].max(row_b[j].abs());
        }
    }
    let col_exp_b: Vec<i32> = col_max.into_iter().map(power_of_two_exp).collect();
    let mut b_tilde = vec![0.0f64; k * n];
    for p in 0..k {
        let src = &b[p * n..(p + 1) * n];
        let dst = &mut b_tilde[p * n..(p + 1) * n];
        for j in 0..n {
            dst[j] = scale_pow2(src[j], -col_exp_b[j]);
        }
    }
    (a_tilde, b_tilde, DiagonalScale { row_exp_a, col_exp_b })
}

/// Restore C = D_R * C_tilde * D_C in epilogue via exact exponent addition.
pub fn unscale_output_inplace(c: &mut [f64], m: usize, n: usize, scale: &DiagonalScale) {
    for i in 0..m {
        let er = scale.row_exp_a[i];
        let row = &mut c[i * n..(i + 1) * n];
        for j in 0..n {
            row[j] = scale_pow2(row[j], er + scale.col_exp_b[j]);
        }
    }
}
