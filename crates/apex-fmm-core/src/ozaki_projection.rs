// SPDX-License-Identifier: MIT
//! Exact IEEE-754 FP64 -> F_{p_i} projection (fused CoB + unfused) & 3-strip peeling (`M1`, `M5`, D7).

use crate::barrett_centered::CenteredBarrett;
use crate::ks_basis::apply_bc_4_i32;

#[inline(always)]
fn pow2_mod_p(mut exp: u32, p: u64) -> u64 {
    let mut res = 1u64;
    let mut base = 2u64 % p;
    while exp > 0 {
        if (exp & 1) == 1 { res = (res * base) % p; }
        base = (base * base) % p;
        exp >>= 1;
    }
    res
}

/// Exact projection of round(x * 2^scale_bits) into centered residue [-M_i, M_i] mod p_i.
#[inline(always)]
pub fn project_f64_scaled_mod_p(x: f64, scale_bits: i32, barrett: CenteredBarrett) -> i8 {
    if x == 0.0 || !x.is_finite() { return 0; }
    let bits = x.to_bits();
    let neg = (bits >> 63) != 0;
    let biased = ((bits >> 52) & 0x7ff) as i32;
    let (mant, exp) = if biased == 0 {
        (bits & ((1u64 << 52) - 1), -1022 - 52)
    } else {
        ((1u64 << 52) | (bits & ((1u64 << 52) - 1)), biased - 1023 - 52)
    };
    let shift = exp + scale_bits;
    let p64 = barrett.p as u64;
    let mag_mod = if shift >= 0 {
        ((mant % p64) * pow2_mod_p(shift as u32, p64)) % p64
    } else {
        let rsh = (-shift) as u32;
        if rsh >= 55 { 0 } else {
            let q = mant >> rsh;
            let rem = mant & ((1u64 << rsh) - 1);
            let half = 1u64 << (rsh - 1);
            let round_up = rem > half || (rem == half && (q & 1) == 1);
            (q + (round_up as u64)) % p64
        }
    };
    barrett.reduce_i64(if neg { -(mag_mod as i64) } else { mag_mod as i64 })
}

/// Fused single-pass FP64 -> F_{p_i} + BC Change-of-Basis (0 intermediate full-matrix buffer!).
pub fn project_fused_bc_quads_mod_p(
    src: &[f64], rows: usize, cols: usize, scale_bits: i32, barrett: CenteredBarrett,
) -> [Vec<i8>; 4] {
    let (hr, hc) = (rows / 2, cols / 2);
    let sz = hr * hc;
    let mut out = [vec![0i8; sz], vec![0i8; sz], vec![0i8; sz], vec![0i8; sz]];
    for i in 0..hr {
        for j in 0..hc {
            let r00 = project_f64_scaled_mod_p(src[i * cols + j], scale_bits, barrett) as i32;
            let r01 = project_f64_scaled_mod_p(src[i * cols + hc + j], scale_bits, barrett) as i32;
            let r10 = project_f64_scaled_mod_p(src[(hr + i) * cols + j], scale_bits, barrett) as i32;
            let r11 = project_f64_scaled_mod_p(src[(hr + i) * cols + hc + j], scale_bits, barrett) as i32;
            let bc = apply_bc_4_i32([r00, r01, r10, r11]);
            let idx = i * hc + j;
            for q in 0..4 { out[q][idx] = barrett.reduce_i32(bc[q]); }
        }
    }
    out
}

/// Estimate true intra-row dynamic-range bit spread in [0, 28] (`M4`, D2 fix).
/// Captures bulk precision loss caused by unstripped intra-row outliers after diagonal scaling.
pub fn estimate_bit_spread(data: &[f64], rows: usize, cols: usize) -> i32 {
    if data.is_empty() || rows == 0 || cols == 0 { return 0; }
    let row_step = (rows / 64).max(1);
    let mut worst_spread = 0.0f64;
    let mut row_vals: Vec<f64> = Vec::with_capacity(cols.min(256));
    for i in (0..rows).step_by(row_step) {
        row_vals.clear();
        let base = i * cols;
        let col_step = (cols / 256).max(1);
        for j in (0..cols).step_by(col_step) {
            let v = data[base + j].abs();
            if v > 0.0 && v.is_finite() { row_vals.push(v); }
        }
        if row_vals.len() < 4 { continue; }
        row_vals.sort_by(|a, b| a.total_cmp(b));
        let r_max = row_vals[row_vals.len() - 1];
        let r_med = row_vals[row_vals.len() / 2];
        if r_med > 0.0 && r_max > r_med {
            worst_spread = worst_spread.max((r_max / r_med).log2().ceil());
        }
    }
    worst_spread.clamp(0.0, 28.0) as i32
}

/// Compute the 3 exact peeled border strips of C = A * B outside core (cm, cn, ck).
pub fn compute_peeled_strips_f64(
    a: &[f64], b: &[f64], c: &mut [f64], m: usize, n: usize, k: usize, cm: usize, cn: usize, ck: usize,
) {
    if ck < k {
        for i in 0..cm {
            let c_row = &mut c[i * n..i * n + cn];
            for p in ck..k {
                let av = a[i * k + p];
                let b_row = &b[p * n..p * n + cn];
                for j in 0..cn { c_row[j] = av.mul_add(b_row[j], c_row[j]); }
            }
        }
    }
    if cn < n {
        for i in 0..cm {
            let a_row = &a[i * k..(i + 1) * k];
            let c_row = &mut c[i * n..(i + 1) * n];
            for p in 0..k {
                let av = a_row[p];
                let b_row = &b[p * n..(p + 1) * n];
                for j in cn..n { c_row[j] = av.mul_add(b_row[j], c_row[j]); }
            }
        }
    }
    if cm < m {
        for i in cm..m {
            let a_row = &a[i * k..(i + 1) * k];
            let c_row = &mut c[i * n..(i + 1) * n];
            for p in 0..k {
                let av = a_row[p];
                let b_row = &b[p * n..(p + 1) * n];
                for j in 0..n { c_row[j] = av.mul_add(b_row[j], c_row[j]); }
            }
        }
    }
}
