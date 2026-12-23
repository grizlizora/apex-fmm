// SPDX-License-Identifier: MIT
//! Modular 1-Level (7 mults) & 2-Level (49 mults) Karstadt-Schwartz over F_{p_i}
//! with Fused Change-of-Basis (BC / IBC), Zero-Branch Centered Barrett, odd-dim guard,
//! and chunked K-accumulation (`k_sub > 137_438` overflow guard, D7 fix).

use crate::barrett_centered::CenteredBarrett;
use crate::ks_basis::{apply_bc_4_i32, apply_ibc_4_i32};

const K_CHUNK_SAFE: usize = 65_536;

fn slice_quad_i8(src: &[i8], rows: usize, cols: usize, qr: usize, qc: usize) -> Vec<i8> {
    let (hr, hc) = (rows / 2, cols / 2);
    let mut out = vec![0i8; hr * hc];
    let (r0, c0) = (qr * hr, qc * hc);
    for i in 0..hr {
        let s = (r0 + i) * cols + c0;
        out[i * hc..(i + 1) * hc].copy_from_slice(&src[s..s + hc]);
    }
    out
}

/// Apply forward BC mod p to 4 equal-sized quadrants (unfused fallback path).
pub fn forward_bc_quads_mod(q: &[Vec<i8>; 4], barrett: CenteredBarrett) -> [Vec<i8>; 4] {
    let n = q[0].len();
    let mut out = [vec![0i8; n], vec![0i8; n], vec![0i8; n], vec![0i8; n]];
    for i in 0..n {
        let res = apply_bc_4_i32([q[0][i] as i32, q[1][i] as i32, q[2][i] as i32, q[3][i] as i32]);
        for k in 0..4 {
            out[k][i] = barrett.reduce_i32(res[k]);
        }
    }
    out
}

/// Apply inverse IBC mod p to 4 output quadrants and reassemble into (2*hr x 2*hc).
pub fn inverse_ibc_assemble_mod(
    q: &[Vec<i32>; 4], hr: usize, hc: usize, barrett: CenteredBarrett,
) -> Vec<i32> {
    let cols = hc * 2;
    let mut c = vec![0i32; hr * 2 * cols];
    for i in 0..hr {
        for j in 0..hc {
            let idx = i * hc + j;
            let raw = apply_ibc_4_i32([q[0][idx], q[1][idx], q[2][idx], q[3][idx]]);
            c[i * cols + j] = barrett.reduce_i64(raw[0] as i64) as i32;
            c[i * cols + hc + j] = barrett.reduce_i64(raw[1] as i64) as i32;
            c[(hr + i) * cols + j] = barrett.reduce_i64(raw[2] as i64) as i32;
            c[(hr + i) * cols + hc + j] = barrett.reduce_i64(raw[3] as i64) as i32;
        }
    }
    c
}

/// Base dense INT8xINT8 -> INT32 GEMM reduced modulo p with K-chunking (zero i32 overflow!).
pub fn dense_gemm_mod_p(
    a: &[i8], b: &[i8], m: usize, n: usize, k: usize, barrett: CenteredBarrett,
) -> Vec<i32> {
    let mut c = vec![0i32; m * n];
    for k0 in (0..k).step_by(K_CHUNK_SAFE) {
        let k1 = (k0 + K_CHUNK_SAFE).min(k);
        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            let c_row = &mut c[i * n..(i + 1) * n];
            for p in k0..k1 {
                let av = a_row[p] as i32;
                if av == 0 { continue; }
                let b_row = &b[p * n..(p + 1) * n];
                for j in 0..n { c_row[j] += av * (b_row[j] as i32); }
            }
            for v in c_row.iter_mut() {
                *v = barrett.reduce_i64(*v as i64) as i32;
            }
        }
    }
    c
}

fn sub_mod_i8(x: &[i8], y: &[i8], barrett: CenteredBarrett) -> Vec<i8> {
    x.iter().zip(y.iter()).map(|(&a, &b)| barrett.reduce_i32((a as i32) - (b as i32))).collect()
}

/// Execute KS over pre-transformed BC quadrants `at`, `bt` (zero extra HBM pass when CoB fused!).
pub fn ks_gemm_from_bc_quads_mod_p(
    at: &[Vec<i8>; 4], bt: &[Vec<i8>; 4], hm: usize, hn: usize, hk: usize,
    levels: usize, barrett: CenteredBarrett,
) -> Vec<i32> {
    if levels == 0 {
        return vec![0i32; hm * hn * 4];
    }
    let (u4, u5, u6) = (sub_mod_i8(&at[1], &at[2], barrett), sub_mod_i8(&at[1], &at[0], barrett), sub_mod_i8(&at[3], &at[1], barrett));
    let (v4, v5, v6) = (sub_mod_i8(&bt[3], &bt[1], barrett), sub_mod_i8(&bt[1], &bt[2], barrett), sub_mod_i8(&bt[1], &bt[0], barrett));
    let u_s: [&[i8]; 7] = [&at[3], &at[2], &at[1], &at[0], &u4, &u5, &u6];
    let v_s: [&[i8]; 7] = [&bt[3], &bt[2], &bt[1], &bt[0], &v4, &v5, &v6];
    let prod: Vec<Vec<i32>> = (0..7)
        .map(|r| ks_gemm_mod_p(u_s[r], v_s[r], hm, hn, hk, levels - 1, barrett))
        .collect();
    let sz = hm * hn;
    let mut ct = [vec![0i32; sz], vec![0i32; sz], vec![0i32; sz], vec![0i32; sz]];
    for i in 0..sz {
        ct[0][i] = prod[3][i] + prod[4][i];
        ct[1][i] = prod[2][i] + prod[4][i] - prod[5][i] + prod[6][i];
        ct[2][i] = prod[1][i] + prod[6][i];
        ct[3][i] = prod[0][i] - prod[5][i];
    }
    inverse_ibc_assemble_mod(&ct, hm, hn, barrett)
}

/// Recursive 1-level or 2-level Karstadt-Schwartz GEMM over F_{p_i}.
/// Safely falls back to dense_gemm_mod_p if any dimension is odd (zero silent truncation!).
pub fn ks_gemm_mod_p(
    a: &[i8], b: &[i8], m: usize, n: usize, k: usize, levels: usize, barrett: CenteredBarrett,
) -> Vec<i32> {
    if levels == 0 || m < 2 || n < 2 || k < 2 || (m & 1) != 0 || (n & 1) != 0 || (k & 1) != 0 {
        return dense_gemm_mod_p(a, b, m, n, k, barrett);
    }
    let qa = [
        slice_quad_i8(a, m, k, 0, 0), slice_quad_i8(a, m, k, 0, 1),
        slice_quad_i8(a, m, k, 1, 0), slice_quad_i8(a, m, k, 1, 1),
    ];
    let qb = [
        slice_quad_i8(b, k, n, 0, 0), slice_quad_i8(b, k, n, 0, 1),
        slice_quad_i8(b, k, n, 1, 0), slice_quad_i8(b, k, n, 1, 1),
    ];
    let at = forward_bc_quads_mod(&qa, barrett);
    let bt = forward_bc_quads_mod(&qb, barrett);
    ks_gemm_from_bc_quads_mod_p(&at, &bt, m / 2, n / 2, k / 2, levels, barrett)
}
