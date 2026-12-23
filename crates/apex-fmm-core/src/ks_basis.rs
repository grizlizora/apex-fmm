// SPDX-License-Identifier: MIT
//! Verified Karstadt-Schwartz 2x2:7 alternative-basis bilinear scheme (`M1`, `ks_mats.mat`).
//! 1-level: 7 mults, 12 inner adds (3 in U, 3 in V, 6 in W^T), ||u_r||_1 <= 2.
//! 2-level: 49 mults, 132 inner adds, ||u_r||_1 <= 4 (|S_r| <= 500 < 2048 -> FP16 exact!).

/// Row-major 2x2 quadrant indices: [00, 01, 10, 11].
pub const BC: [[i8; 4]; 4] = [
    [1, 0, 0, 0],
    [0, 1, -1, 1],
    [0, 0, -1, 1],
    [0, 1, 0, 1],
];

/// Exact unimodular inverse BC^{-1} (det = -1, exact over Z and F_p).
pub const IBC: [[i8; 4]; 4] = [
    [1, 0, 0, 0],
    [0, 1, -1, 0],
    [0, -1, 0, 1],
    [0, -1, 1, 1],
];

/// Karstadt-Schwartz U_tilde (7x4): 4 singletons + 3 two-term rows (3 adds, ||u_r||_1 <= 2).
pub const KS_U: [[i8; 4]; 7] = [
    [0, 0, 0, 1],
    [0, 0, 1, 0],
    [0, 1, 0, 0],
    [1, 0, 0, 0],
    [0, 1, -1, 0],
    [-1, 1, 0, 0],
    [0, -1, 0, 1],
];

/// Karstadt-Schwartz V_tilde (7x4): 4 singletons + 3 two-term rows (3 adds, ||v_r||_1 <= 2).
pub const KS_V: [[i8; 4]; 7] = [
    [0, 0, 0, 1],
    [0, 0, 1, 0],
    [0, 1, 0, 0],
    [1, 0, 0, 0],
    [0, -1, 0, 1],
    [0, 1, -1, 0],
    [-1, 1, 0, 0],
];

/// Karstadt-Schwartz W_tilde (7x4, used transposed as 4x7: 6 adds).
pub const KS_W: [[i8; 4]; 7] = [
    [0, 0, 0, 1],
    [0, 0, 1, 0],
    [0, 1, 0, 0],
    [1, 0, 0, 0],
    [1, 1, 0, 0],
    [0, -1, 0, -1],
    [0, 1, 1, 0],
];

/// Apply minimal CSE forward Change-of-Basis BC to 4 scalars (3 adds).
#[inline(always)]
pub fn apply_bc_4_i32(x: [i32; 4]) -> [i32; 4] {
    let t = x[3] - x[2];
    [x[0], x[1] + t, t, x[1] + x[3]]
}

/// Apply minimal CSE inverse Change-of-Basis IBC to 4 scalars (3 adds).
#[inline(always)]
pub fn apply_ibc_4_i32(y: [i32; 4]) -> [i32; 4] {
    let c1 = y[1] - y[2];
    [y[0], c1, y[3] - y[1], y[3] - c1]
}

/// Apply forward BC to 4 f64 scalars (for Hybrid II-B exact BF16/FP16 1-level KS).
#[inline(always)]
pub fn apply_bc_4_f64(x: [f64; 4]) -> [f64; 4] {
    let t = x[3] - x[2];
    [x[0], x[1] + t, t, x[1] + x[3]]
}

/// Apply inverse IBC to 4 f64 scalars.
#[inline(always)]
pub fn apply_ibc_4_f64(y: [f64; 4]) -> [f64; 4] {
    let c1 = y[1] - y[2];
    [y[0], c1, y[3] - y[1], y[3] - c1]
}

/// Apply KS_U (3 adds) to 4 basis-transformed quadrants -> 7 linear combinations.
#[inline(always)]
pub fn ks_encode_u_i32(a: [i32; 4]) -> [i32; 7] {
    [a[3], a[2], a[1], a[0], a[1] - a[2], a[1] - a[0], a[3] - a[1]]
}

/// Apply KS_V (3 adds) to 4 basis-transformed quadrants -> 7 linear combinations.
#[inline(always)]
pub fn ks_encode_v_i32(b: [i32; 4]) -> [i32; 7] {
    [b[3], b[2], b[1], b[0], b[3] - b[1], b[1] - b[2], b[1] - b[0]]
}

/// Apply KS_W^T (6 adds) to 7 products -> 4 basis-transformed output quadrants.
#[inline(always)]
pub fn ks_decode_w_i32(m: [i32; 7]) -> [i32; 4] {
    [
        m[3] + m[4],
        m[2] + m[4] - m[5] + m[6],
        m[1] + m[6],
        m[0] - m[5],
    ]
}

/// Exact inner addition counts (3+3+6=12 at 1-level, 132 at 2-level).
pub const fn ks_inner_add_count(levels: usize) -> usize {
    match levels {
        0 => 0,
        1 => 12,
        2 => 132,
        _ => 132,
    }
}
