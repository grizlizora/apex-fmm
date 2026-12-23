// SPDX-License-Identifier: MIT
//! Protocol 1: C ABI / BLAS drop-in (`libapex_fmm_core.dylib/.so/.dll`, `K6`, D5 hardened).
//! Fully supports RowMajor/ColMajor, NoTrans/Trans, and arbitrary lda/ldb/ldc strides.

use std::slice;
use crate::contracts::{AblationConfig, HardwareProfile, Layout, MatrixContract};
use crate::ks_hybrid_iib::matmul_hybrid_iib_ks1;
use crate::ozaki_ks_wrap::matmul_ozaki_ks_wrap;

pub const APEX_OK: i32 = 0;
pub const APEX_ERR_NULL: i32 = -1;
pub const APEX_ERR_SHAPE: i32 = -2;
pub const APEX_ERR_COMPUTE: i32 = -3;

const CBLAS_ROW_MAJOR: i32 = 101;
const CBLAS_COL_MAJOR: i32 = 102;
const CBLAS_NO_TRANS: i32 = 111;
const CBLAS_TRANS: i32 = 112;

/// Unpack a strided/transposed CBLAS matrix into a contiguous row-major (rows x cols) Vec<f64>.
unsafe fn unpack_cblas(
    ptr: *const f64, order: i32, trans: i32, rows: usize, cols: usize, ld: i32,
) -> Result<Vec<f64>, i32> {
    let row_major = match order {
        CBLAS_ROW_MAJOR => true,
        CBLAS_COL_MAJOR => false,
        _ => return Err(APEX_ERR_SHAPE),
    };
    let transposed = match trans {
        CBLAS_NO_TRANS => false,
        CBLAS_TRANS => true,
        _ => return Err(APEX_ERR_SHAPE),
    };
    let (stored_rows, stored_cols) = if transposed { (cols, rows) } else { (rows, cols) };
    let min_ld = if row_major { stored_cols } else { stored_rows };
    if ld < min_ld as i32 {
        return Err(APEX_ERR_SHAPE);
    }
    let ldu = ld as usize;
    // F4 FIX: Exact minimal CBLAS memory span (never over-reads past last element!).
    let total = if row_major {
        (stored_rows - 1) * ldu + stored_cols
    } else {
        (stored_cols - 1) * ldu + stored_rows
    };
    let raw = slice::from_raw_parts(ptr, total);
    let mut out = vec![0.0f64; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            let (sr, sc) = if transposed { (j, i) } else { (i, j) };
            let src_idx = if row_major { sr * ldu + sc } else { sc * ldu + sr };
            out[i * cols + j] = raw[src_idx];
        }
    }
    Ok(out)
}

/// Drop-in Row-Major FP64 GEMM: C = alpha * (A * B) + beta * C via Ozaki-KS-Wrap.
///
/// # Safety
/// Pointers `a`, `b`, `c` must be valid, non-overlapping, and cover m*k, k*n, m*n f64s.
#[no_mangle]
pub unsafe extern "C" fn apex_dgemm(
    m: i32, n: i32, k: i32, alpha: f64, a: *const f64, b: *const f64, beta: f64, c: *mut f64,
) -> i32 {
    if a.is_null() || b.is_null() || c.is_null() { return APEX_ERR_NULL; }
    if m <= 0 || n <= 0 || k <= 0 { return APEX_ERR_SHAPE; }
    apex_cblas_dgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS, m, n, k, alpha, a, k, b, n, beta, c, n)
}

/// Drop-in Row-Major FP32/Half-host GEMM via Hybrid II-B Exact 1-Level KS-Strassen.
///
/// # Safety
/// Pointers `a`, `b`, `c` must be valid for m*k, k*n, m*n f32 elements respectively.
#[no_mangle]
pub unsafe extern "C" fn apex_hgemm(
    m: i32, n: i32, k: i32, alpha: f32, a: *const f32, b: *const f32, beta: f32, c: *mut f32,
) -> i32 {
    if a.is_null() || b.is_null() || c.is_null() { return APEX_ERR_NULL; }
    if m <= 0 || n <= 0 || k <= 0 { return APEX_ERR_SHAPE; }
    let (mu, nu, ku) = (m as usize, n as usize, k as usize);
    let a_f64: Vec<f64> = slice::from_raw_parts(a, mu * ku).iter().map(|&v| v as f64).collect();
    let b_f64: Vec<f64> = slice::from_raw_parts(b, ku * nu).iter().map(|&v| v as f64).collect();
    let c_slice = slice::from_raw_parts_mut(c, mu * nu);
    let contract = MatrixContract {
        m: mu, n: nu, k: ku,
        layout_a: Layout::RowMajor, layout_b: Layout::RowMajor, layout_c: Layout::RowMajor,
    };
    let Ok((res, _)) = matmul_hybrid_iib_ks1(&a_f64, &b_f64, &contract, &AblationConfig::default()) else {
        return APEX_ERR_COMPUTE;
    };
    for i in 0..(mu * nu) {
        c_slice[i] = alpha * (res[i] as f32) + if beta == 0.0 { 0.0 } else { beta * c_slice[i] };
    }
    APEX_OK
}

/// Standard CBLAS-compatible `cblas_dgemm` with full order, trans_a/trans_b, and lda/ldb/ldc support.
///
/// # Safety
/// Standard CBLAS pointer & leading-dimension preconditions apply.
#[no_mangle]
pub unsafe extern "C" fn apex_cblas_dgemm(
    order: i32, trans_a: i32, trans_b: i32,
    m: i32, n: i32, k: i32, alpha: f64,
    a: *const f64, lda: i32, b: *const f64, ldb: i32, beta: f64, c: *mut f64, ldc: i32,
) -> i32 {
    if a.is_null() || b.is_null() || c.is_null() { return APEX_ERR_NULL; }
    if m <= 0 || n <= 0 || k <= 0 { return APEX_ERR_SHAPE; }
    let (mu, nu, ku) = (m as usize, n as usize, k as usize);
    let row_major = match order { CBLAS_ROW_MAJOR => true, CBLAS_COL_MAJOR => false, _ => return APEX_ERR_SHAPE };
    let min_ldc = if row_major { nu } else { mu };
    if ldc < min_ldc as i32 { return APEX_ERR_SHAPE; }

    let a_buf = match unpack_cblas(a, order, trans_a, mu, ku, lda) { Ok(v) => v, Err(e) => return e };
    let b_buf = match unpack_cblas(b, order, trans_b, ku, nu, ldb) { Ok(v) => v, Err(e) => return e };
    let contract = MatrixContract {
        m: mu, n: nu, k: ku,
        layout_a: Layout::RowMajor, layout_b: Layout::RowMajor, layout_c: Layout::RowMajor,
    };
    let Ok((res, _)) = matmul_ozaki_ks_wrap(&a_buf, &b_buf, &contract, &HardwareProfile::cpu_local(), &AblationConfig::default()) else {
        return APEX_ERR_COMPUTE;
    };
    let ldcu = ldc as usize;
    let c_len = if row_major { (mu - 1) * ldcu + nu } else { (nu - 1) * ldcu + mu };
    let c_raw = slice::from_raw_parts_mut(c, c_len);
    for i in 0..mu {
        for j in 0..nu {
            let dst = if row_major { i * ldcu + j } else { j * ldcu + i };
            let prev = if beta == 0.0 { 0.0 } else { beta * c_raw[dst] };
            c_raw[dst] = alpha * res[i * nu + j] + prev;
        }
    }
    APEX_OK
}
