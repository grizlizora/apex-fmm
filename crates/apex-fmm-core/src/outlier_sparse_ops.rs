// SPDX-License-Identifier: MIT
//! Single-Pass Soft-Clamping CSR Extraction & Exact Sparse-Dense Channel Accumulation (`M4`).

/// Compressed Sparse Row (CSR) representation of stripped outlier matrix A_out or B_out.
#[derive(Debug, Clone, Default)]
pub struct SparseOutliers {
    pub rows: usize,
    pub cols: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<usize>,
    pub values: Vec<f64>,
}

impl SparseOutliers {
    pub fn empty(rows: usize, cols: usize) -> Self {
        Self { rows, cols, row_ptr: vec![0; rows + 1], col_idx: vec![], values: vec![] }
    }

    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }
}

/// Single-pass soft-clamping split: X_smooth = clip(X, -tau, tau), X_out = X - X_smooth.
pub fn split_soft_clamp(data: &[f64], rows: usize, cols: usize, tau: f64) -> (Vec<f64>, SparseOutliers) {
    if !tau.is_finite() || tau < 0.0 {
        return (data.to_vec(), SparseOutliers::empty(rows, cols));
    }
    let mut smooth = vec![0.0f64; data.len()];
    let mut row_ptr = Vec::with_capacity(rows + 1);
    let mut col_idx = Vec::new();
    let mut values = Vec::new();
    row_ptr.push(0);
    for i in 0..rows {
        let base = i * cols;
        for j in 0..cols {
            let v = data[base + j];
            let s = v.clamp(-tau, tau);
            smooth[base + j] = s;
            let diff = v - s;
            if diff != 0.0 {
                col_idx.push(j);
                values.push(diff);
            }
        }
        row_ptr.push(values.len());
    }
    (smooth, SparseOutliers { rows, cols, row_ptr, col_idx, values })
}

/// Accumulate 2 exact sparse-dense channels: C += A_out * B + A_smooth * B_out.
pub fn accumulate_outlier_channels(
    c: &mut [f64],
    a_out: &SparseOutliers,
    b_full: &[f64],
    a_smooth: &[f64],
    b_out: &SparseOutliers,
    m: usize,
    n: usize,
    k: usize,
) {
    if a_out.nnz() > 0 {
        for i in 0..m {
            let c_row = &mut c[i * n..(i + 1) * n];
            for idx in a_out.row_ptr[i]..a_out.row_ptr[i + 1] {
                let p = a_out.col_idx[idx];
                let av = a_out.values[idx];
                let b_row = &b_full[p * n..(p + 1) * n];
                for j in 0..n {
                    c_row[j] = av.mul_add(b_row[j], c_row[j]);
                }
            }
        }
    }
    if b_out.nnz() > 0 {
        for p in 0..k {
            let start = b_out.row_ptr[p];
            let end = b_out.row_ptr[p + 1];
            if start == end {
                continue;
            }
            for i in 0..m {
                let av = a_smooth[i * k + p];
                if av == 0.0 {
                    continue;
                }
                let c_row = &mut c[i * n..(i + 1) * n];
                for idx in start..end {
                    let j = b_out.col_idx[idx];
                    c_row[j] = av.mul_add(b_out.values[idx], c_row[j]);
                }
            }
        }
    }
}
