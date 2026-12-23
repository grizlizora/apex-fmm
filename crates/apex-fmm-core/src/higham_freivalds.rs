// SPDX-License-Identifier: MIT
//! Runtime O(n^2) Row-wise Higham Rademacher Freivalds Certificate.

#[inline]
fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

#[inline]
fn fill_rademacher_bitpacked(state: &mut u64, dst: &mut [f64]) {
    let mut i = 0usize;
    let n = dst.len();
    while i < n {
        let bits = next_u64(state);
        let chunk = (n - i).min(64);
        for b in 0..chunk {
            dst[i + b] = if ((bits >> b) & 1) == 0 { 1.0 } else { -1.0 };
        }
        i += chunk;
    }
}

#[inline]
pub fn higham_gamma(k: usize, unit_roundoff: f64) -> f64 {
    let ku = (k as f64) * unit_roundoff;
    ku / (1.0 - ku).max(0.1)
}

#[derive(Debug, Clone)]
pub struct FreivaldsReport {
    pub passed: bool,
    pub failed_rows: Vec<usize>,
    pub max_ratio: f64,
}

/// Run `trials` independent Rademacher Freivalds checks with extreme-scale row/matrix scaling (`#14`).
pub fn verify_rowwise_higham_freivalds(
    a: &[f64], b: &[f64], c: &[f64], m: usize, n: usize, k: usize,
    trials: usize, unit_roundoff: f64, seed: u64,
) -> FreivaldsReport {
    let b_max = b.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    let sb = if b_max > 1e150 { 1.0 / b_max } else { 1.0 };
    let mut a_scale = vec![1.0f64; m];
    for i in 0..m {
        let rm = a[i * k..(i + 1) * k].iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        if rm > 1e150 { a_scale[i] = 1.0 / rm; }
    }
    let mut b1 = vec![0.0f64; k];
    for p in 0..k {
        b1[p] = b[p * n..(p + 1) * n].iter().map(|v| (v * sb).abs()).sum();
    }
    let mut t = vec![0.0f64; m];
    for i in 0..m {
        let (row, sa) = (&a[i * k..(i + 1) * k], a_scale[i]);
        let mut s = 0.0f64;
        for p in 0..k { s = (row[p] * sa).abs().mul_add(b1[p], s); }
        t[i] = s;
    }

    // Higham backward-error bound for |fl(A*fl(B*r)) - fl(C*r)| accounts for both k- and n-term sums.
    let bound_scale = 2.0 * higham_gamma((k + n).max(1), unit_roundoff);
    let eps_sub = 1e-300f64;
    let mut rng = seed ^ 0xA5A5_5A5A_1234_5678;
    let mut failed_mask = vec![false; m];
    let mut max_ratio = 0.0f64;
    let (mut r, mut br) = (vec![0.0f64; n], vec![0.0f64; k]);

    for _ in 0..trials.max(1) {
        fill_rademacher_bitpacked(&mut rng, &mut r);
        for p in 0..k {
            let b_row = &b[p * n..(p + 1) * n];
            let mut acc = 0.0f64;
            for j in 0..n { acc = (b_row[j] * sb).mul_add(r[j], acc); }
            br[p] = acc;
        }
        for i in 0..m {
            let (a_row, c_row, sa) = (&a[i * k..(i + 1) * k], &c[i * n..(i + 1) * n], a_scale[i]);
            let mut abr = 0.0f64;
            for p in 0..k { abr = (a_row[p] * sa).mul_add(br[p], abr); }
            let mut cr = 0.0f64;
            for j in 0..n { cr = ((c_row[j] * sa) * sb).mul_add(r[j], cr); }
            let diff = (abr - cr).abs();
            let tol = bound_scale * t[i] + eps_sub;
            if !diff.is_finite() || diff > tol { failed_mask[i] = true; }
            let ratio = if tol > 0.0 { diff / tol } else { 0.0 };
            if ratio > max_ratio { max_ratio = ratio; }
        }
    }
    let failed_rows: Vec<usize> = failed_mask.into_iter().enumerate().filter_map(|(i, f)| f.then_some(i)).collect();
    FreivaldsReport { passed: failed_rows.is_empty(), failed_rows, max_ratio }
}

/// Surgically recompute ONLY the failed rows of C via overflow-safe scaled FP64 dense GEMM.
pub fn repair_failed_rows(a: &[f64], b: &[f64], c: &mut [f64], n: usize, k: usize, failed_rows: &[usize]) {
    let b_max = b.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    let sb = if b_max > 1e150 { 1.0 / b_max } else { 1.0 };
    for &i in failed_rows {
        let a_row = &a[i * k..(i + 1) * k];
        let rm = a_row.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        let sa = if rm > 1e150 { 1.0 / rm } else { 1.0 };
        let c_row = &mut c[i * n..(i + 1) * n];
        c_row.fill(0.0);
        for p in 0..k {
            let av = a_row[p] * sa;
            let b_row = &b[p * n..(p + 1) * n];
            for j in 0..n { c_row[j] = av.mul_add(b_row[j] * sb, c_row[j]); }
        }
        if sa != 1.0 || sb != 1.0 {
            let (inv_a, inv_b) = (1.0 / sa, 1.0 / sb);
            for v in c_row.iter_mut() { *v = (*v * inv_a) * inv_b; }
        }
    }
}
