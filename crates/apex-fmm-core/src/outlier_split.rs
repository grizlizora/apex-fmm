// SPDX-License-Identifier: MIT
//! Zero-Regret Auto-Gate Probe (`M4`): O(M) Quickselect, `tau_separable` & `FuelMeter` work-cap.

use crate::contracts::HardwareProfile;

/// Work-budget cap preventing sparse outlier accumulation from exceeding dense fallback cost.
#[derive(Debug, Clone, Copy)]
pub struct FuelMeter {
    pub max_sparse_frac: f64,
}

impl FuelMeter {
    pub const fn new(max_sparse_frac: f64) -> Self { Self { max_sparse_frac } }
    #[inline]
    pub fn allows(&self, sparse_frac: f64) -> bool { sparse_frac <= self.max_sparse_frac }
}

impl Default for FuelMeter {
    fn default() -> Self { Self { max_sparse_frac: 0.02 } }
}

/// Decision produced by the deterministic cache-line probe & Zero-Regret Auto-Gate.
#[derive(Debug, Clone, Copy)]
pub struct OutlierGateDecision {
    pub enabled: bool,
    pub tau: f64,
    pub q95: f64,
    pub q_tail: f64,
    pub alpha_est: f64,
    pub delta_s_est: f64,
    pub tau_sep: f64,
    pub recommended_extra_primes: usize,
}

/// Scale-invariant localized-vs-delocalized tail discriminator: `1 - L1 / (sqrt(n) * L2) in [0, 1]`.
/// Uses Blue scaling by `max(|x|)` so `x * x` never overflows or underflows across extreme exponents.
pub fn tau_separable(sample: &[f64]) -> f64 {
    if sample.is_empty() { return 0.0; }
    let rm = sample.iter().fold(0.0f64, |acc, &v| if v.is_finite() { acc.max(v.abs()) } else { acc });
    if rm <= 0.0 { return 0.0; }
    let (mut l1, mut l2_sq, mut cnt) = (0.0f64, 0.0f64, 0usize);
    for &v in sample {
        if !v.is_finite() { continue; }
        let u = v.abs() / rm;
        l1 += u;
        l2_sq = u.mul_add(u, l2_sq);
        cnt += 1;
    }
    if cnt == 0 || l2_sq <= 0.0 { return 0.0; }
    (1.0 - l1 / ((cnt as f64).sqrt() * l2_sq.sqrt())).clamp(0.0, 1.0)
}

fn disabled_gate(q95: f64, q_tail: f64, tau_sep: f64, extra_primes: usize) -> OutlierGateDecision {
    OutlierGateDecision {
        enabled: false, tau: f64::INFINITY, q95, q_tail, alpha_est: 0.0,
        delta_s_est: 0.0, tau_sep, recommended_extra_primes: extra_primes,
    }
}

/// Deterministic `O(M)` Quickselect probe estimating `Q_0.95`, `tau_separable`, and CRT savings.
pub fn probe_outlier_gate(
    data: &[f64], hw: &HardwareProfile, rho_fmm: f64, alpha_target: f64,
) -> OutlierGateDecision {
    if data.is_empty() { return disabled_gate(0.0, 0.0, 0.0, 0); }
    let n = data.len();
    let stride = if n <= 8192 { 1 } else { (n / 4096).max(1) };
    let mut sample: Vec<f64> = Vec::with_capacity((n / stride).min(8192));
    let mut idx = 0usize;
    while idx < n && sample.len() < 8192 {
        let v = data[idx].abs();
        if v.is_finite() { sample.push(v); }
        idx += stride;
    }
    if sample.len() < 16 { return disabled_gate(0.0, 0.0, 0.0, 0); }
    let m = sample.len();
    let t_sep = tau_separable(&sample);
    let q_max = sample.iter().copied().fold(0.0f64, f64::max);
    let q95_idx = ((m as f64) * 0.95).floor() as usize % m;
    let q95 = *sample.select_nth_unstable_by(q95_idx, |a, b| a.total_cmp(b)).1;
    let tail_idx = (((m as f64) * (1.0 - alpha_target)).floor() as usize).min(m - 2);
    let q_tail = *sample.select_nth_unstable_by(tail_idx, |a, b| a.total_cmp(b)).1;

    let detect_thresh = 8.0f64 * q95;
    let tau = (2.0f64 * q95).max(q_tail.min(4.0f64 * q95));
    if q95 <= 0.0 || tau <= 0.0 || q_max <= detect_thresh * 1.5 {
        return disabled_gate(q95, q_tail, t_sep, 0);
    }

    let fuel = FuelMeter::default();
    let out_cnt = sample.iter().filter(|&&v| v > tau).count();
    let alpha_est = (out_cnt as f64) / (m as f64);
    if out_cnt == 0 || !fuel.allows(alpha_est) || t_sep < 0.25 {
        return disabled_gate(q95, q_tail, t_sep, 2);
    }
    let delta_s_est = (q_max / tau.max(1e-300)).log2().max(0.0) / 7.7;
    let perf_ratio = (hw.peak_int8_tflops / hw.peak_sparse_tflops.max(1.0)).max(1.0);
    let threshold = (alpha_est / rho_fmm.max(0.1)) * perf_ratio;
    let enabled = delta_s_est > threshold;
    OutlierGateDecision {
        enabled, tau: if enabled { tau } else { f64::INFINITY },
        q95, q_tail, alpha_est, delta_s_est, tau_sep: t_sep,
        recommended_extra_primes: if enabled { 0 } else { 2 },
    }
}
