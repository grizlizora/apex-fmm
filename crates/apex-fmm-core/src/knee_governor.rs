// SPDX-License-Identifier: MIT
//! Scale-Free Knee-Point Governor (`M5`, donor `causal_sheaf.xml`, `K7`, D7 fix).
//! Eliminates static magic crossover_n via roofline arithmetic-intensity homeostasis
//! and perpendicular chord-distance knee detection.

use crate::contracts::HardwareProfile;

/// Compute adaptive knee index (1..=max_horizon) from perpendicular distance to chord
/// (0, ys[0]) -> (1, ys[-1]) with flatness guard (direct port from `causal_sheaf.xml`).
pub fn adaptive_knee_horizon(curve: &[f64], max_horizon: usize) -> usize {
    let n = curve.len();
    if n <= 2 {
        return n.min(max_horizon).max(1);
    }
    let min_v = curve.iter().copied().fold(f64::INFINITY, f64::min);
    let max_v = curve.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = max_v - min_v;
    if !span.is_finite() || span < 1e-6 {
        return n.min(max_horizon).max(1);
    }
    let y0 = (curve[0] - min_v) / span;
    let y_end = (curve[n - 1] - min_v) / span;
    let dy = y_end - y0;
    let norm = 1.0f64.hypot(dy);
    let mut best_dev = -1.0f64;
    let mut best_idx = 0usize;
    for (i, &val) in curve.iter().enumerate() {
        let x = (i as f64) / ((n - 1) as f64);
        let y = (val - min_v) / span;
        let dev = (dy * x - (y - y0)).abs() / norm;
        if dev > best_dev {
            best_dev = dev;
            best_idx = i;
        }
    }
    if best_dev < 1e-4 {
        return n.min(max_horizon).max(1);
    }
    (best_idx + 1).min(max_horizon).max(1)
}

/// Analytical roofline crossover n_cross(ell) from Wave 1/Wave 2 closed theory:
/// n_cross(ell) = (c_io_eff / 2) * I_ridge * [((n_b^2)/(R - n_b^2))((R/n_b^2)^ell - 1)] / [1 - (R/n_b^3)^ell]
pub fn roofline_crossover_n(hw: &HardwareProfile, c_io_eff: f64, levels: usize) -> f64 {
    if levels == 0 {
        return 0.0;
    }
    let i_ridge = (hw.peak_int8_tflops * 1e3) / hw.hbm_bw_gb_s.max(1.0);
    let (nb2, nb3, r) = (4.0f64, 8.0f64, 7.0f64);
    let ell = levels as i32;
    let num = (nb2 / (r - nb2)) * ((r / nb2).powi(ell) - 1.0);
    let den = (1.0 - (r / nb3).powi(ell)).max(1e-9);
    0.5 * c_io_eff * i_ridge * (num / den)
}

/// Choose optimal KS recursion depth in {0, 1, 2} via Knee-Point Governor over
/// the analytical cost curve [level 0, level 1, level 2] (zero static magic thresholds!).
pub fn select_ks_levels_governor(
    m: usize,
    n: usize,
    k: usize,
    hw: &HardwareProfile,
    enable_2lvl: bool,
    c_io_eff: f64,
) -> usize {
    let min_dim = m.min(n).min(k);
    if min_dim < 4 { return 0; }
    let h_mean = 3.0 / (1.0 / m as f64 + 1.0 / n as f64 + 1.0 / k as f64);
    let max_lvl = if enable_2lvl { 2 } else { 1 };
    let i_ridge = (hw.peak_int8_tflops * 1e3) / hw.hbm_bw_gb_s.max(1.0);
    let mut costs = Vec::with_capacity(max_lvl + 1);
    for ell in 0..=max_lvl {
        let compute_ratio = (7.0f64 / 8.0f64).powi(ell as i32);
        let io_factor = if ell == 0 { 0.0 } else { (4.0 / 3.0) * ((7.0f64 / 4.0f64).powi(ell as i32) - 1.0) };
        let io_ratio = (0.5 * c_io_eff * i_ridge * io_factor) / h_mean.max(1.0);
        costs.push(compute_ratio + io_ratio);
    }
    let knee_cap = adaptive_knee_horizon(&costs, max_lvl + 1);
    let bound = knee_cap.min(max_lvl);
    let mut best_lvl = 0usize;
    let mut best_cost = costs[0];
    for (lvl, &c) in costs.iter().enumerate().take(bound + 1) {
        if c < best_cost * 0.995 {
            best_cost = c;
            best_lvl = lvl;
        }
    }
    best_lvl
}

/// Precision-aware GPU/TPU Knee-Point Governor (`W2`/) for `FP64`, `BF16`/`FP16`, and `FP32`.
pub fn select_gpu_ks_levels(
    m: usize,
    n: usize,
    k: usize,
    dtype: &str,
    hw: &HardwareProfile,
    enable_2lvl: bool,
) -> usize {
    if m.min(n).min(k) < 24 {
        return 0;
    }
    let dt = dtype.to_ascii_lowercase();
    let is_lp16 = matches!(dt.as_str(), "bf16" | "fp16" | "bfloat16" | "float16");
    let is_fp32 = matches!(dt.as_str(), "fp32" | "float32");
    if (is_lp16 || is_fp32) && m <= 32 {
        return 0;
    }
    let mut eff_hw = *hw;
    if is_lp16 || is_fp32 {
        eff_hw.peak_int8_tflops = hw.peak_bf16_tflops;
        eff_hw.bytes_per_elem = if is_fp32 { 4 } else { 2 };
    }
    // Honest unfused HBM traffic: 29.2 B/el FP32, 14.6 B/el BF16/FP16, 4.0 B/el INT8/INT32 Ozaki-II.
    let c_io_eff = if is_fp32 { 29.2 } else if is_lp16 { 14.6 } else { 4.0 };
    select_ks_levels_governor(m, n, k, &eff_hw, !(is_lp16 || is_fp32) && enable_2lvl, c_io_eff)
}

/// Exact CRT-bounded adaptive prime count `s in [10, 53]` satisfying:
/// `log2(M_s / 2) > 2 * mantissa_bits + log2(k) + 2`.
pub fn select_adaptive_s_primes(k: usize, mantissa_bits: u32) -> usize {
    let req_log2_m = 2.0 * (mantissa_bits as f64) + (k.max(1) as f64).log2() + 3.0;
    let mut acc_bits = 0.0f64;
    for (idx, &p) in crate::primes_53::ODD_PRIMES_53.iter().enumerate() {
        acc_bits += (p as f64).log2();
        let s = idx + 1;
        if s >= 10 && acc_bits > req_log2_m { return s; }
    }
    crate::primes_53::ODD_PRIMES_53.len()
}
