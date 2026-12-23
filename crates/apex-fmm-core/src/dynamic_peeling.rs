// SPDX-License-Identifier: MIT
//! Zero-Waste 3-Strip Dynamic Peeling + S_3 Orientation Selector (`M5`, D7 fix).
//! Wires exact per-axis threshold theta_d* into PEEL vs PAD over 2^3 = 8 combinations
//! and enforces HARD NO-GO decode fallback for skinny decode M <= 32 regardless of ks_levels.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisStrategy { Exact, Peel, Pad }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum S3Orientation { Identity, TransposeOut, CyclicA }

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeelingPlan {
    pub decode_fallback: bool,
    pub block_align: usize,
    pub core_m: usize,
    pub core_n: usize,
    pub core_k: usize,
    pub strategy_m: AxisStrategy,
    pub strategy_n: AxisStrategy,
    pub strategy_k: AxisStrategy,
    pub orientation: S3Orientation,
    pub waste_ratio: f64,
}

/// Exact per-axis threshold theta_d* = (rho_S - lambda_d / b_d) / gamma_d(r_d*) (`M5`).
/// When remainder fraction r_d / align > theta_d*, PAD is cheaper than PEEL; else PEEL wins.
pub fn axis_pad_threshold(rho_s: f64, lambda_d: f64, b_d: f64, gamma_d: f64) -> f64 {
    ((rho_s - lambda_d / b_d.max(1.0)) / gamma_d.max(1e-6)).clamp(0.0, 1.0)
}

/// Aspect-ratio S_3 harmonic-mean orientation selector aligning (m:k:n) || (M:K:N).
pub fn select_s3_orientation(m: usize, k: usize, n: usize) -> S3Orientation {
    let score = |a: usize, b: usize, c: usize| -> f64 {
        let hm = 3.0 / (1.0 / (a.max(1) as f64) + 1.0 / (b.max(1) as f64) + 1.0 / (c.max(1) as f64));
        hm / ((a as f64) / (c.max(1) as f64)).max((c as f64) / (a.max(1) as f64))
    };
    let s_id = score(m, k, n);
    let s_tr = score(n, k, m);
    let s_cy = score(k, m, n);
    if s_tr > s_id && s_tr >= s_cy && n > m {
        S3Orientation::TransposeOut
    } else if s_cy > s_id && k > m && k > n {
        S3Orientation::CyclicA
    } else {
        S3Orientation::Identity
    }
}

fn exact_plan(m: usize, n: usize, k: usize, decode_fallback: bool) -> PeelingPlan {
    PeelingPlan {
        decode_fallback,
        block_align: 1,
        core_m: m, core_n: n, core_k: k,
        strategy_m: AxisStrategy::Exact,
        strategy_n: AxisStrategy::Exact,
        strategy_k: AxisStrategy::Exact,
        orientation: select_s3_orientation(m, k, n),
        waste_ratio: 0.0,
    }
}

/// Plan optimal 3-strip Dynamic Peeling vs Padding over 2^3 = 8 combinations using theta_d*.
pub fn plan_dynamic_peeling(
    m: usize, n: usize, k: usize, ks_levels: usize, enable_peeling: bool,
) -> PeelingPlan {
    // HARD NO-GO (`M5`): skinny LLM decode (M <= 32, N,K >= 64) falls back regardless of ks_levels.
    if m <= 32 && n >= 64 && k >= 64 {
        return exact_plan(m, n, k, true);
    }
    let align = 1usize << ks_levels;
    if align <= 1 {
        return exact_plan(m, n, k, false);
    }
    let rho_s = (7.0f64 / 8.0f64).powi(ks_levels as i32);
    let dims = [m, n, k];
    let base_flops = (m as f64) * (n as f64) * (k as f64);
    let mut best_cost = f64::INFINITY;
    let mut best_strats = [AxisStrategy::Exact; 3];
    let mut best_core = [m, n, k];

    for mask in 0u8..8u8 {
        let mut strats = [AxisStrategy::Exact; 3];
        let mut core = [0usize; 3];
        let mut valid = true;
        let mut theta_penalty = 0.0f64;
        for d in 0..3 {
            let rem = dims[d] % align;
            if rem == 0 {
                core[d] = dims[d];
            } else if !enable_peeling || ((mask >> d) & 1) == 1 {
                strats[d] = AxisStrategy::Pad;
                core[d] = dims[d] + (align - rem);
            } else if dims[d] >= align {
                strats[d] = AxisStrategy::Peel;
                core[d] = dims[d] - rem;
                // Wire analytical theta_d* threshold to penalize peeling near-full blocks cleanly.
                let theta = axis_pad_threshold(rho_s, 1.0, dims[d] as f64, 1.0);
                let frac = (rem as f64) / (align as f64);
                if frac > theta {
                    theta_penalty += (frac - theta) * (1.0 - rho_s);
                }
            } else {
                valid = false;
                break;
            }
        }
        if !valid { continue; }
        let core_vol = (core[0] as f64) * (core[1] as f64) * (core[2] as f64);
        let overlap = (core[0].min(m) as f64) * (core[1].min(n) as f64) * (core[2].min(k) as f64);
        let peeled_vol = (base_flops - overlap).max(0.0);
        let cost = rho_s * core_vol + peeled_vol * (1.0 + theta_penalty);
        if cost < best_cost {
            best_cost = cost;
            best_strats = strats;
            best_core = core;
        }
    }
    let pad_vol = (best_core[0].max(m) as f64) * (best_core[1].max(n) as f64) * (best_core[2].max(k) as f64);
    PeelingPlan {
        decode_fallback: false,
        block_align: align,
        core_m: best_core[0], core_n: best_core[1], core_k: best_core[2],
        strategy_m: best_strats[0], strategy_n: best_strats[1], strategy_k: best_strats[2],
        orientation: select_s3_orientation(m, k, n),
        waste_ratio: ((pad_vol - base_flops) / base_flops.max(1.0)).max(0.0),
    }
}
