// SPDX-License-Identifier: MIT
//! Universal `wgpu` (Vulkan/DX12/Metal/WebGPU) Governor-Gated f32 GEMM + Emulated f64 CRT (`<= 125L`).

pub mod context;
pub mod f64_crt;

use apex_fmm_core::contracts::HardwareProfile;
use apex_fmm_core::knee_governor::select_gpu_ks_levels;
pub use context::WgpuContext;
pub use f64_crt::wgpu_matmul_f64;

#[derive(Debug, Clone)]
pub struct WgpuTelemetry {
    pub adapter_name: String,
    pub backend_name: String,
    pub mode_used: String,
    pub ks_levels: usize,
    pub governor_recommended_levels: usize,
}

fn extract_quads(x: &[f32], rows: usize, cols: usize, stride: usize) -> [Vec<f32>; 4] {
    let (hr, hc) = (rows / 2, cols / 2);
    let mut qs = [vec![0.0; hr * hc], vec![0.0; hr * hc], vec![0.0; hr * hc], vec![0.0; hr * hc]];
    for r in 0..hr {
        for c in 0..hc {
            let idx = r * hc + c;
            let (q00, q01) = (x[r * stride + c], x[r * stride + hc + c]);
            let (q10, q11) = (x[(hr + r) * stride + c], x[(hr + r) * stride + hc + c]);
            let t = q11 - q10;
            qs[0][idx] = q00;
            qs[1][idx] = q01 + t;
            qs[2][idx] = t;
            qs[3][idx] = q01 + q11;
        }
    }
    qs
}

fn sub_vec(x: &[f32], y: &[f32]) -> Vec<f32> {
    x.iter().zip(y.iter()).map(|(&a, &b)| a - b).collect()
}

fn extract_sub(x: &[f32], r0: usize, r_len: usize, c0: usize, c_len: usize, stride: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(r_len * c_len);
    for r in r0..(r0 + r_len) {
        out.extend_from_slice(&x[r * stride + c0..r * stride + c0 + c_len]);
    }
    out
}

/// Execute Governor-gated f32 GEMM on universal `wgpu` GPU (Vulkan / DX12 / Metal / WebGPU).
pub fn wgpu_matmul_f32(
    a: &[f32], b: &[f32], m: usize, n: usize, k: usize, force_ks1: bool,
) -> Result<(Vec<f32>, WgpuTelemetry), String> {
    if m == 0 || n == 0 || k == 0 { return Err("matrix dimensions (m, n, k) must be > 0".to_string()); }
    let (mk, kn) = (m.checked_mul(k).ok_or("m*k overflow")?, k.checked_mul(n).ok_or("k*n overflow")?);
    if a.len() != mk || b.len() != kn { return Err("input slice length mismatch for (m, n, k)".to_string()); }
    if u32::try_from(m).is_err() || u32::try_from(n).is_err() || u32::try_from(k).is_err() {
        return Err("matrix dimensions exceed u32".to_string());
    }
    let ctx = WgpuContext::new_default()?;
    let hw = HardwareProfile::for_gpu_name(ctx.adapter_name());
    let gov_lvl = select_gpu_ks_levels(m, n, k, "fp32", &hw, false);

    let make_tel = |mode: &str, lvl: usize| WgpuTelemetry {
        adapter_name: ctx.adapter_name().to_string(),
        backend_name: ctx.backend_name().to_string(),
        mode_used: mode.to_string(),
        ks_levels: lvl,
        governor_recommended_levels: gov_lvl,
    };

    if m <= 32 || m.min(n).min(k) < 24 {
        return Ok((ctx.matmul_f32_raw(a, b, m, n, k)?, make_tel("wgpu_decode_dense", 0)));
    }
    if gov_lvl == 0 && !force_ks1 {
        return Ok((ctx.matmul_f32_raw(a, b, m, n, k)?, make_tel("wgpu_governor_dense_zero_regret", 0)));
    }
    if a.iter().chain(b.iter()).any(|v| !v.is_finite()) {
        return Ok((ctx.matmul_f32_raw(a, b, m, n, k)?, make_tel("wgpu_nonfinite_dense", 0)));
    }

    // Exact 1-level Karstadt-Schwartz (7 wgpu GEMMs on even core) + 3-strip dynamic peeling.
    let (cm, cn, ck) = (m & !1, n & !1, k & !1);
    let (hm, hn, hk) = (cm / 2, cn / 2, ck / 2);
    let at = extract_quads(a, cm, ck, k);
    let bt = extract_quads(b, ck, cn, n);
    let p0 = ctx.matmul_f32_raw(&at[3], &bt[3], hm, hn, hk)?;
    let p1 = ctx.matmul_f32_raw(&at[2], &bt[2], hm, hn, hk)?;
    let p2 = ctx.matmul_f32_raw(&at[1], &bt[1], hm, hn, hk)?;
    let p3 = ctx.matmul_f32_raw(&at[0], &bt[0], hm, hn, hk)?;
    let p4 = ctx.matmul_f32_raw(&sub_vec(&at[1], &at[2]), &sub_vec(&bt[3], &bt[1]), hm, hn, hk)?;
    let p5 = ctx.matmul_f32_raw(&sub_vec(&at[1], &at[0]), &sub_vec(&bt[1], &bt[2]), hm, hn, hk)?;
    let p6 = ctx.matmul_f32_raw(&sub_vec(&at[3], &at[1]), &sub_vec(&bt[1], &bt[0]), hm, hn, hk)?;

    let mut out = vec![0.0f32; m * n];
    for r in 0..hm {
        for c in 0..hn {
            let idx = r * hn + c;
            let (y0, y1, y2, y3) = (p3[idx] + p4[idx], p2[idx] + p4[idx] - p5[idx] + p6[idx], p1[idx] + p6[idx], p0[idx] - p5[idx]);
            let c1 = y1 - y2;
            out[r * n + c] = y0;
            out[r * n + hn + c] = c1;
            out[(hm + r) * n + c] = y3 - y1;
            out[(hm + r) * n + hn + c] = y3 - c1;
        }
    }
    if ck < k {
        let k_strip = ctx.matmul_f32_raw(&extract_sub(a, 0, cm, ck, k - ck, k), &extract_sub(b, ck, k - ck, 0, cn, n), cm, cn, k - ck)?;
        for r in 0..cm { for c in 0..cn { out[r * n + c] += k_strip[r * cn + c]; } }
    }
    if cn < n {
        let n_strip = ctx.matmul_f32_raw(&extract_sub(a, 0, cm, 0, k, k), &extract_sub(b, 0, k, cn, n - cn, n), cm, n - cn, k)?;
        for r in 0..cm { for c in 0..(n - cn) { out[r * n + cn + c] = n_strip[r * (n - cn) + c]; } }
    }
    if cm < m {
        let m_strip = ctx.matmul_f32_raw(&extract_sub(a, cm, m - cm, 0, k, k), b, m - cm, n, k)?;
        out[cm * n..].copy_from_slice(&m_strip);
    }
    Ok((out, make_tel("wgpu_ks1_peeled", 1)))
}
