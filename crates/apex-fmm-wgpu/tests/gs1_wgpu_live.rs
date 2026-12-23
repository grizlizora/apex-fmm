// SPDX-License-Identifier: MIT
//! Live `wgpu` (Metal / Vulkan / DX12) Integration Tests (`W3`, `<= 120L`).
//! Skips gracefully ONLY if no GPU adapter exists on headless CI.

use apex_fmm_wgpu::{wgpu_matmul_f32, wgpu_matmul_f64, WgpuContext};

fn det_matrix(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..rows * cols)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f64) / ((1u64 << 31) as f64);
            (u * 2.0 - 1.0) as f32
        })
        .collect()
}

fn cpu_ref_f64(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    for r in 0..m {
        for kk in 0..k {
            let av = a[r * k + kk] as f64;
            for col in 0..n {
                c[r * n + col] += av * (b[kk * n + col] as f64);
            }
        }
    }
    c
}

fn rel_fro_err(got: &[f32], ref_c: &[f64]) -> f64 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (&g, &r) in got.iter().zip(ref_c.iter()) {
        let d = (g as f64) - r;
        num += d * d;
        den += r * r;
    }
    num.sqrt() / den.sqrt().max(1e-30)
}

#[test]
fn gs1_wgpu_live_metal_vulkan_dx12_all_paths() {
    let Ok(ctx) = WgpuContext::new_default() else {
        eprintln!("SKIP gs1_wgpu_live: no GPU adapter available on this host");
        return;
    };
    assert!(!ctx.adapter_name().is_empty(), "adapter_name must be non-empty");
    assert!(!ctx.backend_name().is_empty(), "backend_name must be non-empty");

    // 1. Square 64x64 (Governor zero-regret dense)
    let (a64, b64) = (det_matrix(64, 64, 11), det_matrix(64, 64, 17));
    let (c64, t64) = wgpu_matmul_f32(&a64, &b64, 64, 64, 64, false).expect("64x64 failed");
    assert_eq!(t64.mode_used, "wgpu_governor_dense_zero_regret");
    assert!(rel_fro_err(&c64, &cpu_ref_f64(&a64, &b64, 64, 64, 64)) < 1e-5);

    // 2. Non-multiple 77x93 @ 93x61 (exercises WGSL 16x16 tile boundary guards!)
    let (anm, bnm) = (det_matrix(77, 93, 23), det_matrix(93, 61, 29));
    let (cnm, tnm) = wgpu_matmul_f32(&anm, &bnm, 77, 61, 93, false).expect("77x93x61 failed");
    assert_eq!(tnm.mode_used, "wgpu_governor_dense_zero_regret");
    assert!(rel_fro_err(&cnm, &cpu_ref_f64(&anm, &bnm, 77, 61, 93)) < 1e-5);

    // 3. Skinny decode 16x64 @ 64x64
    let (ad, bd) = (det_matrix(16, 64, 31), det_matrix(64, 64, 37));
    let (cd, td) = wgpu_matmul_f32(&ad, &bd, 16, 64, 64, false).expect("decode failed");
    assert_eq!(td.mode_used, "wgpu_decode_dense");
    assert!(rel_fro_err(&cd, &cpu_ref_f64(&ad, &bd, 16, 64, 64)) < 1e-5);

    // 4. Forced KS-1 + 3-strip peeling on odd (67, 73) @ (73, 71)
    let (ao, bo) = (det_matrix(67, 73, 41), det_matrix(73, 71, 43));
    let (co, to) = wgpu_matmul_f32(&ao, &bo, 67, 71, 73, true).expect("odd KS-1 failed");
    assert_eq!(to.mode_used, "wgpu_ks1_peeled");
    assert_eq!(to.ks_levels, 1);
    assert!(rel_fro_err(&co, &cpu_ref_f64(&ao, &bo, 67, 71, 73)) < 1e-5);
}

fn rel_err_f64(got: &[f64], ref_c: &[f64]) -> f64 {
    let sc = ref_c.iter().fold(0.0f64, |acc, &v| acc.max(v.abs())).max(1e-300);
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (&g, &r) in got.iter().zip(ref_c.iter()) {
        let (d, rs) = ((g - r) / sc, r / sc);
        num += d * d; den += rs * rs;
    }
    num.sqrt() / den.sqrt().max(1e-30)
}

fn dense_f64_ref(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    for r in 0..m { for p in 0..k { for col in 0..n { c[r * n + col] += a[r * k + p] * b[p * n + col]; } } }
    c
}

#[test]
fn gs1_wgpu_live_f64_crt_metal_vulkan_dx12() {
    if WgpuContext::new_default().is_err() { return; }
    // 1. Square 64x64 exact FP64 via zero-f64-ALU batched i32 CRT shader
    let a64: Vec<f64> = det_matrix(64, 64, 51).into_iter().map(|v| v as f64).collect();
    let b64: Vec<f64> = det_matrix(64, 64, 53).into_iter().map(|v| v as f64).collect();
    let (c64, t64) = wgpu_matmul_f64(&a64, &b64, 64, 64, 64, None).expect("wgpu f64 64x64 failed");
    assert_eq!(t64.mode_used, "wgpu_f64_crt_i32");
    assert!(rel_err_f64(&c64, &dense_f64_ref(&a64, &b64, 64, 64, 64)) < 1e-14);

    // 2. Odd non-multiple 37x41 @ 41x29
    let ao: Vec<f64> = det_matrix(37, 41, 59).into_iter().map(|v| v as f64).collect();
    let bo: Vec<f64> = det_matrix(41, 29, 61).into_iter().map(|v| v as f64).collect();
    let (co, _) = wgpu_matmul_f64(&ao, &bo, 37, 29, 41, None).expect("wgpu f64 odd failed");
    assert!(rel_err_f64(&co, &dense_f64_ref(&ao, &bo, 37, 29, 41)) < 1e-14);

    // 3. Extreme scale 1e200 @ 1e-200 & 1e-200 @ 1e100
    let a_hi: Vec<f64> = det_matrix(16, 16, 67).into_iter().map(|v| (v as f64) * 1e200).collect();
    let b_lo: Vec<f64> = det_matrix(16, 16, 71).into_iter().map(|v| (v as f64) * 1e-200).collect();
    let (ce, _) = wgpu_matmul_f64(&a_hi, &b_lo, 16, 16, 16, None).expect("wgpu f64 extreme failed");
    assert!(rel_err_f64(&ce, &dense_f64_ref(&a_hi, &b_lo, 16, 16, 16)) < 1e-14);

    // 4. NaN propagation bypass
    let mut a_nan = vec![1.0f64; 16 * 16];
    a_nan[0] = f64::NAN;
    let b_one = vec![1.0f64; 16 * 16];
    let (cn, tn) = wgpu_matmul_f64(&a_nan, &b_one, 16, 16, 16, None).expect("wgpu f64 nan failed");
    assert_eq!(tn.mode_used, "wgpu_f64_nonfinite_fallback");
    assert!(cn[0].is_nan() && cn[16].is_finite());
}
