// SPDX-License-Identifier: MIT
//! Universal Zero-`f64`-ALU `wgpu` Emulated `FP64` CRT GEMM (u32x2 bit-split + batched i32 WGSL).

use std::sync::mpsc;

use apex_fmm_core::barrett_centered::CenteredBarrett;
use apex_fmm_core::diagonal_scaling::scale_pow2;
use apex_fmm_core::primes_53::{log2_modulus_product, ODD_PRIMES_53};
use apex_fmm_core::wraparound_i128_crt::WraparoundCrtPlan;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::{WgpuContext, WgpuTelemetry};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BatchDims { m: u32, n: u32, k: u32, batch_s: u32 }

/// Branch-minimal `u32x2` IEEE-754 `f64` bit-splitter (`(lo, hi_mag)` with sign bit cleared).
#[inline]
pub fn split_f64_u32x2(x: f64) -> (u32, u32) {
    let b = x.to_bits(); (b as u32, ((b >> 32) as u32) & 0x7FFF_FFFF)
}
#[inline]
fn is_nonfinite_u32x2(x: f64) -> bool { split_f64_u32x2(x).1 >= 0x7FF0_0000 }

fn dense_f64_ieee(a: &[f64], b: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    for r in 0..m { for p in 0..k { let av = a[r * k + p]; for col in 0..n { c[r * n + col] += av * b[p * n + col]; } } }
    c
}

fn blue_shifts(data: &[f64], outer: usize, inner: usize, row_major: bool, half_log2_m: f64) -> (Vec<i32>, Vec<bool>) {
    let (mut sigmas, mut zeros) = (vec![0i32; outer], vec![false; outer]);
    for o in 0..outer {
        let mut rm = 0.0f64;
        for i in 0..inner {
            let v = if row_major { data[o * inner + i] } else { data[i * outer + o] }.abs();
            if v > rm { rm = v; }
        }
        if rm == 0.0 { zeros[o] = true; continue; }
        let mut usq = 0.0f64;
        for i in 0..inner {
            let u = (if row_major { data[o * inner + i] } else { data[i * outer + o] }) / rm;
            usq = u.mul_add(u, usq);
        }
        let log2_l2 = rm.log2() + 0.5 * usq.max(1.0).log2();
        let sig_inf = 52 - (rm.log2().floor() as i32);
        let sig_l2 = (half_log2_m - log2_l2).floor() as i32;
        sigmas[o] = sig_l2.min(sig_inf);
    }
    (sigmas, zeros)
}

fn dispatch_i32_batched(ctx: &WgpuContext, a: &[i32], b: &[i32], m: usize, n: usize, k: usize, batch_s: usize) -> Result<Vec<i32>, String> {
    let (m32, n32, k32, s32) = (u32::try_from(m).map_err(|_| "m>u32")?, u32::try_from(n).map_err(|_| "n>u32")?, u32::try_from(k).map_err(|_| "k>u32")?, u32::try_from(batch_s).map_err(|_| "s>u32")?);
    let dev = ctx.device();
    let lim = dev.limits();
    let max_b = lim.max_storage_buffer_binding_size as u64;
    let (ab, bb, cb) = ((a.len() as u64) * 4, (b.len() as u64) * 4, ((batch_s * m * n) as u64) * 4);
    if ab > max_b || bb > max_b || cb > max_b { return Err(format!("wgpu f64 CRT buffer exceeds limit ({max_b})")); }
    let (wg_x, wg_y, max_wg) = (n32.div_ceil(16), m32.div_ceil(16), lim.max_compute_workgroups_per_dimension);
    if wg_x > max_wg || wg_y > max_wg || s32 > max_wg { return Err("wgpu f64 CRT exceeds workgroup limit".into()); }
    let dims = BatchDims { m: m32, n: n32, k: k32, batch_s: s32 };
    let u_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("d"), contents: bytemuck::bytes_of(&dims), usage: wgpu::BufferUsages::UNIFORM });
    let a_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("a"), contents: bytemuck::cast_slice(a), usage: wgpu::BufferUsages::STORAGE });
    let b_buf = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("b"), contents: bytemuck::cast_slice(b), usage: wgpu::BufferUsages::STORAGE });
    let c_buf = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("c"), size: cb, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    let stg = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("s"), size: cb, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let pipe = ctx.pipeline_i32();
    let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg"), layout: &pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: a_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b_buf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 3, resource: c_buf.as_entire_binding() },
        ],
    });
    let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("enc") });
    { let mut p = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("crt"), timestamp_writes: None }); p.set_pipeline(pipe); p.set_bind_group(0, &bg, &[]); p.dispatch_workgroups(wg_x, wg_y, s32); }
    enc.copy_buffer_to_buffer(&c_buf, 0, &stg, 0, cb);
    ctx.queue().submit(Some(enc.finish()));
    let slice = stg.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| { let _ = tx.send(res); });
    dev.poll(wgpu::Maintain::Wait);
    rx.recv().map_err(|e| format!("wgpu map recv: {e}"))?.map_err(|e| format!("wgpu map: {e:?}"))?;
    let out: Vec<i32> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
    stg.unmap();
    Ok(out)
}

/// Exact emulated `FP64` GEMM on universal `wgpu` via `u32x2` bit-split + batched `i32` CRT shader.
pub fn wgpu_matmul_f64(
    a: &[f64], b: &[f64], m: usize, n: usize, k: usize, s_primes: Option<usize>,
) -> Result<(Vec<f64>, WgpuTelemetry), String> {
    if m == 0 || n == 0 || k == 0 { return Err("matrix dimensions (m, n, k) must be > 0".into()); }
    let (mk, kn, mn) = (m.checked_mul(k).ok_or("m*k overflow")?, k.checked_mul(n).ok_or("k*n overflow")?, m.checked_mul(n).ok_or("m*n overflow")?);
    if a.len() != mk || b.len() != kn { return Err("input slice length mismatch for (m, n, k)".into()); }
    let ctx = WgpuContext::new_default()?;
    let make_tel = |mode: &str| WgpuTelemetry {
        adapter_name: ctx.adapter_name().to_string(), backend_name: ctx.backend_name().to_string(),
        mode_used: mode.to_string(), ks_levels: 0, governor_recommended_levels: 0,
    };
    if a.iter().chain(b.iter()).any(|&v| is_nonfinite_u32x2(v)) {
        return Ok((dense_f64_ieee(a, b, m, n, k), make_tel("wgpu_f64_nonfinite_fallback")));
    }
    let s = s_primes.unwrap_or(if k <= 8192 { 15 } else { 16 }).clamp(10, 24);
    let primes = &ODD_PRIMES_53[..s];
    let half_log2_m = 0.5 * (log2_modulus_product(primes) - 1.0) - 0.05;
    let (sig_a, zero_a) = blue_shifts(a, m, k, true, half_log2_m);
    let (sig_b, zero_b) = blue_shifts(b, n, k, false, half_log2_m);
    let a_int: Vec<i64> = (0..mk).map(|idx| { let r = idx / k; if zero_a[r] { 0 } else { scale_pow2(a[idx], sig_a[r]).round() as i64 } }).collect();
    let b_int: Vec<i64> = (0..kn).map(|idx| { let c = idx % n; if zero_b[c] { 0 } else { scale_pow2(b[idx], sig_b[c]).round() as i64 } }).collect();
    let (mut a_mod, mut b_mod) = (Vec::with_capacity(s * mk), Vec::with_capacity(s * kn));
    for &p in primes {
        let bar = CenteredBarrett::new(p);
        a_mod.extend(a_int.iter().map(|&v| bar.reduce_i64(v) as i32));
        b_mod.extend(b_int.iter().map(|&v| bar.reduce_i64(v) as i32));
    }
    let c_batched = dispatch_i32_batched(ctx, &a_mod, &b_mod, m, n, k, s)?;
    let crt = WraparoundCrtPlan::new(primes);
    let (mut out, mut res) = (vec![0.0f64; mn], vec![0i32; s]);
    for r in 0..m {
        for c in 0..n {
            if zero_a[r] || zero_b[c] { continue; }
            for pi in 0..s { res[pi] = c_batched[pi * mn + r * n + c]; }
            out[r * n + c] = scale_pow2(crt.reconstruct_f64(&res), -(sig_a[r] + sig_b[c]));
        }
    }
    Ok((out, make_tel("wgpu_f64_crt_i32")))
}
