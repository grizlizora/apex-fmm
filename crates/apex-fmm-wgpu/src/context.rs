// SPDX-License-Identifier: MIT
//! Cached `wgpu` Device, Queue & 16x16 Tiled f32 Compute Pipeline (`W2`, `<= 125L`).

use std::sync::{mpsc, OnceLock};

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DimsUniform { m: u32, n: u32, k: u32, _pad: u32 }

/// Persistent cross-vendor `wgpu` compute context (Vulkan / DX12 / Metal / WebGPU).
pub struct WgpuContext {
    device: wgpu::Device, queue: wgpu::Queue, pipeline: wgpu::ComputePipeline,
    pipeline_i32: wgpu::ComputePipeline, adapter_name: String, backend_name: String,
}

static DEFAULT_CTX: OnceLock<Result<WgpuContext, String>> = OnceLock::new();

impl WgpuContext {
    /// Return process-wide cached `wgpu` context initialized against the highest-performance adapter.
    pub fn new_default() -> Result<&'static Self, String> {
        DEFAULT_CTX
            .get_or_init(Self::init_uncached)
            .as_ref()
            .map_err(|e| e.clone())
    }

    fn init_uncached() -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| "no wgpu GPU adapter found".to_string())?;
        let info = adapter.get_info();
        let desc = wgpu::DeviceDescriptor { required_limits: adapter.limits(), ..Default::default() };
        let (device, queue) = pollster::block_on(adapter.request_device(&desc, None))
            .map_err(|e| format!("wgpu request_device failed: {e}"))?;
        let make_pipe = |label: &'static str, src: &'static str| {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(src.into()) });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label), layout: None, module: &shader, entry_point: Some("main"),
                compilation_options: Default::default(), cache: None,
            })
        };
        let pipeline = make_pipe("apex_tiled_matmul_f32", include_str!("../shaders/tiled_matmul_f32.wgsl"));
        let pipeline_i32 = make_pipe("apex_tiled_matmul_i32_mod", include_str!("../shaders/tiled_matmul_i32_mod.wgsl"));
        Ok(Self { device, queue, pipeline, pipeline_i32, adapter_name: info.name, backend_name: format!("{:?}", info.backend) })
    }
    pub fn adapter_name(&self) -> &str { &self.adapter_name }
    pub fn backend_name(&self) -> &str { &self.backend_name }
    pub(crate) fn device(&self) -> &wgpu::Device { &self.device }
    pub(crate) fn queue(&self) -> &wgpu::Queue { &self.queue }
    pub(crate) fn pipeline_i32(&self) -> &wgpu::ComputePipeline { &self.pipeline_i32 }

    /// Execute one 16x16 shared-memory tiled f32 GEMM on the active `wgpu` GPU adapter.
    pub fn matmul_f32_raw(&self, a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Result<Vec<f32>, String> {
        if m == 0 || n == 0 || k == 0 { return Err("matrix dimensions (m, n, k) must be > 0".to_string()); }
        let (mk, kn, mn) = (
            m.checked_mul(k).ok_or("m*k overflow")?,
            k.checked_mul(n).ok_or("k*n overflow")?,
            m.checked_mul(n).ok_or("m*n overflow")?,
        );
        if a.len() != mk || b.len() != kn { return Err("input slice length mismatch for (m, n, k)".to_string()); }
        let (m32, n32, k32) = (
            u32::try_from(m).map_err(|_| "m exceeds u32")?,
            u32::try_from(n).map_err(|_| "n exceeds u32")?,
            u32::try_from(k).map_err(|_| "k exceeds u32")?,
        );
        let lim = self.device.limits();
        let max_buf = lim.max_storage_buffer_binding_size as u64;
        let (a_b, b_b, out_bytes) = ((mk as u64) * 4, (kn as u64) * 4, (mn as u64) * 4);
        if a_b > max_buf || b_b > max_buf || out_bytes > max_buf {
            return Err(format!("buffer exceeds wgpu max_storage_buffer_binding_size ({max_buf})"));
        }
        let (wg_x, wg_y) = (n32.div_ceil(16), m32.div_ceil(16));
        if wg_x > lim.max_compute_workgroups_per_dimension || wg_y > lim.max_compute_workgroups_per_dimension {
            return Err("dispatch exceeds wgpu max_compute_workgroups_per_dimension".to_string());
        }
        let dims = DimsUniform { m: m32, n: n32, k: k32, _pad: 0 };
        let u_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("dims"), contents: bytemuck::bytes_of(&dims), usage: wgpu::BufferUsages::UNIFORM,
        });
        let a_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("a"), contents: bytemuck::cast_slice(a), usage: wgpu::BufferUsages::STORAGE,
        });
        let b_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("b"), contents: bytemuck::cast_slice(b), usage: wgpu::BufferUsages::STORAGE,
        });
        let c_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("c"), size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
        });
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"), size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let bgl = self.pipeline.get_bind_group_layout(0);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg"), layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: a_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: c_buf.as_entire_binding() },
            ],
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("enc") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("gemm"), timestamp_writes: None });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        enc.copy_buffer_to_buffer(&c_buf, 0, &staging, 0, out_bytes);
        self.queue.submit(Some(enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| { let _ = tx.send(res); });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().map_err(|e| format!("wgpu map recv: {e}"))?.map_err(|e| format!("wgpu map: {e:?}"))?;
        let mapped = slice.get_mapped_range();
        let out: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        staging.unmap();
        Ok(out)
    }
}
