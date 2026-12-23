// SPDX-License-Identifier: MIT
// 16x16 Shared-Memory Tiled f32 GEMM Compute Shader (`W2`, Vulkan/DX12/Metal/WebGPU, <= 65L).

struct Dims {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> c: array<f32>;

var<workgroup> tile_a: array<f32, 256>;
var<workgroup> tile_b: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = gid.y;
    let col = gid.x;
    let lx = lid.x;
    let ly = lid.y;
    var acc: f32 = 0.0;
    let num_tiles = (dims.k + 15u) / 16u;

    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let a_col = t * 16u + lx;
        if (row < dims.m && a_col < dims.k) {
            tile_a[ly * 16u + lx] = a[row * dims.k + a_col];
        } else {
            tile_a[ly * 16u + lx] = 0.0;
        }
        let b_row = t * 16u + ly;
        if (b_row < dims.k && col < dims.n) {
            tile_b[ly * 16u + lx] = b[b_row * dims.n + col];
        } else {
            tile_b[ly * 16u + lx] = 0.0;
        }
        workgroupBarrier();
        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            acc = fma(tile_a[ly * 16u + i], tile_b[i * 16u + lx], acc);
        }
        workgroupBarrier();
    }
    if (row < dims.m && col < dims.n) {
        c[row * dims.n + col] = acc;
    }
}
