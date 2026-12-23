// SPDX-License-Identifier: MIT
// Batched 16x16 Shared-Memory Tiled i32 GEMM Shader for Emulated FP64 CRT (zero f64 ALU required).

struct Dims {
    m: u32,
    n: u32,
    k: u32,
    batch_s: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> a: array<i32>;
@group(0) @binding(2) var<storage, read> b: array<i32>;
@group(0) @binding(3) var<storage, read_write> c: array<i32>;

var<workgroup> tile_a: array<i32, 256>;
var<workgroup> tile_b: array<i32, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let batch = gid.z;
    let valid_b = batch < dims.batch_s;
    let row = gid.y;
    let col = gid.x;
    let lx = lid.x;
    let ly = lid.y;
    let a_base = batch * dims.m * dims.k;
    let b_base = batch * dims.k * dims.n;
    let c_base = batch * dims.m * dims.n;
    var acc: i32 = 0;
    let num_tiles = (dims.k + 15u) / 16u;

    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        let a_col = t * 16u + lx;
        if (valid_b && row < dims.m && a_col < dims.k) {
            tile_a[ly * 16u + lx] = a[a_base + row * dims.k + a_col];
        } else {
            tile_a[ly * 16u + lx] = 0;
        }
        let b_row = t * 16u + ly;
        if (valid_b && b_row < dims.k && col < dims.n) {
            tile_b[ly * 16u + lx] = b[b_base + b_row * dims.n + col];
        } else {
            tile_b[ly * 16u + lx] = 0;
        }
        workgroupBarrier();
        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            acc = acc + tile_a[ly * 16u + i] * tile_b[i * 16u + lx];
        }
        workgroupBarrier();
    }
    if (valid_b && row < dims.m && col < dims.n) {
        c[c_base + row * dims.n + col] = acc;
    }
}
