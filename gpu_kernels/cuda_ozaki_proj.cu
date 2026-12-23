// SPDX-License-Identifier: MIT
// W1/W2 (`K1 <= 135L`): Shared-table packed proj_A + 32x32 padded SMEM transpose proj_B + inline outlier split.
#include "apex_gpu_compat.h"
#include <math.h>

__device__ __forceinline__ int8_t barrett_u54_srem(bool neg, uint32_t lo, uint32_t hi, uint32_t p, uint32_t mu, uint32_t p24) {
    uint32_t rlo = lo - __umulhi(lo, mu) * p; rlo -= (rlo >= p) ? p : 0u;
    uint32_t rhi = hi - __umulhi(hi, mu) * p; rhi -= (rhi >= p) ? p : 0u;
    uint32_t comb = rhi * p24 + rlo;
    uint32_t rem = comb - __umulhi(comb, mu) * p; rem -= (rem >= p) ? p : 0u;
    int32_t hp = (int32_t)(p >> 1), srem = neg ? -(int32_t)rem : (int32_t)rem;
    srem -= (srem > hp) ? (int32_t)p : 0;
    return (int8_t)(srem + ((srem < -hp) ? (int32_t)p : 0));
}

__device__ __forceinline__ void emit_warp_outlier_f64(
    bool valid, double diff, int64_t lin_idx, double* out_val, int64_t* out_idx, int32_t* gnnz, int max_out
) {
    bool is_out = valid && (diff != 0.0);
    apex_mask_t mask = apex_ballot(is_out);
    if (mask == (apex_mask_t)0) return;
    int lane = (threadIdx.y * blockDim.x + threadIdx.x) & (APEX_WARP_SIZE - 1);
    int base = (lane == 0) ? atomicAdd(gnnz, apex_popc(mask)) : 0;
    base = apex_shfl(base, 0);
    if (is_out) {
        int pos = base + apex_popc(mask & (((apex_mask_t)1 << lane) - (apex_mask_t)1));
        if (pos < max_out) { out_idx[pos] = lin_idx; out_val[pos] = diff; }
    }
}

__global__ void cuda_proj_a_packed_i8(
    const double* __restrict__ src, const int32_t* __restrict__ shifts, const double* __restrict__ tau_ptr,
    const int32_t* __restrict__ primes, const uint32_t* __restrict__ mu32, const uint32_t* __restrict__ pow2_24,
    int8_t* __restrict__ dst, double* __restrict__ out_val, int64_t* __restrict__ out_idx, int32_t* __restrict__ gnnz,
    int rows, int cols, int batch_s, int p_offset, int max_out, int emit_outliers
) {
    __shared__ uint32_t sp[32], smu[32], sp24[32];
    int bs = (batch_s > 32) ? 32 : batch_s;
    if (threadIdx.x < bs) {
        sp[threadIdx.x] = (uint32_t)primes[p_offset + threadIdx.x]; smu[threadIdx.x] = mu32[p_offset + threadIdx.x]; sp24[threadIdx.x] = pow2_24[p_offset + threadIdx.x];
    }
    __syncthreads();
    int64_t total4 = ((int64_t)rows * (int64_t)cols) >> 2, idx4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = (idx4 < total4);
    double tau = *tau_ptr, v[4] = {0.0, 0.0, 0.0, 0.0};
    bool neg[4]; uint32_t lo[4], hi[4];
    int32_t sig = 0; int64_t base_lin = idx4 << 2;
    if (valid) {
        int64_t r = base_lin / cols;
        sig = __ldg(&shifts[r]);
        const double2* s2 = reinterpret_cast<const double2*>(src);
        double2 d0 = __ldg(&s2[2 * idx4]), d1 = __ldg(&s2[2 * idx4 + 1]);
        v[0] = d0.x; v[1] = d0.y; v[2] = d1.x; v[3] = d1.y;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        bool fin = isfinite(v[j]);
        double s = fin ? fmax(-tau, fmin(tau, v[j])) : 0.0;
        if (emit_outliers) emit_warp_outlier_f64(valid && fin, v[j] - s, base_lin + j, out_val, out_idx, gnnz, max_out);
        int64_t iv = valid ? (fin ? llrint(ldexp(s, sig)) : 1LL) : 0LL;
        neg[j] = iv < 0;
        uint64_t mag = neg[j] ? ((uint64_t)(-(iv + 1)) + 1ULL) : (uint64_t)iv;
        lo[j] = (uint32_t)(mag & 0xFFFFFFu); hi[j] = (uint32_t)(mag >> 24);
    }
    if (!valid) return;
    size_t plane = (size_t)rows * (size_t)cols;
    for (int i = 0; i < bs; ++i) {
        uint32_t p = sp[i], mu = smu[i], p24 = sp24[i];
        uint32_t w = (uint32_t)(uint8_t)barrett_u54_srem(neg[0], lo[0], hi[0], p, mu, p24)
            | ((uint32_t)(uint8_t)barrett_u54_srem(neg[1], lo[1], hi[1], p, mu, p24) << 8)
            | ((uint32_t)(uint8_t)barrett_u54_srem(neg[2], lo[2], hi[2], p, mu, p24) << 16)
            | ((uint32_t)(uint8_t)barrett_u54_srem(neg[3], lo[3], hi[3], p, mu, p24) << 24);
        reinterpret_cast<uint32_t*>(dst + (size_t)(p_offset + i) * plane)[idx4] = w;
    }
}

__global__ void cuda_proj_b_smem_transpose_i8(
    const double* __restrict__ src, const int32_t* __restrict__ shifts, const double* __restrict__ tau_ptr,
    const int32_t* __restrict__ primes, const uint32_t* __restrict__ mu32, const uint32_t* __restrict__ pow2_24,
    int8_t* __restrict__ dst, double* __restrict__ out_val, int64_t* __restrict__ out_idx, int32_t* __restrict__ gnnz,
    int rows, int cols, int batch_s, int p_offset, int max_out, int emit_outliers
) {
    __shared__ uint32_t sp[32], smu[32], sp24[32];
    __shared__ int8_t tile[32][33];
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 32 + tx, bs = (batch_s > 32) ? 32 : batch_s;
    if (tid < bs) {
        sp[tid] = (uint32_t)primes[p_offset + tid]; smu[tid] = mu32[p_offset + tid]; sp24[tid] = pow2_24[p_offset + tid];
    }
    __syncthreads();
    int64_t c = (int64_t)blockIdx.x * 32 + tx;
    int32_t sig = (c < cols) ? __ldg(&shifts[c]) : 0;
    double tau = *tau_ptr;
    bool neg[4]; uint32_t lo[4], hi[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t r = (int64_t)blockIdx.y * 32 + ty + k * 8;
        bool valid = (r < rows && c < cols);
        double v = valid ? __ldg(&src[r * cols + c]) : 0.0;
        bool fin = isfinite(v);
        double s = fin ? fmax(-tau, fmin(tau, v)) : 0.0;
        if (emit_outliers) emit_warp_outlier_f64(valid && fin, v - s, r * cols + c, out_val, out_idx, gnnz, max_out);
        int64_t iv = valid ? (fin ? llrint(ldexp(s, sig)) : 1LL) : 0LL;
        neg[k] = iv < 0;
        uint64_t mag = neg[k] ? ((uint64_t)(-(iv + 1)) + 1ULL) : (uint64_t)iv;
        lo[k] = (uint32_t)(mag & 0xFFFFFFu); hi[k] = (uint32_t)(mag >> 24);
    }
    size_t plane = (size_t)rows * (size_t)cols;
    for (int i = 0; i < bs; ++i) {
        uint32_t p = sp[i], mu = smu[i], p24 = sp24[i];
        #pragma unroll
        for (int k = 0; k < 4; ++k) tile[ty + k * 8][tx] = barrett_u54_srem(neg[k], lo[k], hi[k], p, mu, p24);
        __syncthreads();
        int64_t out_c = (int64_t)blockIdx.y * 32 + tx;
        if (out_c < rows) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int64_t out_r = (int64_t)blockIdx.x * 32 + ty + k * 8;
                if (out_r < cols) dst[(size_t)(p_offset + i) * plane + (size_t)out_r * rows + out_c] = tile[tx][ty + k * 8];
            }
        }
        __syncthreads();
    }
}

extern "C" {
void launch_proj_a_packed_i8(const double* src, const int32_t* shifts, const double* tau_ptr, const int32_t* primes, const uint32_t* mu32, const uint32_t* pow2_24, int8_t* dst, double* out_val, int64_t* out_idx, int32_t* gnnz, int rows, int cols, int batch_s, int p_offset, int max_out, int emit_outliers, void* stream) {
    int64_t tot4 = ((int64_t)rows * (int64_t)cols) >> 2;
    cuda_proj_a_packed_i8<<<(int)((tot4 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(src, shifts, tau_ptr, primes, mu32, pow2_24, dst, out_val, out_idx, gnnz, rows, cols, batch_s, p_offset, max_out, emit_outliers);
}
void launch_proj_b_smem_transpose_i8(const double* src, const int32_t* shifts, const double* tau_ptr, const int32_t* primes, const uint32_t* mu32, const uint32_t* pow2_24, int8_t* dst, double* out_val, int64_t* out_idx, int32_t* gnnz, int rows, int cols, int batch_s, int p_offset, int max_out, int emit_outliers, void* stream) {
    cuda_proj_b_smem_transpose_i8<<<dim3((cols + 31) / 32, (rows + 31) / 32), dim3(32, 8), 0, (cudaStream_t)stream>>>(src, shifts, tau_ptr, primes, mu32, pow2_24, dst, out_val, out_idx, gnnz, rows, cols, batch_s, p_offset, max_out, emit_outliers);
}
}
