// SPDX-License-Identifier: MIT
// Silicon-Peak CUDA C++ Kernels for «Ozaki-KS-Wrap» (`M1`, `M3`, `M4`, W1 stream + 32-bit Barrett):
// - Zero 64-bit `%`, `cudaStream_t` on every launcher, odd-length `HADD2` tail, Wave32/64 `apex_ballot`.

#include "apex_gpu_compat.h"

__device__ __forceinline__ int8_t barrett_centered_i32(int32_t x, int32_t p, int64_t mu_k32) {
    int64_t prod = (int64_t)x * mu_k32 + (1LL << 31);
    return (int8_t)(x - ((int32_t)(prod >> 32)) * p);
}

__device__ __forceinline__ int32_t i64_mod_p_barrett(int64_t iv, uint32_t p, uint32_t mu32, uint32_t p24) {
    bool neg = iv < 0;
    uint64_t mag = neg ? ((uint64_t)(-(iv + 1)) + 1ULL) : (uint64_t)iv;
    uint32_t lo = (uint32_t)(mag & 0xFFFFFFu), hi = (uint32_t)(mag >> 24);
    uint32_t r_lo = lo - __umulhi(lo, mu32) * p; r_lo -= (r_lo >= p) ? p : 0u;
    uint32_t r_hi = hi - __umulhi(hi, mu32) * p; r_hi -= (r_hi >= p) ? p : 0u;
    uint32_t comb = r_hi * p24 + r_lo;
    uint32_t rem = comb - __umulhi(comb, mu32) * p; rem -= (rem >= p) ? p : 0u;
    return neg ? -(int32_t)rem : (int32_t)rem;
}

__global__ void cuda_fp16_hadd2_ks_barrett(
    const int8_t* __restrict__ x, const int8_t* __restrict__ y,
    int8_t* __restrict__ out, int n, int32_t p, float inv_p, int sign_y
) {
    int i0 = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i0 >= n) return;
    bool has_second = (i0 + 1 < n);
    int8_t x0 = __ldg(&x[i0]), y0 = __ldg(&y[i0]);
    int8_t x1 = has_second ? __ldg(&x[i0 + 1]) : 0, y1 = has_second ? __ldg(&y[i0 + 1]) : 0;
#if APEX_HAS_FP16_HADD2
    __half2 hx = __halves2half2(__int2half_rn((int)x0), __int2half_rn((int)x1));
    __half2 hy = __halves2half2(__int2half_rn((int)y0), __int2half_rn((int)y1));
    float2 fs = __half22float2((sign_y > 0) ? __hadd2(hx, hy) : __hsub2(hx, hy));
#else
    float2 fs = make_float2((float)(sign_y > 0 ? (x0 + y0) : (x0 - y0)), (float)(sign_y > 0 ? (x1 + y1) : (x1 - y1)));
#endif
    out[i0] = (int8_t)__float2int_rn(fmaf(-rintf(fs.x * inv_p), (float)p, fs.x));
    if (has_second) out[i0 + 1] = (int8_t)__float2int_rn(fmaf(-rintf(fs.y * inv_p), (float)p, fs.y));
}

__global__ void cuda_fused_proj_bc_mod(
    const int64_t* __restrict__ a_int, int8_t* __restrict__ at0, int8_t* __restrict__ at1,
    int8_t* __restrict__ at2, int8_t* __restrict__ at3, int hm, int hk, int full_k,
    int32_t p, int64_t mu_k32, uint32_t mu32, uint32_t p24
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hm * hk) return;
    int r = idx / hk, c = idx - r * hk;
    uint32_t pu = (uint32_t)p;
    int32_t q00 = i64_mod_p_barrett(__ldg(&a_int[r * full_k + c]), pu, mu32, p24);
    int32_t q01 = i64_mod_p_barrett(__ldg(&a_int[r * full_k + hk + c]), pu, mu32, p24);
    int32_t q10 = i64_mod_p_barrett(__ldg(&a_int[(hm + r) * full_k + c]), pu, mu32, p24);
    int32_t q11 = i64_mod_p_barrett(__ldg(&a_int[(hm + r) * full_k + hk + c]), pu, mu32, p24);
    int32_t t = q11 - q10;
    at0[idx] = barrett_centered_i32(q00, p, mu_k32); at1[idx] = barrett_centered_i32(q01 + t, p, mu_k32);
    at2[idx] = barrett_centered_i32(t, p, mu_k32);   at3[idx] = barrett_centered_i32(q01 + q11, p, mu_k32);
}

__global__ void cuda_bc_i8_quads_mod(
    const int8_t* __restrict__ src, int8_t* __restrict__ q0, int8_t* __restrict__ q1,
    int8_t* __restrict__ q2, int8_t* __restrict__ q3, int hr, int hc, int full_c, int32_t p, int64_t mu_k32
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hr * hc) return;
    int r = idx / hc, c = idx - r * hc;
    int32_t a00 = (int32_t)__ldg(&src[r * full_c + c]), a01 = (int32_t)__ldg(&src[r * full_c + hc + c]);
    int32_t a10 = (int32_t)__ldg(&src[(hr + r) * full_c + c]), a11 = (int32_t)__ldg(&src[(hr + r) * full_c + hc + c]);
    int32_t t = a11 - a10;
    q0[idx] = barrett_centered_i32(a00, p, mu_k32); q1[idx] = barrett_centered_i32(a01 + t, p, mu_k32);
    q2[idx] = barrett_centered_i32(t, p, mu_k32);   q3[idx] = barrett_centered_i32(a01 + a11, p, mu_k32);
}

template <typename T>
__device__ __forceinline__ void warp_ballot_outlier_impl(
    const T* __restrict__ x, T* __restrict__ smooth, T* __restrict__ out_val,
    int32_t* __restrict__ out_idx, int32_t* __restrict__ global_nnz, int n, T tau, int max_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = (i < n);
    T v = valid ? __ldg(&x[i]) : (T)0;
    T s = (v > tau) ? tau : ((v < -tau) ? -tau : v);
    T diff = v - s;
    if (valid) smooth[i] = s;
    bool is_out = valid && (diff != (T)0);
    apex_mask_t mask = apex_ballot(is_out);
    if (mask == (apex_mask_t)0) return;
    int lane = threadIdx.x & (APEX_WARP_SIZE - 1);
    int base = (lane == 0) ? atomicAdd(global_nnz, apex_popc(mask)) : 0;
    base = apex_shfl(base, 0);
    if (is_out) {
        int pos = base + apex_popc(mask & (((apex_mask_t)1 << lane) - (apex_mask_t)1));
        if (pos < max_out) { out_idx[pos] = i; out_val[pos] = diff; }
    }
}

__global__ void cuda_warp_ballot_outlier_split_f32(
    const float* x, float* smooth, float* out_val, int32_t* out_idx, int32_t* global_nnz, int n, float tau, int max_out
) { warp_ballot_outlier_impl<float>(x, smooth, out_val, out_idx, global_nnz, n, tau, max_out); }

__global__ void cuda_warp_ballot_outlier_split_f64(
    const double* x, double* smooth, double* out_val, int32_t* out_idx, int32_t* global_nnz, int n, double tau, int max_out
) { warp_ballot_outlier_impl<double>(x, smooth, out_val, out_idx, global_nnz, n, tau, max_out); }

extern "C" {
void launch_fp16_hadd2_barrett(const int8_t* x, const int8_t* y, int8_t* out, int n, int32_t p, int sign_y, void* stream) {
    int pairs = (n + 1) / 2;
    cuda_fp16_hadd2_ks_barrett<<<(pairs + 255) / 256, 256, 0, (cudaStream_t)stream>>>(x, y, out, n, p, 1.0f / (float)p, sign_y);
}
void launch_fused_proj_bc_mod(const int64_t* a_int, int8_t* at0, int8_t* at1, int8_t* at2, int8_t* at3, int hm, int hk, int full_k, int32_t p, int64_t mu_k32, uint32_t mu32, uint32_t p24, void* stream) {
    cuda_fused_proj_bc_mod<<<(hm * hk + 255) / 256, 256, 0, (cudaStream_t)stream>>>(a_int, at0, at1, at2, at3, hm, hk, full_k, p, mu_k32, mu32, p24);
}
void launch_bc_i8_quads_mod(const int8_t* src, int8_t* q0, int8_t* q1, int8_t* q2, int8_t* q3, int hr, int hc, int full_c, int32_t p, int64_t mu_k32, void* stream) {
    cuda_bc_i8_quads_mod<<<(hr * hc + 255) / 256, 256, 0, (cudaStream_t)stream>>>(src, q0, q1, q2, q3, hr, hc, full_c, p, mu_k32);
}
void launch_warp_ballot_outlier_split(const float* x, float* smooth, float* out_val, int32_t* out_idx, int32_t* global_nnz, int n, float tau, void* stream) {
    cuda_warp_ballot_outlier_split_f32<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(x, smooth, out_val, out_idx, global_nnz, n, tau, n);
}
void launch_warp_ballot_outlier_split_f64(const double* x, double* smooth, double* out_val, int32_t* out_idx, int32_t* global_nnz, int n, double tau, int max_out, void* stream) {
    cuda_warp_ballot_outlier_split_f64<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(x, smooth, out_val, out_idx, global_nnz, n, tau, max_out);
}
}
