// SPDX-License-Identifier: MIT
// Silicon-Peak CUDA C++ Epilogue & Vectorized Shared-Table Register CRT (`W1`, C1/M1, K1 <= 135L).
#include "apex_gpu_compat.h"

__device__ __forceinline__ int32_t smod_i32_mul_y_barrett(int32_t r_raw, uint32_t p, uint32_t mu32, uint32_t y) {
    bool neg = r_raw < 0;
    uint32_t mag = neg ? ((uint32_t)(-(r_raw + 1)) + 1u) : (uint32_t)r_raw;
    uint32_t r1 = mag - __umulhi(mag, mu32) * p; r1 -= (r1 >= p) ? p : 0u;
    uint32_t prod = r1 * y;
    uint32_t r2 = prod - __umulhi(prod, mu32) * p; r2 -= (r2 >= p) ? p : 0u;
    int32_t hp = (int32_t)(p >> 1), srem = neg ? -(int32_t)r2 : (int32_t)r2;
    srem -= (srem > hp) ? (int32_t)p : 0;
    return srem + ((srem < -hp) ? (int32_t)p : 0);
}

// C1: Pure 32-bit-limb uint64 -> double FastTwoSum + nested fma (0 __int128<->double casts!).
__device__ __forceinline__ double i128_to_dd_mul(unsigned __int128 acc, double m_hi_s, double m_lo_s) {
    bool neg = ((int64_t)(acc >> 64)) < 0;
    unsigned __int128 mag = neg ? ((~acc) + (unsigned __int128)1) : acc;
    uint64_t m_hi = (uint64_t)(mag >> 64), m_lo = (uint64_t)mag;
    double h3 = (double)((uint32_t)(m_hi >> 32)) * 79228162514264337593543950336.0;
    double h2 = (double)((uint32_t)m_hi) * 18446744073709551616.0;
    double h1 = (double)((uint32_t)(m_lo >> 32)) * 4294967296.0, h0 = (double)((uint32_t)m_lo);
    double s1 = h3 + h2, e1 = (h3 - s1) + h2, s2 = s1 + h1, e2 = (s1 - s2) + h1;
    double x_hi = s2 + h0, x_lo = (e1 + e2) + ((s2 - x_hi) + h0);
    double val = fma(x_hi, m_hi_s, fma(x_hi, m_lo_s, x_lo * m_hi_s));
    return neg ? -val : val;
}
__device__ __forceinline__ void store_or_add_s32(int32_t* dst, int32_t val, int use_atomic_add) {
    if (use_atomic_add) {
#if APEX_HAS_HOPPER_RED
        asm volatile("red.global.add.s32 [%0], %1;" :: "l"(dst), "r"(val));
#else
        atomicAdd(dst, val);
#endif
    } else { *dst = val; }
}

__global__ void cuda_ks_w_ibc_recombine_s32(
    const int32_t* __restrict__ p0, const int32_t* __restrict__ p1, const int32_t* __restrict__ p2,
    const int32_t* __restrict__ p3, const int32_t* __restrict__ p4, const int32_t* __restrict__ p5,
    const int32_t* __restrict__ p6, int32_t* __restrict__ c_prime, int hm, int hn, int full_n, int use_atomic_add
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)hm * (int64_t)hn) return;
    int64_t r = idx / hn, c = idx - r * hn;
    int32_t m0 = __ldg(&p0[idx]), m1 = __ldg(&p1[idx]), m2 = __ldg(&p2[idx]);
    int32_t m3 = __ldg(&p3[idx]), m4 = __ldg(&p4[idx]), m5 = __ldg(&p5[idx]), m6 = __ldg(&p6[idx]);
    int32_t y0 = m3 + m4, y1 = m2 + m4 - m5 + m6, y2 = m1 + m6, y3 = m0 - m5, c01 = y1 - y2;
    store_or_add_s32(&c_prime[r * full_n + c], y0, use_atomic_add);
    store_or_add_s32(&c_prime[r * full_n + hn + c], c01, use_atomic_add);
    store_or_add_s32(&c_prime[(hm + r) * full_n + c], y3 - y1, use_atomic_add);
    store_or_add_s32(&c_prime[(hm + r) * full_n + hn + c], y3 - c01, use_atomic_add);
}

// W1: Shared-table 4-wide int4 loads + double2 stores (align=8 => n % 4 == 0).
__global__ void cuda_crt_fused_batched_i128_fp64(
    const int32_t* __restrict__ c_batched, const int32_t* __restrict__ primes,
    const int32_t* __restrict__ y_weights, const uint32_t* __restrict__ mu32,
    const uint64_t* __restrict__ q_hi, const uint64_t* __restrict__ q_lo,
    const double* __restrict__ row_scale, const double* __restrict__ col_scale,
    double* __restrict__ c_out, int m, int n, int s_primes, double m_hi_scaled, double m_lo_scaled
) {
    __shared__ uint32_t sp[32], smu[32], sy[32];
    __shared__ uint64_t sqh[32], sql[32];
    int n_p = (s_primes > 32) ? 32 : s_primes;
    if (threadIdx.x < n_p) {
        sp[threadIdx.x] = (uint32_t)primes[threadIdx.x]; smu[threadIdx.x] = mu32[threadIdx.x]; sy[threadIdx.x] = (uint32_t)y_weights[threadIdx.x];
        sqh[threadIdx.x] = q_hi[threadIdx.x]; sql[threadIdx.x] = q_lo[threadIdx.x];
    }
    __syncthreads();
    int64_t total = (int64_t)m * (int64_t)n, total4 = total >> 2, idx4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= total4) return;
    unsigned __int128 a0 = 0, a1 = 0, a2 = 0, a3 = 0; size_t plane = (size_t)total;
    #pragma unroll 4
    for (int i = 0; i < n_p; ++i) {
        int4 rv = __ldg(&reinterpret_cast<const int4*>(c_batched + (size_t)i * plane)[idx4]);
        uint32_t p = sp[i], mu = smu[i], y = sy[i];
        unsigned __int128 q128 = (((unsigned __int128)sqh[i]) << 64) | ((unsigned __int128)sql[i]);
        a0 += (unsigned __int128)((__int128)smod_i32_mul_y_barrett(rv.x, p, mu, y)) * q128; a1 += (unsigned __int128)((__int128)smod_i32_mul_y_barrett(rv.y, p, mu, y)) * q128;
        a2 += (unsigned __int128)((__int128)smod_i32_mul_y_barrett(rv.z, p, mu, y)) * q128; a3 += (unsigned __int128)((__int128)smod_i32_mul_y_barrett(rv.w, p, mu, y)) * q128;
    }
    int64_t base = idx4 << 2, r = base / n, c0 = base - r * n;
    double rs = __ldg(&row_scale[r]);
    const double2* cs2 = reinterpret_cast<const double2*>(col_scale + c0);
    double2 cs01 = __ldg(&cs2[0]), cs23 = __ldg(&cs2[1]);
    double2* out2 = reinterpret_cast<double2*>(c_out);
    out2[2 * idx4] = make_double2(i128_to_dd_mul(a0, m_hi_scaled, m_lo_scaled) * rs * cs01.x, i128_to_dd_mul(a1, m_hi_scaled, m_lo_scaled) * rs * cs01.y);
    out2[2 * idx4 + 1] = make_double2(i128_to_dd_mul(a2, m_hi_scaled, m_lo_scaled) * rs * cs23.x, i128_to_dd_mul(a3, m_hi_scaled, m_lo_scaled) * rs * cs23.y);
}

__global__ void cuda_crt_accumulate_prime_i128(
    const int32_t* __restrict__ c_prime, uint64_t* __restrict__ acc_hi, uint64_t* __restrict__ acc_lo,
    int total, int32_t p32, int32_t y32, uint32_t mu32, uint64_t q_hi, uint64_t q_lo
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)total) return;
    int32_t rem = smod_i32_mul_y_barrett(__ldg(&c_prime[idx]), (uint32_t)p32, mu32, (uint32_t)y32);
    unsigned __int128 q128 = (((unsigned __int128)q_hi) << 64) | ((unsigned __int128)q_lo);
    unsigned __int128 cur = (((unsigned __int128)acc_hi[idx]) << 64) | ((unsigned __int128)acc_lo[idx]);
    cur += (unsigned __int128)((__int128)rem) * q128;
    acc_hi[idx] = (uint64_t)(cur >> 64); acc_lo[idx] = (uint64_t)cur;
}

__global__ void cuda_crt_finalize_i128_fp64(
    const uint64_t* __restrict__ acc_hi, const uint64_t* __restrict__ acc_lo,
    const double* __restrict__ row_scale, const double* __restrict__ col_scale,
    double* __restrict__ c_out, int m, int n, double m_hi_scaled, double m_lo_scaled
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x, total = (int64_t)m * (int64_t)n;
    if (idx >= total) return;
    unsigned __int128 acc = (((unsigned __int128)acc_hi[idx]) << 64) | ((unsigned __int128)acc_lo[idx]);
    int64_t r = idx / n, c = idx - r * n;
    c_out[idx] = i128_to_dd_mul(acc, m_hi_scaled, m_lo_scaled) * __ldg(&row_scale[r]) * __ldg(&col_scale[c]);
}

extern "C" {
void launch_ks_w_ibc_recombine_s32(const int32_t* p0, const int32_t* p1, const int32_t* p2, const int32_t* p3, const int32_t* p4, const int32_t* p5, const int32_t* p6, int32_t* c_prime, int hm, int hn, int full_n, int use_atomic_add, void* stream) {
    int64_t tot = (int64_t)hm * (int64_t)hn;
    cuda_ks_w_ibc_recombine_s32<<<(int)((tot + 255) / 256), 256, 0, (cudaStream_t)stream>>>(p0, p1, p2, p3, p4, p5, p6, c_prime, hm, hn, full_n, use_atomic_add);
}
void launch_crt_fused_batched_i128_fp64(const int32_t* c_batched, const int32_t* primes, const int32_t* y_weights, const uint32_t* mu32, const uint64_t* q_hi, const uint64_t* q_lo, const double* row_scale, const double* col_scale, double* c_out, int m, int n, int s_primes, double m_hi_scaled, double m_lo_scaled, void* stream) {
    int64_t tot4 = ((int64_t)m * (int64_t)n) >> 2;
    cuda_crt_fused_batched_i128_fp64<<<(int)((tot4 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(c_batched, primes, y_weights, mu32, q_hi, q_lo, row_scale, col_scale, c_out, m, n, s_primes, m_hi_scaled, m_lo_scaled);
}
void launch_crt_accumulate_prime_i128(const int32_t* c_prime, uint64_t* acc_hi, uint64_t* acc_lo, int total, int32_t p32, int32_t y32, uint32_t mu32, uint64_t q_hi, uint64_t q_lo, void* stream) {
    cuda_crt_accumulate_prime_i128<<<(int)(((int64_t)total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(c_prime, acc_hi, acc_lo, total, p32, y32, mu32, q_hi, q_lo);
}
void launch_crt_finalize_i128_fp64(const uint64_t* acc_hi, const uint64_t* acc_lo, const double* row_scale, const double* col_scale, double* c_out, int m, int n, double m_hi_scaled, double m_lo_scaled, void* stream) {
    int64_t tot = (int64_t)m * (int64_t)n;
    cuda_crt_finalize_i128_fp64<<<(int)((tot + 255) / 256), 256, 0, (cudaStream_t)stream>>>(acc_hi, acc_lo, row_scale, col_scale, c_out, m, n, m_hi_scaled, m_lo_scaled);
}
}
