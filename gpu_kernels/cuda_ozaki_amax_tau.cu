// SPDX-License-Identifier: MIT
// (`K1 <= 135L`): Zero-division FMA amax+l2 + on-demand Blue scaling + zero-sync NaN/Inf propagation.
#include "apex_gpu_compat.h"
#include <float.h>
#include <math.h>

__device__ __forceinline__ double nan_fmax(double a, double b) { return (isnan(a) || isnan(b)) ? (a + b) : fmax(a, b); }
__device__ __forceinline__ bool is_extreme_scale(double m) { return isfinite(m) && (m >= 1e148 || (m > 0.0 && m < 1e-148)); }

__global__ void cuda_row_amax_l2_f64(
    const double* __restrict__ a, double* __restrict__ raw_max, double* __restrict__ lsum2,
    double* __restrict__ samples, int m, int k
) {
    int r = blockIdx.x;
    if (r >= m) return;
    const double* row = a + (size_t)r * k;
    double lmax = 0.0, lsq = 0.0;
    int k2 = k >> 1;
    const double2* row2 = reinterpret_cast<const double2*>(row);
    for (int c = threadIdx.x; c < k2; c += blockDim.x) {
        double2 v = __ldg(&row2[c]);
        lmax = nan_fmax(lmax, nan_fmax(fabs(v.x), fabs(v.y)));
        lsq = fma(v.x, v.x, fma(v.y, v.y, lsq));
    }
    if ((k & 1) && threadIdx.x == 0) { double v = __ldg(&row[k - 1]); lmax = nan_fmax(lmax, fabs(v)); lsq = fma(v, v, lsq); }
    for (int off = APEX_WARP_SIZE >> 1; off > 0; off >>= 1) { lmax = nan_fmax(lmax, apex_shfl_down(lmax, off)); lsq += apex_shfl_down(lsq, off); }
    __shared__ double sm_m[8], sm_s[8], sm_rm;
    int lane = threadIdx.x & (APEX_WARP_SIZE - 1), wid = threadIdx.x / APEX_WARP_SIZE, nw = blockDim.x / APEX_WARP_SIZE;
    if (lane == 0) { sm_m[wid] = lmax; sm_s[wid] = lsq; }
    __syncthreads();
    if (threadIdx.x == 0) {
        double rm = sm_m[0], rs = sm_s[0];
        for (int w = 1; w < nw; ++w) { rm = nan_fmax(rm, sm_m[w]); rs += sm_s[w]; }
        sm_rm = rm; raw_max[r] = rm;
        lsum2[r] = (rm == 0.0 || !isfinite(rm)) ? ((rm == 0.0) ? 0.0 : 1.0) : fmax(rs / (rm * rm), 1.0);
        samples[2 * r] = fabs(__ldg(&row[(r * 131) % k])); samples[2 * r + 1] = fabs(__ldg(&row[(r * 131 + (k >> 1)) % k]));
    }
    __syncthreads();
    double rm = sm_rm;
    if (is_extreme_scale(rm)) {
        double bsq = 0.0;
        for (int c = threadIdx.x; c < k2; c += blockDim.x) { double2 v = __ldg(&row2[c]); double ux = v.x / rm, uy = v.y / rm; bsq = fma(ux, ux, fma(uy, uy, bsq)); }
        if ((k & 1) && threadIdx.x == 0) { double u = __ldg(&row[k - 1]) / rm; bsq = fma(u, u, bsq); }
        for (int off = APEX_WARP_SIZE >> 1; off > 0; off >>= 1) bsq += apex_shfl_down(bsq, off);
        if (lane == 0) sm_s[wid] = bsq;
        __syncthreads();
        if (threadIdx.x == 0) { double rs = sm_s[0]; for (int w = 1; w < nw; ++w) rs += sm_s[w]; lsum2[r] = fmax(rs, 1.0); }
    }
}

__global__ void cuda_col_amax_l2_f64(
    const double* __restrict__ b, double* __restrict__ raw_max, double* __restrict__ lsum2,
    double* __restrict__ samples, int k, int n
) {
    int tx = threadIdx.x, ty = threadIdx.y, c = blockIdx.x * 32 + tx;
    double lmax = 0.0, lsq = 0.0;
    if (c < n) for (int r = ty; r < k; r += 8) { double v = __ldg(&b[(size_t)r * n + c]); lmax = nan_fmax(lmax, fabs(v)); lsq = fma(v, v, lsq); }
    __shared__ double sm_m[8][32], sm_s[8][32]; __shared__ int any_ext;
    if (ty == 0 && tx == 0) any_ext = 0;
    sm_m[ty][tx] = lmax; sm_s[ty][tx] = lsq;
    __syncthreads();
    if (ty == 0 && c < n) {
        double cm = sm_m[0][tx], cs = sm_s[0][tx];
        for (int s = 1; s < 8; ++s) { cm = nan_fmax(cm, sm_m[s][tx]); cs += sm_s[s][tx]; }
        sm_m[0][tx] = cm; raw_max[c] = cm;
        lsum2[c] = (cm == 0.0 || !isfinite(cm)) ? ((cm == 0.0) ? 0.0 : 1.0) : fmax(cs / (cm * cm), 1.0);
        if (is_extreme_scale(cm)) any_ext = 1;
        samples[2 * c] = fabs(__ldg(&b[(size_t)((c * 131) % k) * n + c])); samples[2 * c + 1] = fabs(__ldg(&b[(size_t)((c * 131 + (k >> 1)) % k) * n + c]));
    }
    __syncthreads();
    if (any_ext) {
        double cm = (c < n) ? sm_m[0][tx] : 0.0, bsq = 0.0;
        bool need = (c < n) && is_extreme_scale(cm);
        if (need) for (int r = ty; r < k; r += 8) { double u = __ldg(&b[(size_t)r * n + c]) / cm; bsq = fma(u, u, bsq); }
        sm_s[ty][tx] = bsq;
        __syncthreads();
        if (ty == 0 && need) { double cs = sm_s[0][tx]; for (int s = 1; s < 8; ++s) cs += sm_s[s][tx]; lsum2[c] = fmax(cs, 1.0); }
    }
}

__global__ void cuda_compute_tau_and_clamp_exps_f64(
    const double* __restrict__ raw_max, const double* __restrict__ lsum2, const double* __restrict__ samples,
    double* __restrict__ out_scale, int32_t* __restrict__ out_shift, double* __restrict__ tau_out,
    int32_t* __restrict__ gnnz_out, int len, int inner_k, int enable_outlier, double half_log2_m_half
) {
    int tid = threadIdx.x;
    __shared__ double sm_g[256], sv[256], sm_tau;
    double lm = 0.0;
    for (int i = tid; i < len; i += 256) lm = nan_fmax(lm, raw_max[i]);
    sm_g[tid] = lm;
    int n_samp = 2 * len, cnt = (n_samp < 256) ? n_samp : 256;
    sv[tid] = (tid < cnt) ? samples[(int64_t)tid * n_samp / cnt] : DBL_MAX;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) sm_g[tid] = nan_fmax(sm_g[tid], sm_g[tid + s]); __syncthreads(); }
    for (int k = 2; k <= 256; k <<= 1) for (int j = k >> 1; j > 0; j >>= 1) {
        int ixj = tid ^ j;
        if (ixj > tid) {
            double a = sv[tid], b = sv[ixj]; bool asc = ((tid & k) == 0);
            if ((asc && a > b) || (!asc && a < b)) { sv[tid] = b; sv[ixj] = a; }
        }
        __syncthreads();
    }
    if (tid == 0) {
        double q95 = (cnt > 0) ? sv[(int)(0.95 * (cnt - 1))] : 0.0, g_max = sm_g[0];
        int gt = 0; for (int i = 0; i < cnt; ++i) gt += (sv[i] > 2.0 * q95) ? 1 : 0;
        double tau = (enable_outlier && q95 > 0.0 && g_max > 12.0 * q95 && (double)gt <= 0.01 * (double)cnt) ? (2.0 * q95) : DBL_MAX;
        *tau_out = tau; *gnnz_out = 0; sm_tau = tau;
    }
    __syncthreads();
    double tau = sm_tau;
    for (int i = tid; i < len; i += 256) {
        double rm = raw_max[i];
        if (rm == 0.0) { out_shift[i] = 0; out_scale[i] = 0.0; continue; }
        if (!isfinite(rm)) { out_shift[i] = 0; out_scale[i] = rm; continue; }
        double cm = (rm <= tau) ? rm : tau;
        double log2_cm = log2(cm), log2_l2 = log2(rm) + 0.5 * log2(fmax(lsum2[i], 1.0));
        if (rm > tau) log2_l2 = fmin(log2_l2, log2_cm + 0.5 * log2((double)inner_k));
        int sig_inf = 52 - (int)floor(log2_cm), sig_l2 = (int)floor(half_log2_m_half - log2_l2);
        int sigma = (sig_l2 < sig_inf) ? sig_l2 : sig_inf;
        out_shift[i] = sigma; out_scale[i] = exp2((double)(52 - sigma));
    }
}

extern "C" {
void launch_row_col_amax_l2_f64(const double* a, const double* b, double* a_rmax, double* a_l2, double* a_samp, double* b_rmax, double* b_l2, double* b_samp, int m, int n, int k, void* stream) {
    cudaStream_t st = (cudaStream_t)stream;
    cuda_row_amax_l2_f64<<<m, 256, 0, st>>>(a, a_rmax, a_l2, a_samp, m, k);
    cuda_col_amax_l2_f64<<<(n + 31) / 32, dim3(32, 8), 0, st>>>(b, b_rmax, b_l2, b_samp, k, n);
}
void launch_compute_tau_and_clamp_exps_f64(const double* raw_max, const double* lsum2, const double* samples, double* out_scale, int32_t* out_shift, double* tau_out, int32_t* gnnz_out, int len, int inner_k, int enable_outlier, double half_log2_m_half, void* stream) {
    cuda_compute_tau_and_clamp_exps_f64<<<1, 256, 0, (cudaStream_t)stream>>>(raw_max, lsum2, samples, out_scale, out_shift, tau_out, gnnz_out, len, inner_k, enable_outlier, half_log2_m_half);
}
}
