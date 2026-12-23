// SPDX-License-Identifier: MIT
// W1/W2 (`K1 <= 135L`): Persistent Autotuned CublasLtPlan (16 heuristics) + 0-Atomic Outlier Accumulators.
#include "apex_gpu_compat.h"
#include <math.h>

struct ApexCublasLtPlan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t lb = nullptr, la = nullptr, lc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    int has_algo = 0;
};

static cublasStatus_t make_batch_layout(cublasLtMatrixLayout_t* lay, cudaDataType_t dt, int r, int c, int ld, int32_t bc, int64_t stride) {
    cublasStatus_t st = cublasLtMatrixLayoutCreate(lay, dt, r, c, ld);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutSetAttribute(*lay, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc));
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutSetAttribute(*lay, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride));
    return st;
}

__global__ void cuda_accum_a_out_b_f64(
    double* __restrict__ c_out, const double* __restrict__ a_val, const int64_t* __restrict__ a_idx,
    const int32_t* __restrict__ a_gnnz, const double* __restrict__ b_full, int m, int n, int k, int max_out
) {
    int nnz = *a_gnnz;
    if (nnz <= 0) return;
    if (nnz > max_out) nnz = max_out;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    for (int j = 0; j < nnz; ++j) {
        int64_t lin = __ldg(&a_idx[j]), r = lin / k, col = lin - r * k;
        if (r < m && col < k) c_out[(size_t)r * n + c] += __ldg(&a_val[j]) * __ldg(&b_full[(size_t)col * n + c]);
    }
}

__global__ void cuda_accum_a_sm_b_out_f64(
    double* __restrict__ c_out, const double* __restrict__ a_raw, const double* __restrict__ tau_a_ptr,
    const double* __restrict__ b_val, const int64_t* __restrict__ b_idx, const int32_t* __restrict__ b_gnnz,
    int m, int n, int k, int max_out
) {
    int nnz = *b_gnnz;
    if (nnz <= 0) return;
    if (nnz > max_out) nnz = max_out;
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= m) return;
    double tau_a = *tau_a_ptr;
    for (int j = 0; j < nnz; ++j) {
        int64_t lin = __ldg(&b_idx[j]), kk = lin / n, c = lin - kk * n;
        if (kk < k && c < n) {
            double av = __ldg(&a_raw[(size_t)r * k + kk]);
            double s = isnan(av) ? av : fmax(-tau_a, fmin(tau_a, av));
            c_out[(size_t)r * n + c] += s * __ldg(&b_val[j]);
        }
    }
}

extern "C" {
void* apex_cublaslt_create() {
    cublasLtHandle_t h = nullptr;
    return (cublasLtCreate(&h) == CUBLAS_STATUS_SUCCESS) ? (void*)h : nullptr;
}
void apex_cublaslt_destroy(void* handle) { if (handle) cublasLtDestroy((cublasLtHandle_t)handle); }
void apex_cublaslt_plan_destroy(void* plan_v) {
    if (!plan_v) return;
    auto* p = static_cast<ApexCublasLtPlan*>(plan_v);
    if (p->lb) cublasLtMatrixLayoutDestroy(p->lb);
    if (p->la) cublasLtMatrixLayoutDestroy(p->la);
    if (p->lc) cublasLtMatrixLayoutDestroy(p->lc);
    if (p->op) cublasLtMatmulDescDestroy(p->op);
    delete p;
}
void* apex_cublaslt_plan_create(
    void* handle_v, int m, int n, int k, int batch_count,
    const int8_t* a_i8, const int8_t* b_i8_t, int32_t* c_i32, void* workspace, size_t ws_bytes, void* stream
) {
    cublasLtHandle_t h = (cublasLtHandle_t)handle_v;
    auto* p = new ApexCublasLtPlan();
    cublasLtMatmulPreference_t pref = nullptr;
    cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
    int32_t alpha = 1, beta = 0, bc = batch_count;
    cublasStatus_t st = cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32I, CUDA_R_32I);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t));
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n));
    if (st == CUBLAS_STATUS_SUCCESS) st = make_batch_layout(&p->lb, CUDA_R_8I, k, n, k, bc, (int64_t)n * k);
    if (st == CUBLAS_STATUS_SUCCESS) st = make_batch_layout(&p->la, CUDA_R_8I, k, m, k, bc, (int64_t)m * k);
    if (st == CUBLAS_STATUS_SUCCESS) st = make_batch_layout(&p->lc, CUDA_R_32I, n, m, n, bc, (int64_t)m * n);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulPreferenceCreate(&pref);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    cublasLtMatmulHeuristicResult_t res[16];
    int found = 0;
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatmulAlgoGetHeuristic(h, p->op, p->lb, p->la, p->lc, p->lc, pref, 16, res, &found);
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS) { apex_cublaslt_plan_destroy(p); return nullptr; }
#ifdef __HIPCC__
    if (found <= 0) { apex_cublaslt_plan_destroy(p); return nullptr; }
#endif
    if (found > 0) {
        if (found > 1 && a_i8 && b_i8_t && c_i32) {
            cudaStream_t cu_st = (cudaStream_t)stream;
            cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
            float best_ms = 1e30f; int best_idx = -1;
            for (int i = 0; i < found; ++i) {
                if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
                cublasStatus_t ok = CUBLAS_STATUS_SUCCESS;
                for (int w = 0; w < 2 && ok == CUBLAS_STATUS_SUCCESS; ++w)
                    ok = cublasLtMatmul(h, p->op, &alpha, b_i8_t, p->lb, a_i8, p->la, &beta, c_i32, p->lc, c_i32, p->lc, &res[i].algo, workspace, ws_bytes, cu_st);
                if (ok != CUBLAS_STATUS_SUCCESS) continue;
                cudaEventRecord(e0, cu_st);
                for (int it = 0; it < 3 && ok == CUBLAS_STATUS_SUCCESS; ++it)
                    ok = cublasLtMatmul(h, p->op, &alpha, b_i8_t, p->lb, a_i8, p->la, &beta, c_i32, p->lc, c_i32, p->lc, &res[i].algo, workspace, ws_bytes, cu_st);
                if (ok != CUBLAS_STATUS_SUCCESS) continue;
                cudaEventRecord(e1, cu_st); cudaEventSynchronize(e1);
                float ms = 1e30f; cudaEventElapsedTime(&ms, e0, e1);
                if (ms < best_ms) { best_ms = ms; best_idx = i; }
            }
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            if (best_idx >= 0) { p->algo = res[best_idx].algo; p->has_algo = 1; }
        } else if (res[0].state == CUBLAS_STATUS_SUCCESS) { p->algo = res[0].algo; p->has_algo = 1; }
    }
    return (void*)p;
}
int apex_cublaslt_plan_exec(void* handle_v, void* plan_v, const int8_t* a_i8, const int8_t* b_i8_t, int32_t* c_i32, void* workspace, size_t ws_bytes, void* stream) {
    auto* p = static_cast<ApexCublasLtPlan*>(plan_v); int32_t alpha = 1, beta = 0;
    return (int)cublasLtMatmul((cublasLtHandle_t)handle_v, p->op, &alpha, b_i8_t, p->lb, a_i8, p->la, &beta, c_i32, p->lc, c_i32, p->lc, p->has_algo ? &p->algo : nullptr, workspace, ws_bytes, (cudaStream_t)stream);
}
void launch_accum_a_out_b_f64(double* c_out, const double* a_val, const int64_t* a_idx, const int32_t* a_gnnz, const double* b_full, int m, int n, int k, int max_out, void* stream) {
    cuda_accum_a_out_b_f64<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(c_out, a_val, a_idx, a_gnnz, b_full, m, n, k, max_out);
}
void launch_accum_a_sm_b_out_f64(double* c_out, const double* a_raw, const double* tau_a_ptr, const double* b_val, const int64_t* b_idx, const int32_t* b_gnnz, int m, int n, int k, int max_out, void* stream) {
    cuda_accum_a_sm_b_out_f64<<<(m + 255) / 256, 256, 0, (cudaStream_t)stream>>>(c_out, a_raw, tau_a_ptr, b_val, b_idx, b_gnnz, m, n, k, max_out);
}
}
