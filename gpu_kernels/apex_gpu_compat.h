// SPDX-License-Identifier: MIT
// Single-Source NVIDIA CUDA / AMD ROCm HIP Compatibility Header (`W1`, Wave32+Wave64, `<= 90L`).
#pragma once

#include <stdint.h>

#ifdef __HIPCC__
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

typedef hipStream_t cudaStream_t;
typedef hipEvent_t cudaEvent_t;
typedef hipDataType cudaDataType_t;
typedef hipblasStatus_t cublasStatus_t;
typedef hipblasOperation_t cublasOperation_t;
typedef hipblasLtHandle_t cublasLtHandle_t;
typedef hipblasLtMatmulDesc_t cublasLtMatmulDesc_t;
typedef hipblasLtMatrixLayout_t cublasLtMatrixLayout_t;
typedef hipblasLtMatmulPreference_t cublasLtMatmulPreference_t;
typedef hipblasLtMatmulHeuristicResult_t cublasLtMatmulHeuristicResult_t;
typedef hipblasLtMatmulAlgo_t cublasLtMatmulAlgo_t;

#define CUDA_R_8I HIP_R_8I
#define CUDA_R_32I HIP_R_32I
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_COMPUTE_32I HIPBLAS_COMPUTE_32I
#define CUBLASLT_MATMUL_DESC_TRANSA HIPBLASLT_MATMUL_DESC_TRANSA
#define CUBLASLT_MATMUL_DESC_TRANSB HIPBLASLT_MATMUL_DESC_TRANSB
#define CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT
#define CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET
#define CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES

#define cudaEventCreate hipEventCreate
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventElapsedTime hipEventElapsedTime
#define cublasLtCreate hipblasLtCreate
#define cublasLtDestroy hipblasLtDestroy
#define cublasLtMatmulDescCreate hipblasLtMatmulDescCreate
#define cublasLtMatmulDescDestroy hipblasLtMatmulDescDestroy
#define cublasLtMatmulDescSetAttribute hipblasLtMatmulDescSetAttribute
#define cublasLtMatrixLayoutCreate hipblasLtMatrixLayoutCreate
#define cublasLtMatrixLayoutDestroy hipblasLtMatrixLayoutDestroy
#define cublasLtMatrixLayoutSetAttribute hipblasLtMatrixLayoutSetAttribute
#define cublasLtMatmulPreferenceCreate hipblasLtMatmulPreferenceCreate
#define cublasLtMatmulPreferenceDestroy hipblasLtMatmulPreferenceDestroy
#define cublasLtMatmulPreferenceSetAttribute hipblasLtMatmulPreferenceSetAttribute
#define cublasLtMatmulAlgoGetHeuristic hipblasLtMatmulAlgoGetHeuristic
#define cublasLtMatmul hipblasLtMatmul

typedef uint64_t apex_mask_t;
#define APEX_WARP_SIZE warpSize
#define apex_ballot(pred) ((apex_mask_t)__ballot((pred)))
#define apex_popc(mask) __popcll((unsigned long long)(mask))
#define apex_shfl(val, lane) __shfl((val), (lane))
#define apex_shfl_down(val, off) __shfl_down((val), (off))
#define APEX_HAS_FP16_HADD2 0
#define APEX_HAS_HOPPER_RED 0

#else
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

typedef unsigned int apex_mask_t;
#define APEX_WARP_SIZE 32
#define apex_ballot(pred) ((apex_mask_t)__ballot_sync(0xffffffffu, (pred)))
#define apex_popc(mask) __popc((unsigned int)(mask))
#define apex_shfl(val, lane) __shfl_sync(0xffffffffu, (val), (lane))
#define apex_shfl_down(val, off) __shfl_down_sync(0xffffffffu, (val), (off))
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
#define APEX_HAS_FP16_HADD2 1
#else
#define APEX_HAS_FP16_HADD2 0
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define APEX_HAS_HOPPER_RED 1
#else
#define APEX_HAS_HOPPER_RED 0
#endif
#endif
