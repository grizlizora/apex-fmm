// SPDX-License-Identifier: MIT
//! APEX-FMM Core: Practical Fast Matrix Multiplication (ω → 2) on Real GPUs.
//! Primary Architecture: «Ozaki-KS-Wrap» (Hybrid I: Exact FP64/FP32 via INT8 Tensor Cores).
//! Secondary Architecture: Exact 1-Level KS-Strassen + Dynamic Peeling (Hybrid II-B).

pub mod adaptive_guard;
pub mod barrett_centered;
pub mod c_abi_blas;
pub mod contracts;
pub mod diagonal_scaling;
pub mod dynamic_peeling;
pub mod gpu_profiles;
pub mod higham_freivalds;
pub mod knee_governor;
pub mod ks_basis;
pub mod ks_hybrid_iib;
pub mod ks_strassen_2lvl;
pub mod outlier_sparse_ops;
pub mod outlier_split;
pub mod ozaki_ks_wrap;
pub mod ozaki_projection;
pub mod primes_53;
pub mod streamk_schedule;
pub mod wraparound_i128_crt;
