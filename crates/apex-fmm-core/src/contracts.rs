// SPDX-License-Identifier: MIT
//! Unified producer-consumer contracts (`U5`, `K3`) for APEX-FMM.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    RowMajor,
    ColMajor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecisionMode {
    OzakiKsWrapFp64,
    ExactKsBf16,
    ExactKsFp16,
    DenseFallbackFp64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HardwareProfile {
    pub peak_int8_tflops: f64,
    pub peak_bf16_tflops: f64,
    pub peak_fp64_tflops: f64,
    pub peak_sparse_tflops: f64,
    pub hbm_bw_gb_s: f64,
    pub l2_bytes: usize,
    pub sm_count: usize,
    pub bytes_per_elem: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AblationConfig {
    pub enable_diagonal_scaling: bool,
    pub enable_outlier_split: bool,
    pub enable_cob_fusion: bool,
    pub enable_dynamic_peeling: bool,
    pub enable_ks_2lvl: bool,
    pub enable_freivalds: bool,
    pub force_primes: Option<usize>,
    pub seed: u64,
}

impl Default for AblationConfig {
    fn default() -> Self {
        Self {
            enable_diagonal_scaling: true,
            enable_outlier_split: true,
            enable_cob_fusion: true,
            enable_dynamic_peeling: true,
            enable_ks_2lvl: true,
            enable_freivalds: true,
            force_primes: None,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MatrixContract {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub layout_a: Layout,
    pub layout_b: Layout,
    pub layout_c: Layout,
}

impl MatrixContract {
    pub fn validate(&self, len_a: usize, len_b: usize) -> Result<(), String> {
        if self.m == 0 || self.n == 0 || self.k == 0 {
            return Err("matrix dimensions (M, N, K) must be > 0".to_string());
        }
        let need_a = self.m.checked_mul(self.k).ok_or("M*K overflow")?;
        let need_b = self.k.checked_mul(self.n).ok_or("K*N overflow")?;
        if len_a < need_a {
            return Err(format!("A len {len_a} < M*K ({need_a})"));
        }
        if len_b < need_b {
            return Err(format!("B len {len_b} < K*N ({need_b})"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default)]
pub struct RunTelemetry {
    pub mode_used: String,
    pub num_primes: usize,
    pub ks_levels: usize,
    pub governor_recommended_levels: usize,
    pub cob_fused: bool,
    pub outlier_gate_active: bool,
    pub outlier_nnz_a: usize,
    pub outlier_nnz_b: usize,
    pub peeled_axes: [bool; 3],
    pub padded_shape: [usize; 3],
    pub freivalds_initial_passed: bool,
    pub freivalds_passed: bool,
    pub freivalds_repaired_rows: usize,
    pub peak_workspace_bytes: usize,
    pub streamk_sm_utilization: f64,
}
