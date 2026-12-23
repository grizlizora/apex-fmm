// SPDX-License-Identifier: MIT
//! Built-in Multi-Vendor GPU/TPU/SoC/Mobile roofline profiles (`W1`, `K7`, `<= 135L`).

use crate::contracts::HardwareProfile;

const fn hp(i8: f64, bf16: f64, fp64: f64, bw: f64, l2_mb: usize, sm: usize) -> HardwareProfile {
    HardwareProfile {
        peak_int8_tflops: i8, peak_bf16_tflops: bf16, peak_fp64_tflops: fp64,
        peak_sparse_tflops: fp64, hbm_bw_gb_s: bw, l2_bytes: l2_mb * 1024 * 1024,
        sm_count: sm, bytes_per_elem: 1,
    }
}

impl HardwareProfile {
    pub fn cpu_local() -> Self { hp(0.6, 0.5, 0.25, 200.0, 16, 132) }
    pub fn nvidia_t4() -> Self { hp(130.0, 65.0, 0.25, 300.0, 4, 40) }
    pub fn nvidia_l4() -> Self { hp(242.0, 121.0, 1.9, 300.0, 48, 58) }
    pub fn nvidia_a100() -> Self { hp(624.0, 312.0, 19.5, 1935.0, 40, 108) }
    pub fn nvidia_h100() -> Self { hp(1979.0, 989.0, 67.0, 3350.0, 50, 132) }
    pub fn nvidia_g4() -> Self { hp(1400.0, 700.0, 10.0, 1800.0, 64, 128) }
    pub fn dgx_spark() -> Self { hp(500.0, 250.0, 1.0, 273.0, 24, 48) }
    pub fn tpu_v6e() -> Self { hp(1836.0, 918.0, 3.5, 1600.0, 128, 1) }
    pub fn tpu_v5e() -> Self { hp(393.0, 197.0, 1.5, 819.0, 128, 1) }
    pub fn amd_mi300x() -> Self { hp(5220.0, 1307.0, 163.0, 5300.0, 256, 304) }
    pub fn amd_mi250x() -> Self { hp(191.5, 191.5, 47.9, 1638.4, 8, 110) }
    pub fn amd_strix_halo() -> Self { hp(120.0, 60.0, 0.9, 256.0, 32, 40) }
    pub fn amd_rx7900xtx() -> Self { hp(246.0, 123.0, 1.9, 960.0, 96, 96) }
    pub fn apple_silicon() -> Self { hp(11.0, 11.0, 0.0, 150.0, 16, 16) }
    pub fn apple_m3_max() -> Self { hp(16.0, 16.0, 0.0, 400.0, 48, 40) }
    pub fn apple_m4_max() -> Self { hp(27.0, 27.0, 0.0, 546.0, 48, 40) }
    pub fn intel_pvc_max1550() -> Self { hp(840.0, 420.0, 52.0, 3276.0, 408, 128) }
    pub fn intel_arc() -> Self { hp(70.0, 35.0, 0.5, 560.0, 16, 32) }
    pub fn qualcomm_adreno() -> Self { hp(18.0, 9.2, 0.0, 135.0, 8, 12) }
    pub fn arm_mali() -> Self { hp(12.0, 6.0, 0.0, 68.0, 4, 12) }

    /// Auto-detect roofline profile across NVIDIA, AMD, Intel, Qualcomm, ARM, Google TPU & Apple.
    pub fn for_gpu_name(gpu_name: &str) -> Self {
        let u = gpu_name.to_ascii_uppercase();
        let has = |keys: &[&str]| keys.iter().any(|k| u.contains(k));
        let has_tok = |keys: &[&str]| u.split(|c: char| !c.is_ascii_alphanumeric()).any(|t| keys.contains(&t));
        if has(&["H100", "H200"]) { Self::nvidia_h100() }
        else if u.contains("A100") { Self::nvidia_a100() }
        else if has(&["B200", "G4", "RTX PRO 6000"]) { Self::nvidia_g4() }
        else if has(&["GB10", "DGX SPARK", "SPARK"]) { Self::dgx_spark() }
        else if has_tok(&["L4"]) || u.contains("L40") { Self::nvidia_l4() }
        else if has_tok(&["T4"]) { Self::nvidia_t4() }
        else if has(&["MI300", "MI325", "GFX942"]) { Self::amd_mi300x() }
        else if has(&["MI250", "MI210", "GFX90A"]) { Self::amd_mi250x() }
        else if has(&["STRIX HALO", "8060S", "GFX1151", "780M", "890M"]) { Self::amd_strix_halo() }
        else if has(&["7900", "RADEON", "GFX1100", "RDNA", "GFX"]) { Self::amd_rx7900xtx() }
        else if has(&["PVC", "MAX 1550", "MAX 1100", "PONTE VECCHIO", "DATA CENTER GPU MAX"]) { Self::intel_pvc_max1550() }
        else if has(&["ARC", "A770", "B580", "INTEL", "XPU"]) { Self::intel_arc() }
        else if has(&["ADRENO", "SNAPDRAGON", "QUALCOMM"]) { Self::qualcomm_adreno() }
        else if has(&["MALI", "IMMORTALIS"]) { Self::arm_mali() }
        else if has(&["V6E", "TRILLIUM"]) { Self::tpu_v6e() }
        else if has(&["V5E", "V5LITE", "TPU V5"]) { Self::tpu_v5e() }
        else if u.contains("TPU") { Self::tpu_v6e() }
        else if has(&["M4 MAX", "M4_MAX", "M4 ULTRA"]) { Self::apple_m4_max() }
        else if has(&["M3 MAX", "M3_MAX", "M3 ULTRA"]) { Self::apple_m3_max() }
        else if has(&["APPLE", "MPS"]) || has_tok(&["M1", "M2", "M3", "M4"]) { Self::apple_silicon() }
        else if u.contains("CPU") { Self::cpu_local() }
        else { Self::nvidia_l4() }
    }
}

impl Default for HardwareProfile {
    fn default() -> Self {
        Self::nvidia_h100()
    }
}
