// SPDX-License-Identifier: MIT
//! PyO3 bindings for `apex-fmm-wgpu` (split from `lib.rs` for `K1 <= 135L`).

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use apex_fmm_wgpu::{wgpu_matmul_f32, wgpu_matmul_f64, WgpuContext};

use crate::helpers::{borrow_f64_slice, vec_f64_to_pybytes};

fn borrow_f32_slice<'py>(py: Python<'py>, buf: &'py PyBuffer<f32>) -> PyResult<&'py [f32]> {
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err("buffer must be C-contiguous float32"));
    }
    let slice = buf.as_slice(py).ok_or_else(|| PyValueError::new_err("non-contiguous float32 buffer"))?;
    Ok(unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const f32, slice.len()) })
}

#[pyfunction]
pub fn wgpu_adapter_info() -> Option<(String, String)> {
    WgpuContext::new_default()
        .ok()
        .map(|ctx| (ctx.adapter_name().to_string(), ctx.backend_name().to_string()))
}

#[pyfunction]
#[pyo3(signature = (a, b, m, n, k, force_ks1=false))]
pub fn wgpu_matmul_f32_py<'py>(
    py: Python<'py>, a: PyBuffer<f32>, b: PyBuffer<f32>, m: usize, n: usize, k: usize, force_ks1: bool,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyDict>)> {
    let (a_s, b_s) = (borrow_f32_slice(py, &a)?, borrow_f32_slice(py, &b)?);
    let (out, tel) = wgpu_matmul_f32(a_s, b_s, m, n, k, force_ks1).map_err(PyValueError::new_err)?;
    let raw = unsafe { std::slice::from_raw_parts(out.as_ptr() as *const u8, std::mem::size_of_val(out.as_slice())) };
    let d = PyDict::new(py);
    d.set_item("adapter_name", tel.adapter_name)?;
    d.set_item("backend_name", tel.backend_name)?;
    d.set_item("mode_used", tel.mode_used)?;
    d.set_item("ks_levels", tel.ks_levels)?;
    d.set_item("governor_recommended_levels", tel.governor_recommended_levels)?;
    Ok((PyBytes::new(py, raw), d))
}

#[pyfunction]
#[pyo3(signature = (a, b, m, n, k, s_primes=None))]
pub fn wgpu_matmul_f64_py<'py>(
    py: Python<'py>, a: PyBuffer<f64>, b: PyBuffer<f64>, m: usize, n: usize, k: usize, s_primes: Option<usize>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyDict>)> {
    let (a_s, b_s) = (borrow_f64_slice(py, &a)?, borrow_f64_slice(py, &b)?);
    let (out, tel) = wgpu_matmul_f64(a_s, b_s, m, n, k, s_primes).map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("adapter_name", tel.adapter_name)?;
    d.set_item("backend_name", tel.backend_name)?;
    d.set_item("mode_used", tel.mode_used)?;
    d.set_item("ks_levels", tel.ks_levels)?;
    d.set_item("governor_recommended_levels", tel.governor_recommended_levels)?;
    Ok((vec_f64_to_pybytes(py, &out), d))
}

#[pyfunction]
#[pyo3(signature = (data, alpha_target=0.005))]
pub fn probe_outlier_gate_py<'py>(py: Python<'py>, data: PyBuffer<f64>, alpha_target: f64) -> PyResult<Bound<'py, PyDict>> {
    let slice = borrow_f64_slice(py, &data)?;
    let dec = apex_fmm_core::outlier_split::probe_outlier_gate(slice, &apex_fmm_core::contracts::HardwareProfile::default(), 1.0, alpha_target);
    let d = PyDict::new(py);
    d.set_item("enabled", dec.enabled)?;
    d.set_item("tau", dec.tau)?;
    d.set_item("q95", dec.q95)?;
    d.set_item("alpha_est", dec.alpha_est)?;
    d.set_item("tau_sep", dec.tau_sep)?;
    d.set_item("recommended_extra_primes", dec.recommended_extra_primes)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (k, mantissa_bits=53))]
pub fn select_adaptive_s_primes_py(k: usize, mantissa_bits: u32) -> usize {
    apex_fmm_core::knee_governor::select_adaptive_s_primes(k, mantissa_bits)
}

#[pyfunction]
pub fn adaptive_guard_probe_py(metrics: Vec<f64>, tau_enter: f64, cooldown: u32) -> (Vec<bool>, Vec<bool>, usize) {
    let mut gate = apex_fmm_core::adaptive_guard::HysteresisGate::new(tau_enter, cooldown);
    let mut ep3 = apex_fmm_core::adaptive_guard::Ep3Guard::new();
    let gate_seq = metrics.iter().map(|&v| gate.update(v)).collect();
    let ep3_seq = metrics.iter().map(|&v| ep3.observe(v)).collect();
    (gate_seq, ep3_seq, std::mem::size_of::<apex_fmm_core::adaptive_guard::Ep3Guard>())
}
