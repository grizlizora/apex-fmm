// SPDX-License-Identifier: MIT
//! Zero-copy PyBuffer<f64> extraction and telemetry conversion helpers for PyO3 (`D4`, `K1`).

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use apex_fmm_core::contracts::RunTelemetry;

/// Borrow contiguous C-order f64 buffer without `.tolist()` Python float allocation (`D4`).
pub fn borrow_f64_slice<'py>(py: Python<'py>, buf: &'py PyBuffer<f64>) -> PyResult<&'py [f64]> {
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err("buffer must be C-contiguous float64"));
    }
    let slice = buf
        .as_slice(py)
        .ok_or_else(|| PyValueError::new_err("non-contiguous float64 buffer"))?;
    // SAFETY: ReadonlyCell<f64> has transparent layout identical to f64.
    Ok(unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const f64, slice.len()) })
}

pub fn vec_f64_to_pybytes<'py>(py: Python<'py>, data: &[f64]) -> Bound<'py, PyBytes> {
    let raw = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) };
    PyBytes::new(py, raw)
}

pub fn telemetry_to_dict<'py>(py: Python<'py>, tel: &RunTelemetry) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("mode_used", &tel.mode_used)?;
    d.set_item("num_primes", tel.num_primes)?;
    d.set_item("ks_levels", tel.ks_levels)?;
    d.set_item("governor_recommended_levels", tel.governor_recommended_levels)?;
    d.set_item("cob_fused", tel.cob_fused)?;
    d.set_item("outlier_gate_active", tel.outlier_gate_active)?;
    d.set_item("outlier_nnz_a", tel.outlier_nnz_a)?;
    d.set_item("outlier_nnz_b", tel.outlier_nnz_b)?;
    d.set_item("peeled_axes", tel.peeled_axes.to_vec())?;
    d.set_item("padded_shape", tel.padded_shape.to_vec())?;
    d.set_item("freivalds_initial_passed", tel.freivalds_initial_passed)?;
    d.set_item("freivalds_passed", tel.freivalds_passed)?;
    d.set_item("freivalds_repaired_rows", tel.freivalds_repaired_rows)?;
    d.set_item("peak_workspace_bytes", tel.peak_workspace_bytes)?;
    d.set_item("streamk_sm_utilization", tel.streamk_sm_utilization)?;
    Ok(d)
}
