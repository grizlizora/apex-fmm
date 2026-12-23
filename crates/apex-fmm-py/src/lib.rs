// SPDX-License-Identifier: MIT
//! PyO3 native extension with zero-copy `PyBuffer<f64>` input views (`K2`, `D4`, `U5`).

mod helpers;
mod wgpu_py;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use apex_fmm_core::barrett_centered::CenteredBarrett;
use apex_fmm_core::contracts::{AblationConfig, HardwareProfile, Layout, MatrixContract};
use apex_fmm_core::dynamic_peeling::plan_dynamic_peeling;
use apex_fmm_core::higham_freivalds::verify_rowwise_higham_freivalds;
use apex_fmm_core::knee_governor::{
    adaptive_knee_horizon, roofline_crossover_n, select_gpu_ks_levels, select_ks_levels_governor,
};
use apex_fmm_core::ks_hybrid_iib::matmul_hybrid_iib_ks1;
use apex_fmm_core::ozaki_ks_wrap::matmul_ozaki_ks_wrap;
use apex_fmm_core::primes_53::ODD_PRIMES_53;
use apex_fmm_core::streamk_schedule::build_streamk_plan;
use helpers::{borrow_f64_slice, telemetry_to_dict, vec_f64_to_pybytes};

#[pyfunction]
#[pyo3(signature = (a, b, m, n, k, enable_diagonal_scaling=true, enable_outlier_split=true, enable_cob_fusion=true, enable_dynamic_peeling=true, enable_ks_2lvl=true, enable_freivalds=true, force_primes=None, seed=42))]
#[allow(clippy::too_many_arguments)]
fn ozaki_ks_wrap_matmul<'py>(
    py: Python<'py>, a: PyBuffer<f64>, b: PyBuffer<f64>, m: usize, n: usize, k: usize,
    enable_diagonal_scaling: bool, enable_outlier_split: bool, enable_cob_fusion: bool,
    enable_dynamic_peeling: bool, enable_ks_2lvl: bool, enable_freivalds: bool,
    force_primes: Option<usize>, seed: u64,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyDict>)> {
    let (a_s, b_s) = (borrow_f64_slice(py, &a)?, borrow_f64_slice(py, &b)?);
    let contract = MatrixContract { m, n, k, layout_a: Layout::RowMajor, layout_b: Layout::RowMajor, layout_c: Layout::RowMajor };
    let cfg = AblationConfig {
        enable_diagonal_scaling, enable_outlier_split, enable_cob_fusion,
        enable_dynamic_peeling, enable_ks_2lvl, enable_freivalds, force_primes, seed,
    };
    let (out, tel) = matmul_ozaki_ks_wrap(a_s, b_s, &contract, &HardwareProfile::cpu_local(), &cfg)
        .map_err(PyValueError::new_err)?;
    Ok((vec_f64_to_pybytes(py, &out), telemetry_to_dict(py, &tel)?))
}

#[pyfunction]
#[pyo3(signature = (a, b, m, n, k, enable_dynamic_peeling=true))]
fn hybrid_iib_ks1_matmul<'py>(
    py: Python<'py>, a: PyBuffer<f64>, b: PyBuffer<f64>, m: usize, n: usize, k: usize, enable_dynamic_peeling: bool,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyDict>)> {
    let (a_s, b_s) = (borrow_f64_slice(py, &a)?, borrow_f64_slice(py, &b)?);
    let contract = MatrixContract { m, n, k, layout_a: Layout::RowMajor, layout_b: Layout::RowMajor, layout_c: Layout::RowMajor };
    let cfg = AblationConfig { enable_dynamic_peeling, ..AblationConfig::default() };
    let (out, tel) = matmul_hybrid_iib_ks1(a_s, b_s, &contract, &cfg).map_err(PyValueError::new_err)?;
    Ok((vec_f64_to_pybytes(py, &out), telemetry_to_dict(py, &tel)?))
}

#[pyfunction]
fn verify_barrett_exhaustive() -> PyResult<(usize, usize)> {
    let (mut tested, mut errors) = (0usize, 0usize);
    for &p in &ODD_PRIMES_53 {
        let b = CenteredBarrett::new(p);
        let (p32, hp) = (p as i32, (p as i32 - 1) / 2);
        for x in i16::MIN..=i16::MAX {
            let xi = x as i32;
            let mut rem = xi % p32;
            if rem > hp { rem -= p32; } else if rem < -hp { rem += p32; }
            if b.reduce_i32(xi) as i32 != rem { errors += 1; }
            tested += 1;
        }
    }
    Ok((tested, errors))
}

#[pyfunction]
fn plan_shape_metrics<'py>(py: Python<'py>, m: usize, n: usize, k: usize, levels: usize, enable_peeling: bool) -> PyResult<Bound<'py, PyDict>> {
    if m == 0 || n == 0 || k == 0 || levels > 10 {
        return Err(PyValueError::new_err("dims must be > 0 and levels <= 10"));
    }
    let hw = HardwareProfile::default();
    let peel = plan_dynamic_peeling(m, n, k, levels, enable_peeling);
    let sk = build_streamk_plan(peel.core_m >> levels, peel.core_n >> levels, peel.core_k >> levels, 18, 7usize.pow(levels as u32), &hw);
    let d = PyDict::new(py);
    d.set_item("core_shape", vec![peel.core_m, peel.core_n, peel.core_k])?;
    d.set_item("waste_ratio", peel.waste_ratio)?;
    d.set_item("decode_fallback", peel.decode_fallback)?;
    d.set_item("sm_utilization", sk.sm_utilization)?;
    d.set_item("fixup_bytes", sk.fixup_bytes)?;
    d.set_item("governor_levels", select_ks_levels_governor(m, n, k, &hw, true, 2.0))?;
    d.set_item("n_cross_l1", roofline_crossover_n(&hw, 2.0, 1))?;
    d.set_item("n_cross_l2", roofline_crossover_n(&hw, 2.0, 2))?;
    Ok(d)
}

#[pyfunction]
fn check_freivalds<'py>(
    py: Python<'py>, a: PyBuffer<f64>, b: PyBuffer<f64>, c: PyBuffer<f64>,
    m: usize, n: usize, k: usize, trials: usize, seed: u64,
) -> PyResult<(bool, Vec<usize>, f64)> {
    let (a_s, b_s, c_s) = (borrow_f64_slice(py, &a)?, borrow_f64_slice(py, &b)?, borrow_f64_slice(py, &c)?);
    let ok_dims = m > 0 && n > 0 && k > 0 && m.checked_mul(k) == Some(a_s.len()) && k.checked_mul(n) == Some(b_s.len()) && m.checked_mul(n) == Some(c_s.len());
    if !ok_dims { return Err(PyValueError::new_err("check_freivalds: invalid dims or buffer lengths")); }
    let rep = verify_rowwise_higham_freivalds(a_s, b_s, c_s, m, n, k, trials, f64::EPSILON * 0.5, seed);
    Ok((rep.passed, rep.failed_rows, rep.max_ratio))
}

#[pyfunction]
fn knee_horizon(curve: Vec<f64>, max_horizon: usize) -> usize { adaptive_knee_horizon(&curve, max_horizon) }

#[pyfunction]
#[pyo3(signature = (m, n, k, dtype="fp64", gpu_name="L4", enable_2lvl=true))]
fn gpu_ks_levels_governor(m: usize, n: usize, k: usize, dtype: &str, gpu_name: &str, enable_2lvl: bool) -> usize {
    select_gpu_ks_levels(m, n, k, dtype, &HardwareProfile::for_gpu_name(gpu_name), enable_2lvl)
}

#[pymodule]
fn _apex_fmm_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ozaki_ks_wrap_matmul, m)?)?;
    m.add_function(wrap_pyfunction!(hybrid_iib_ks1_matmul, m)?)?;
    m.add_function(wrap_pyfunction!(verify_barrett_exhaustive, m)?)?;
    m.add_function(wrap_pyfunction!(plan_shape_metrics, m)?)?;
    m.add_function(wrap_pyfunction!(check_freivalds, m)?)?;
    m.add_function(wrap_pyfunction!(knee_horizon, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_ks_levels_governor, m)?)?;
    m.add_function(wrap_pyfunction!(wgpu_py::wgpu_adapter_info, m)?)?;
    m.add_function(wrap_pyfunction!(wgpu_py::wgpu_matmul_f32_py, m)?)?;
    m.add_function(wrap_pyfunction!(wgpu_py::wgpu_matmul_f64_py, m)?)?;
    m.add_function(wrap_pyfunction!(wgpu_py::probe_outlier_gate_py, m)?)?;
    m.add_function(wrap_pyfunction!(wgpu_py::select_adaptive_s_primes_py, m)?)?;
    m.add_function(wrap_pyfunction!(wgpu_py::adaptive_guard_probe_py, m)?)?;
    Ok(())
}
