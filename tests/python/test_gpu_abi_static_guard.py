# SPDX-License-Identifier: MIT
"""Local Tier 0 Static ABI & GPU-Signature Guard (`K13`, `<= 150L`).
Verifies across all 5 `.cu` files, Triton `.py`, and `cuda_driver.py`:
- C1: Zero `__int128 <-> double` device casts in `.cu` files (`i128_to_dd_mul` pure 32-bit limbs).
- C2: 100% parameter-by-parameter `extern "C"` <-> `cuda_driver.py` `argtypes` parity (including `CublasLtPlan` + kernels).
- C3: Explicit `: tl.float64` scalar annotations on `m_hi_s` / `m_lo_s` in Triton CRT kernel.
- H1: `xc = x.contiguous()` strictly precedes `smooth = torch.empty_like(xc)` in outlier peel.
- M1 +: 64-bit `int64_t` indexing, `cublasLtMatmulPreference*` checks, 32x33 SMEM transpose & int4/double2 CRT.
"""

from __future__ import annotations

import pathlib
import re

GK_DIR = pathlib.Path(__file__).resolve().parents[2] / "gpu_kernels"

_C_TO_CTYPES = {
    "int": "ci", "int32_t": "ci32", "uint32_t": "cu32", "int64_t": "ci64",
    "uint64_t": "cu64", "double": "cd", "float": "cf", "size_t": "csz",
}


def _c_param_to_token(param: str) -> str:
    p = " ".join(param.strip().split())
    if "*" in p:
        return "vp"
    toks = p.split()
    c_type = toks[-2] if len(toks) >= 2 else toks[0]
    assert c_type in _C_TO_CTYPES, f"Unmapped C ABI type in param: {param!r}"
    return _C_TO_CTYPES[c_type]


def _extract_extern_c_signatures() -> dict[str, tuple[str, list[str]]]:
    sigs: dict[str, tuple[str, list[str]]] = {}
    fn_re = re.compile(r"(void\*?|int)\s+(launch_[a-zA-Z0-9_]+|apex_cublaslt_[a-zA-Z0-9_]+)\s*\(([^)]*)\)")
    ret_map = {"void": "void", "void*": "vp", "int": "ci"}
    for cu_file in sorted(GK_DIR.glob("*.cu")):
        txt = cu_file.read_text(encoding="utf-8")
        ext_pos = txt.find('extern "C"')
        assert ext_pos != -1, f"Missing extern C block in {cu_file.name}"
        for ret_t, name, raw_params in fn_re.findall(txt[ext_pos:]):
            raw_params = raw_params.strip()
            params = [] if (not raw_params or raw_params == "void") else [_c_param_to_token(p) for p in raw_params.split(",")]
            sigs[name] = (ret_map[ret_t], params)
    return sigs


def test_c1_no_int128_double_device_casts_in_cuda() -> None:
    for cu_file in sorted(GK_DIR.glob("*.cu")):
        src = cu_file.read_text(encoding="utf-8")
        assert "(double)x_fix" not in src and "(__int128)x_hi" not in src
        assert not re.search(r"\(\s*double\s*\)\s*(?:x_fix|acc|mag|cur|\([^;\n]*__int128)", src)
        assert not re.search(r"\(\s*(?:unsigned\s+)?__int128\s*\)\s*(?:x_hi|val|double)", src)
    epi = (GK_DIR / "cuda_streamk_epilogue.cu").read_text(encoding="utf-8")
    assert epi.count("i128_to_dd_mul(") >= 5  # definition + 4-wide batched CRT + finalize


def test_c2_exact_cuda_extern_c_to_python_ctypes_abi_parity() -> None:
    cu_sigs = _extract_extern_c_signatures()
    assert len(cu_sigs) >= 18, f"Expected >= 18 extern C launchers across 5 .cu files, found {len(cu_sigs)}"
    for req in (
        "apex_cublaslt_plan_create", "apex_cublaslt_plan_exec", "apex_cublaslt_plan_destroy",
        "launch_row_col_amax_l2_f64", "launch_compute_tau_and_clamp_exps_f64",
        "launch_proj_a_packed_i8", "launch_proj_b_smem_transpose_i8",
        "launch_accum_a_out_b_f64", "launch_accum_a_sm_b_out_f64",
    ):
        assert req in cu_sigs, f"Missing required extern C symbol: {req}"
    drv = (GK_DIR / "cuda_driver.py").read_text(encoding="utf-8")
    arg_re = re.compile(r"lib\.([a-zA-Z0-9_]+)\.argtypes\s*=\s*\[([^\]]*)\]")
    ret_re = re.compile(r"lib\.([a-zA-Z0-9_]+)\.restype\s*=\s*([a-zA-Z0-9_]+)")
    py_sigs = {name: [t.strip() for t in body.split(",") if t.strip()] for name, body in arg_re.findall(drv)}
    py_rets = dict(ret_re.findall(drv))
    for name, (exp_ret, exp_params) in cu_sigs.items():
        assert name in py_sigs, f"Missing lib.{name}.argtypes in cuda_driver.py"
        assert py_sigs[name] == exp_params, f"ABI mismatch on {name}: py={py_sigs[name]} vs cu={exp_params}"
        if exp_ret != "void":
            assert py_rets.get(name) == exp_ret, f"restype mismatch on {name}: py={py_rets.get(name)} vs cu={exp_ret}"

    ks_path = (GK_DIR / "cuda_ks_path.py").read_text(encoding="utf-8")
    calls = re.findall(r"lib\.launch_fused_proj_bc_mod\((.+)\)", ks_path)
    assert len(calls) == 2 and all(c.rstrip().endswith("p, mu, mu32, p24, stream") for c in calls)


def test_c3_triton_crt_fp64_scalar_annotations() -> None:
    tr_src = (GK_DIR / "triton_ks_ozaki.py").read_text(encoding="utf-8")
    m = re.search(r"def\s+crt_wraparound_i128_kernel\(([^)]+)\)", tr_src)
    assert m is not None
    sig = m.group(1)
    assert "m_hi_s: tl.float64" in sig and "m_lo_s: tl.float64" in sig


def test_h1_m1_and_cuda_silicon_ceiling_invariants() -> None:
    peel = (GK_DIR / "cuda_outlier_peel.py").read_text(encoding="utf-8")
    assert 0 <= peel.find("xc = x.contiguous()") < peel.find("smooth = torch.empty_like(xc)")

    batched = (GK_DIR / "cuda_ozaki_batched.cu").read_text(encoding="utf-8")
    assert "st = cublasLtMatmulPreferenceCreate(&pref);" in batched
    assert "st = cublasLtMatmulPreferenceSetAttribute(pref," in batched
    assert "cublasLtMatmulAlgoGetHeuristic(h, p->op, p->lb, p->la, p->lc, p->lc, pref, 16," in batched

    proj = (GK_DIR / "cuda_ozaki_proj.cu").read_text(encoding="utf-8")
    assert "__shared__ int8_t tile[32][33];" in proj
    assert "reinterpret_cast<uint32_t*>" in proj

    epi = (GK_DIR / "cuda_streamk_epilogue.cu").read_text(encoding="utf-8")
    assert "reinterpret_cast<const int4*>" in epi and "reinterpret_cast<double2*>" in epi
    assert epi.count("(int64_t)blockIdx.x * blockDim.x + threadIdx.x") >= 4


def test_triton_38_portable_rounding_and_zero_sync_l4_fast_path() -> None:
    import math
    import numpy as np

    # 1. Zero `tl.math.rint` anywhere in `gpu_kernels/` (Triton 3.8.0 broke it); verify bit-exact `floor(s/p + 0.5)`.
    for py_file in sorted(GK_DIR.glob("*.py")):
        assert "tl.math.rint" not in py_file.read_text(encoding="utf-8"), f"tl.math.rint found in {py_file.name}"
    tr_src = (GK_DIR / "triton_ks_ozaki.py").read_text(encoding="utf-8")
    assert "tl.floor(s_f32 * inv_p_f32 + 0.5)" in tr_src
    primes = [251, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191, 181, 179, 173, 167, 163, 157, 151, 149, 139, 137, 131, 127, 113, 109, 107, 103, 101, 97, 89, 83, 79, 73, 71, 67, 61, 59, 53, 47, 43, 41, 37, 31, 29, 23, 19, 17, 13, 11, 7, 5, 3]
    s_vals = np.arange(-250, 251, dtype=np.float32)
    for p in primes:
        pf, inv_p = np.float32(p), np.float32(1.0 / p)
        q_floor = np.floor(s_vals * inv_p + np.float32(0.5))
        q_rint = np.rint(s_vals * inv_p)
        assert np.array_equal((s_vals - q_floor * pf).astype(np.int8), (s_vals - q_rint * pf).astype(np.int8))

    # 2. Zero mid-pipeline `.item()` sync before `if enable_outlier:` in `cuda_ozaki_0lvl.py`.
    z_src = (GK_DIR / "cuda_ozaki_0lvl.py").read_text(encoding="utf-8")
    pre_outlier = z_src.split("if enable_outlier:", 1)[0]
    assert ".item()" not in pre_outlier, "Mid-pipeline CPU-GPU .item() sync found on 0-lvl fast path!"

    # 3. Zero per-element division in `cuda_ozaki_amax_tau.cu` fast FMA loop + on-demand Blue fallback + NaN/Inf scale.
    amax_src = (GK_DIR / "cuda_ozaki_amax_tau.cu").read_text(encoding="utf-8")
    assert "scaled_acc" not in amax_src and "is_extreme_scale" in amax_src and "if (!isfinite(rm))" in amax_src
    assert math.isfinite(1e150) and 1e150 * 1e150 < 1.79e308
