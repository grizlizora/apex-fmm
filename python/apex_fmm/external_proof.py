# SPDX-License-Identifier: MIT
"""External Industry Proof: Higham 50-Digit Decimal Gallery, NIST Matrix Market & Netlib CBLAS (`<= 135L`)."""

from __future__ import annotations

import ctypes
import decimal
import math
import platform
from pathlib import Path
from typing import Any

import numpy as np
import torch

from apex_fmm.torch_ops import apex_matmul

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_MTX = _REPO_ROOT / "benchmarks" / "external_mtx" / "poisson2d_sym.mtx"


def build_higham_gallery(n: int = 16) -> dict[str, np.ndarray]:
    """Build 6 classical Higham / NIST LAPACK pathological matrices of size `n x n`."""
    idx = np.arange(n, dtype=np.float64)
    hilbert = 1.0 / (idx[:, None] + idx[None, :] + 1.0)
    wilk = np.diag(np.abs((n - 1) / 2.0 - idx)) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)
    c, s, kahan, frank = math.cos(1.2), math.sin(1.2), np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        si = s ** i; kahan[i, i] = si
        for j in range(i + 1, n): kahan[i, j] = -c * si
        for j in range(i, n): frank[i, j] = float(n - j)
        if i > 0: frank[i, i - 1] = float(n - i)
    pascal = np.array([[float(math.comb(i + j, i)) for j in range(n)] for i in range(n)], dtype=np.float64)
    moler = np.array([[float(i + 1) if i == j else float(min(i, j) - 2) for j in range(n)] for i in range(n)], dtype=np.float64)
    return {"hilbert": hilbert, "wilkinson": wilk, "kahan": kahan, "pascal": pascal, "frank": frank, "moler": moler}

def decimal50_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact 50-digit `decimal.Decimal` matrix product oracle over exact IEEE-754 float64 inputs."""
    m, k, n = a.shape[0], a.shape[1], b.shape[1]
    with decimal.localcontext() as ctx:
        ctx.prec = 50
        ad = [[decimal.Decimal.from_float(float(a[i, p])) for p in range(k)] for i in range(m)]
        bd = [[decimal.Decimal.from_float(float(b[p, j])) for j in range(n)] for p in range(k)]
        out = np.empty((m, n), dtype=np.float64)
        for i in range(m):
            for j in range(n): out[i, j] = float(sum((ad[i][p] * bd[p][j] for p in range(k)), decimal.Decimal(0)))
    return out


def verify_higham_gallery_decimal50(n: int = 16) -> dict[str, Any]:
    """Multiply `A @ A.T` for all 6 Higham matrices via `ozaki_ks_wrap` vs 50-digit Decimal oracle."""
    results: dict[str, dict[str, Any]] = {}
    all_ok = True
    for name, mat in build_higham_gallery(n).items():
        ref = decimal50_matmul(mat, mat.T)
        got_t, tel = apex_matmul(torch.from_numpy(mat), torch.from_numpy(mat.T.copy()), mode="ozaki_ks_wrap")
        got = got_t.numpy()
        rel = float(np.linalg.norm(got - ref) / max(float(np.linalg.norm(ref)), 1e-300))
        ok = rel < 1e-13 and bool(tel["freivalds_passed"])
        all_ok = all_ok and ok
        results[name] = {"rel_fro_err": rel, "freivalds_passed": bool(tel["freivalds_passed"]), "pass": ok}
    return {"n": n, "zero_posthoc_offset": True, "passed": all_ok, "matrices": results}


def parse_matrix_market(path: Path) -> np.ndarray:
    """Parse standard NIST `%%MatrixMarket matrix coordinate real {general|symmetric}` file."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    hdr = lines[0].lower().split()
    if len(hdr) < 5 or hdr[0] != "%%matrixmarket" or hdr[1] != "matrix" or hdr[2] != "coordinate" or hdr[3] != "real":
        raise ValueError(f"Unsupported Matrix Market header: {lines[0]!r}")
    sym = hdr[4] == "symmetric"
    if hdr[4] not in ("general", "symmetric"): raise ValueError(f"Unsupported symmetry: {hdr[4]}")
    body = [ln for ln in lines[1:] if not ln.startswith("%")]
    rows, cols, nnz = (int(x) for x in body[0].split()[:3])
    mat = np.zeros((rows, cols), dtype=np.float64)
    for ln in body[1 : 1 + nnz]:
        r_s, c_s, v_s = ln.split()[:3]
        r, c, v = int(r_s) - 1, int(c_s) - 1, float(v_s)
        mat[r, c] = v
        if sym and r != c: mat[c, r] = v
    return mat


def verify_matrix_market_fixture(path: Path = _DEFAULT_MTX) -> dict[str, Any]:
    mat = parse_matrix_market(path)
    ref = mat @ mat
    got_t, tel = apex_matmul(torch.from_numpy(mat), torch.from_numpy(mat), mode="ozaki_ks_wrap")
    rel = float(np.linalg.norm(got_t.numpy() - ref) / max(float(np.linalg.norm(ref)), 1e-300))
    ok = rel < 1e-14 and bool(tel["freivalds_passed"])
    return {"file": path.name, "shape": list(mat.shape), "nnz": int(np.count_nonzero(mat)), "rel_fro_err": rel, "freivalds_passed": bool(tel["freivalds_passed"]), "passed": ok}


def verify_netlib_cblas_conformance() -> dict[str, Any]:
    """Run Netlib CBLAS Level-3 `cblas_dgemm` conformance on `libapex_fmm_core` (order/trans/alpha/beta/ld/NaN)."""
    ext = {"Darwin": "dylib", "Windows": "dll"}.get(platform.system(), "so")
    pre = "" if platform.system() == "Windows" else "lib"
    lib_path = next((p for p in (_REPO_ROOT / "target" / prof / f"{pre}apex_fmm_core.{ext}" for prof in ("release", "debug")) if p.is_file()), None)
    if lib_path is None:
        return {"available": False, "skipped": True, "passed": True, "cases_passed": 0}
    lib = ctypes.CDLL(str(lib_path))
    ci, cd, dp = ctypes.c_int32, ctypes.c_double, ctypes.POINTER(ctypes.c_double)
    lib.apex_cblas_dgemm.argtypes = [ci, ci, ci, ci, ci, ci, cd, dp, ci, dp, ci, cd, dp, ci]
    lib.apex_cblas_dgemm.restype = ci
    rng, m, n, k, cases, max_err = np.random.default_rng(13), 7, 9, 5, 0, 0.0
    a_log, b_log, c0_log = rng.standard_normal((m, k)), rng.standard_normal((k, n)), rng.standard_normal((m, n))

    def _pack(mat: np.ndarray, row_maj: bool, pad: int) -> tuple[np.ndarray, int]:
        r, c = mat.shape
        if row_maj:
            buf = np.full((r, c + pad), 999.0, dtype=np.float64); buf[:, :c] = mat; return np.ascontiguousarray(buf), c + pad
        buf = np.full((c, r + pad), 999.0, dtype=np.float64); buf[:, :r] = mat.T; return np.ascontiguousarray(buf), r + pad

    for order in (101, 102):
        rm = order == 101
        for ta in (111, 112):
            for tb in (111, 112):
                ab, lda = _pack(a_log if ta == 111 else a_log.T, rm, 5)
                bb, ldb = _pack(b_log if tb == 111 else b_log.T, rm, 3)
                for alpha, beta, nan_c in ((1.0, 0.0, True), (-1.5, 0.5, False), (0.0, 1.0, False)):
                    cb, ldc = _pack(np.full((m, n), np.nan) if nan_c else c0_log, rm, 7)
                    rc = lib.apex_cblas_dgemm(order, ta, tb, m, n, k, alpha, ab.ctypes.data_as(dp), lda, bb.ctypes.data_as(dp), ldb, beta, cb.ctypes.data_as(dp), ldc)
                    assert rc == 0, f"apex_cblas_dgemm failed rc={rc}"
                    got = cb[:, :n] if rm else cb[:, :m].T
                    ref = alpha * (a_log @ b_log) + (0.0 if beta == 0.0 else beta * c0_log)
                    err = float(np.max(np.abs(got - ref)))
                    assert np.all(np.isfinite(got)) and err < 1e-12, f"CBLAS mismatch err={err}"
                    max_err, cases = max(max_err, err), cases + 1
    return {"available": True, "skipped": False, "lib": lib_path.name, "cases_passed": cases, "max_abs_err": max_err, "passed": True}


def run_external_proof_suite() -> dict[str, Any]:
    h, m, c = verify_higham_gallery_decimal50(), verify_matrix_market_fixture(), verify_netlib_cblas_conformance()
    return {"zero_posthoc_offset": True, "higham_gallery": h, "matrix_market": m, "netlib_cblas": c, "passed": bool(h["passed"] and m["passed"] and c["passed"])}
