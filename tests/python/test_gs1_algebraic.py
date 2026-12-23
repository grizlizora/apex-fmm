# SPDX-License-Identifier: MIT
"""GS-1 & GS-5 Python Oracles: SymPy exact proofs, 3.47M Barrett via PyO3, PyTorch custom op & DLPack."""

from __future__ import annotations

import pytest
import torch

from apex_fmm import _apex_fmm_rs as rs
from apex_fmm.sympy_oracle import prove_ks_1lvl_symbolic, prove_ks_2lvl_kronecker_symbolic
from apex_fmm.torch_ops import apex_matmul, complex128_ozaki_matmul


def test_sympy_ks_1lvl_and_2lvl_exact_identities() -> None:
    proof = prove_ks_1lvl_symbolic()
    assert proof["exact_1lvl"] is True
    assert proof["mults_1lvl"] == 7
    assert proof["adds_1lvl"] == 12
    assert proof["mults_2lvl"] == 49
    assert proof["adds_2lvl"] == 132
    assert proof["max_l1_2lvl"] == 4
    assert proof["fp16_exact_sum_bound"] == 500
    assert prove_ks_2lvl_kronecker_symbolic() is True


def test_barrett_exhaustive_via_pyo3_zero_errors() -> None:
    tested, errors = rs.verify_barrett_exhaustive()
    assert tested == 3_473_408
    assert errors == 0


def test_torch_custom_op_and_dlpack_roundtrip() -> None:
    torch.manual_seed(42)
    a = torch.randn((24, 28), dtype=torch.float64)
    b = torch.randn((28, 20), dtype=torch.float64)
    ref = torch.matmul(a, b)
    got_op = torch.ops.apex_fmm.matmul(a, b, "ozaki_ks_wrap")
    rel_err = float(torch.linalg.norm(got_op - ref) / torch.linalg.norm(ref))
    assert rel_err < 1e-14
    assert got_op.shape == ref.shape
    assert got_op.dtype == torch.float64

    # Contract validation: mismatched inner dims must raise ValueError.
    with pytest.raises(ValueError):
        apex_matmul(torch.randn((8, 7), dtype=torch.float64), torch.randn((9, 8), dtype=torch.float64))


def test_quantum_complex128_unitary_exactness() -> None:
    torch.manual_seed(7)
    a = torch.complex(torch.randn((16, 16), dtype=torch.float64), torch.randn((16, 16), dtype=torch.float64))
    b = torch.complex(torch.randn((16, 16), dtype=torch.float64), torch.randn((16, 16), dtype=torch.float64))
    ref = torch.matmul(a, b)
    got, tel = complex128_ozaki_matmul(a, b)
    rel_err = float(torch.linalg.norm(got - ref) / torch.linalg.norm(ref))
    assert rel_err < 1e-14
    assert tel["freivalds_initial_passed"] is True
    assert tel["freivalds_passed"] is True
    assert tel["freivalds_repaired_rows"] == 0
