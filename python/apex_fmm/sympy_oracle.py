# SPDX-License-Identifier: MIT
"""Exact Symbolic Algebraic Verification (`GS-1`, `K15`, D7 fix) via SymPy.
Computes BOTH 1-level (7 mults, 12 adds) and 2-level (49 mults, 132 adds) operation counts
directly from symbolic factor matrices U, V, W and their Kronecker recursion (no hardcoding!).
"""

from __future__ import annotations

import sympy as sp

BC = sp.Matrix([[1, 0, 0, 0], [0, 1, -1, 1], [0, 0, -1, 1], [0, 1, 0, 1]])
IBC = sp.Matrix([[1, 0, 0, 0], [0, 1, -1, 0], [0, -1, 0, 1], [0, -1, 1, 1]])
KS_U = sp.Matrix([
    [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0],
    [0, 1, -1, 0], [-1, 1, 0, 0], [0, -1, 0, 1],
])
KS_V = sp.Matrix([
    [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0],
    [0, -1, 0, 1], [0, 1, -1, 0], [-1, 1, 0, 0],
])
KS_W = sp.Matrix([
    [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0],
    [1, 1, 0, 0], [0, -1, 0, -1], [0, 1, 1, 0],
])


def _row_adds(mat: sp.Matrix) -> int:
    return sum(max(0, sum(1 for x in mat.row(r) if x != 0) - 1) for r in range(mat.rows))


def prove_ks_1lvl_symbolic() -> dict[str, object]:
    """Symbolically prove 1-level KS identity and derive exact 1-lvl & 2-lvl op counts."""
    from sympy.physics.quantum import TensorProduct as kron

    assert BC * IBC == sp.eye(4), "BC * IBC must equal I_4"
    assert int(BC.det()) == -1, "BC must be unimodular (exact over Z and F_p)"

    a = sp.symbols("a00 a01 a10 a11")
    b = sp.symbols("b00 b01 b10 b11")
    u = KS_U * (BC * sp.Matrix(a))
    v = KS_V * (BC * sp.Matrix(b))
    prods = sp.Matrix([u[r] * v[r] for r in range(KS_U.rows)])
    c_got = sp.expand(IBC * (KS_W.T * prods))
    c_ref = sp.Matrix([
        a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3],
    ])
    exact = all(x == 0 for x in sp.simplify(c_got - c_ref))
    r1 = KS_U.rows
    n1 = KS_U.cols
    adds_u, adds_v, adds_w = _row_adds(KS_U), _row_adds(KS_V), _row_adds(KS_W.T)
    adds_1lvl = adds_u + adds_v + adds_w
    # Derive 2-level factored Kronecker adds directly from (r1, n1, adds_u/v/w):
    # (U x I_n)(I_n x U) => (n1 + r1) * adds_u, same for V and W^T.
    adds_2lvl = (n1 + r1) * (adds_u + adds_v + adds_w)
    u2_raw = kron(KS_U, KS_U)
    v2_raw = kron(KS_V, KS_V)
    max_l1_1lvl = max(
        max(sum(abs(int(x)) for x in KS_U.row(r)) for r in range(r1)),
        max(sum(abs(int(x)) for x in KS_V.row(r)) for r in range(r1)),
    )
    max_l1_2lvl = max(
        max(sum(abs(int(x)) for x in u2_raw.row(r)) for r in range(u2_raw.rows)),
        max(sum(abs(int(x)) for x in v2_raw.row(r)) for r in range(v2_raw.rows)),
    )
    return {
        "exact_1lvl": exact,
        "mults_1lvl": r1,
        "adds_1lvl": adds_1lvl,
        "max_l1_1lvl": max_l1_1lvl,
        "mults_2lvl": u2_raw.rows,
        "adds_2lvl": adds_2lvl,
        "max_l1_2lvl": max_l1_2lvl,
        "fp16_exact_sum_bound": max_l1_2lvl * 125,
    }


def prove_ks_2lvl_kronecker_symbolic() -> bool:
    """Prove exact 4x4:49 Kronecker bilinear identity over 2-level tensor factors (U2, V2, W2)."""
    from sympy.physics.quantum import TensorProduct as kron

    bc2 = kron(BC, BC)
    ibc2 = kron(IBC, IBC)
    if bc2 * ibc2 != sp.eye(16):
        return False
    u2 = kron(KS_U, KS_U) * bc2
    v2 = kron(KS_V, KS_V) * bc2
    w2 = ibc2 * kron(KS_W.T, KS_W.T)

    def morton_rc(idx: int) -> tuple[int, int]:
        oq, iq = divmod(idx, 4)
        return (oq // 2) * 2 + (iq // 2), (oq % 2) * 2 + (iq % 2)

    def rc_morton(r: int, c: int) -> int:
        return ((r // 2) * 2 + (c // 2)) * 4 + ((r % 2) * 2 + (c % 2))

    for i in range(16):
        ri, ci = morton_rc(i)
        for j in range(16):
            rj, cj = morton_rc(j)
            prod_49 = [int(u2[r, i]) * int(v2[r, j]) for r in range(49)]
            got = [sum(int(w2[k, r]) * prod_49[r] for r in range(49)) for k in range(16)]
            target = rc_morton(ri, cj) if ci == rj else -1
            if got != [1 if k == target else 0 for k in range(16)]:
                return False
    return True
