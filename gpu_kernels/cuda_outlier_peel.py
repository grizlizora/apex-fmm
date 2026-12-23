# SPDX-License-Identifier: MIT
"""GPU FP64 Warp `__ballot_sync` Outlier Split + Warning-Free Sparse Accumulator (`W3`, `M4`)."""

from __future__ import annotations

import ctypes

import torch


def gpu_zero_regret_outlier_split_f64(
    lib: ctypes.CDLL, x: torch.Tensor, max_out_frac: float = 0.02
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, int]:
    """Run fused 1-scalar Zero-Regret probe (0 full-matrix `.abs()` copy) + warp `__ballot_sync`."""
    n = x.numel()
    stride = max(1, n // 4096)
    sample = x.reshape(-1)[::stride].abs()
    q95 = torch.quantile(sample, 0.95)
    # Single-pass infinity norm (0 full-matrix copy) fused with q95 into ONE scalar sync (`W3`).
    g_max = torch.linalg.vector_norm(x.reshape(-1), ord=float("inf"))
    tau_t = torch.where((q95 > 0.0) & (g_max > 12.0 * q95), 2.0 * q95, torch.zeros_like(q95))
    tau = float(tau_t.item())
    if tau <= 0.0:
        return x, None, None, 0

    max_out = max(64, int(n * max_out_frac))
    xc = x.contiguous()
    smooth = torch.empty_like(xc)
    out_val = torch.empty(max_out, dtype=torch.float64, device=x.device)
    out_idx = torch.empty(max_out, dtype=torch.int32, device=x.device)
    gnnz = torch.zeros(1, dtype=torch.int32, device=x.device)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    lib.launch_warp_ballot_outlier_split_f64(
        xc.data_ptr(), smooth.data_ptr(), out_val.data_ptr(), out_idx.data_ptr(),
        gnnz.data_ptr(), n, tau, max_out, stream,
    )
    nnz = int(gnnz.item())
    if nnz == 0 or nnz > max_out:
        return x, None, None, 0
    return smooth, out_val[:nnz], out_idx[:nnz], nnz


def accumulate_gpu_sparse_outliers_f64(
    c_out: torch.Tensor,
    a_val: torch.Tensor | None, a_idx: torch.Tensor | None, b_full: torch.Tensor,
    a_smooth: torch.Tensor, b_val: torch.Tensor | None, b_idx: torch.Tensor | None,
) -> None:
    """Exact warning-free GPU outlier accumulation via chunked `index_add_` (0 `torch.sparse` warnings)."""
    _, k = a_smooth.shape
    n = b_full.shape[1]
    if a_val is not None and a_idx is not None and a_val.numel() > 0:
        idx64 = a_idx.to(torch.int64)
        rows, cols = idx64 // k, idx64 % k
        for i in range(0, a_val.numel(), 256):
            c_out.index_add_(0, rows[i : i + 256], a_val[i : i + 256, None] * b_full.index_select(0, cols[i : i + 256]))
    if b_val is not None and b_idx is not None and b_val.numel() > 0:
        idx64 = b_idx.to(torch.int64)
        rows, cols = idx64 // n, idx64 % n
        for i in range(0, b_val.numel(), 256):
            c_out.index_add_(1, cols[i : i + 256], a_smooth.index_select(1, rows[i : i + 256]) * b_val[None, i : i + 256])
