# SPDX-License-Identifier: MIT
"""APEX-FMM: Pure Zero-Copy Fast Matrix Multiplication (w -> 2) on Real GPUs & TPUs."""

from apex_fmm.capabilities import build_capabilities
from apex_fmm.contracts import AblationFlags, BenchRecord, DeviceInfo, detect_device
from apex_fmm.torch_ops import apex_matmul, complex128_ozaki_matmul

matmul = apex_matmul

__all__ = [
    "AblationFlags",
    "BenchRecord",
    "DeviceInfo",
    "apex_matmul",
    "build_capabilities",
    "complex128_ozaki_matmul",
    "detect_device",
    "matmul",
]
