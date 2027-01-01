# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-CuTeDSL SM120/SM121 BVT (E4M3 pair-LUT, single-plane and dual-plane Vernier) MoE runtime."""

from __future__ import annotations

import importlib

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Canonical BVT names
    "BVT_COMPILE_VERSION": (
        "b12x.moe._shared.p8.bvt.runtime",
        "BVT_COMPILE_VERSION",
    ),
    "BVT_PROGRAM_FACTORY": (
        "b12x.moe._shared.p8.bvt.runtime",
        "BVT_PROGRAM_FACTORY",
    ),
    "BvtCompiledPrograms": (
        "b12x.moe._shared.p8.bvt.runtime",
        "BvtCompiledPrograms",
    ),
    "BvtNativeTPMoE": (
        "b12x.moe._shared.p8.bvt.runtime",
        "BvtNativeTPMoE",
    ),
    "BvtProgramSpec": (
        "b12x.moe._shared.p8.bvt.runtime",
        "BvtProgramSpec",
    ),
    "bvt_capacity_scratch_nbytes": (
        "b12x.moe._shared.p8.bvt.runtime",
        "bvt_capacity_scratch_nbytes",
    ),
    "compile_bvt_programs": (
        "b12x.moe._shared.p8.bvt.runtime",
        "compile_bvt_programs",
    ),
    "BVT_ARMS": ("b12x.moe._shared.p8.bvt.tuning", "BVT_ARMS"),
    "BVT_BACKEND": ("b12x.moe._shared.p8.bvt.tuning", "BVT_BACKEND"),
    "BVT_M16_W2_SCHEDULES": (
        "b12x.moe._shared.p8.bvt.tuning",
        "BVT_M16_W2_SCHEDULES",
    ),
    "BVT_TUNING": ("b12x.moe._shared.p8.bvt.tuning", "BVT_TUNING"),
    "BvtLaunchConfig": ("b12x.moe._shared.p8.bvt.tuning", "BvtLaunchConfig"),
    "BvtQuery": ("b12x.moe._shared.p8.bvt.tuning", "BvtQuery"),
    "bvt_chunk_tokens": ("b12x.moe._shared.p8.bvt.tuning", "bvt_chunk_tokens"),
    "bvt_launch_spec": ("b12x.moe._shared.p8.bvt.tuning", "bvt_launch_spec"),
    "BvtDecW1N8FusedSiluKernel": (
        "b12x.moe._shared.p8.bvt.kernels_decode",
        "BvtDecW1N8FusedSiluKernel",
    ),
    "BvtDecW1N16FusedSiluKernel": (
        "b12x.moe._shared.p8.bvt.kernels_decode",
        "BvtDecW1N16FusedSiluKernel",
    ),
    "BvtDecW1N16SplitKKernel": (
        "b12x.moe._shared.p8.bvt.kernels_decode",
        "BvtDecW1N16SplitKKernel",
    ),
    "BvtDecW1SplitKReduceKernel": (
        "b12x.moe._shared.p8.bvt.kernels_decode",
        "BvtDecW1SplitKReduceKernel",
    ),
    "BvtDecW2FusedH128Kernel": (
        "b12x.moe._shared.p8.bvt.kernels_decode",
        "BvtDecW2FusedH128Kernel",
    ),
    "BvtM16W1Fused4WarpKernel": (
        "b12x.moe._shared.p8.bvt.kernels_decode",
        "BvtM16W1Fused4WarpKernel",
    ),
    "BvtM16W1Fused8WarpKernel": (
        "b12x.moe._shared.p8.bvt.kernels_decode",
        "BvtM16W1Fused8WarpKernel",
    ),
    "BvtM16W2Kernel": (
        "b12x.moe._shared.p8.bvt.kernels_decode",
        "BvtM16W2Kernel",
    ),
    "BvtWsFc1M128SiluKernel": (
        "b12x.moe._shared.p8.bvt.kernels_prefill",
        "BvtWsFc1M128SiluKernel",
    ),
    "BvtWsFc2M128Kernel": (
        "b12x.moe._shared.p8.bvt.kernels_prefill",
        "BvtWsFc2M128Kernel",
    ),
    "BvtZeroF32Kernel": (
        "b12x.moe._shared.p8.bvt.kernels_prefill",
        "BvtZeroF32Kernel",
    ),
    "BvtZeroBf16Kernel": (
        "b12x.moe._shared.p8.bvt.kernels_prefill",
        "BvtZeroBf16Kernel",
    ),
    "BvtCastF32ToBf16Kernel": (
        "b12x.moe._shared.p8.bvt.kernels_prefill",
        "BvtCastF32ToBf16Kernel",
    ),
    # Backward-compatible BVT33 aliases
    "BVT33_COMPILE_VERSION": (
        "b12x.moe._shared.p8.bvt.runtime",
        "BVT33_COMPILE_VERSION",
    ),
    "BVT33_PROGRAM_FACTORY": (
        "b12x.moe._shared.p8.bvt.runtime",
        "BVT33_PROGRAM_FACTORY",
    ),
    "Bvt33CompiledPrograms": (
        "b12x.moe._shared.p8.bvt.runtime",
        "Bvt33CompiledPrograms",
    ),
    "Bvt33Pair8kNativeTPMoE": (
        "b12x.moe._shared.p8.bvt.runtime",
        "Bvt33Pair8kNativeTPMoE",
    ),
    "Bvt33ProgramSpec": (
        "b12x.moe._shared.p8.bvt.runtime",
        "Bvt33ProgramSpec",
    ),
    "bvt33_capacity_scratch_nbytes": (
        "b12x.moe._shared.p8.bvt.runtime",
        "bvt33_capacity_scratch_nbytes",
    ),
    "compile_bvt33_programs": (
        "b12x.moe._shared.p8.bvt.runtime",
        "compile_bvt33_programs",
    ),
    "BVT33_ARMS": ("b12x.moe._shared.p8.bvt.tuning", "BVT33_ARMS"),
    "BVT33_BACKEND": ("b12x.moe._shared.p8.bvt.tuning", "BVT33_BACKEND"),
    "BVT33_M16_W2_SCHEDULES": (
        "b12x.moe._shared.p8.bvt.tuning",
        "BVT33_M16_W2_SCHEDULES",
    ),
    "BVT33_TUNING": ("b12x.moe._shared.p8.bvt.tuning", "BVT33_TUNING"),
    "Bvt33LaunchConfig": ("b12x.moe._shared.p8.bvt.tuning", "Bvt33LaunchConfig"),
    "Bvt33Query": ("b12x.moe._shared.p8.bvt.tuning", "Bvt33Query"),
    "bvt33_launch_spec": ("b12x.moe._shared.p8.bvt.tuning", "bvt33_launch_spec"),
}


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


__all__ = list(_LAZY_EXPORTS)
