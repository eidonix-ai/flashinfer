# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Backward-compatibility re-export shim for ``b12x.moe._shared.p8.bvt``."""

from __future__ import annotations

from b12x.moe._shared.p8 import bvt as _canonical

__all__ = list(_canonical.__all__)


def __getattr__(name: str):
    return getattr(_canonical, name)
