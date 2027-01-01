# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Backward-compatibility re-export shim for ``b12x.moe._shared.p8.bvt.runtime``."""

from __future__ import annotations

import sys as _sys

from b12x.moe._shared.p8.bvt import runtime as _canonical

_sys.modules[__name__] = _canonical
