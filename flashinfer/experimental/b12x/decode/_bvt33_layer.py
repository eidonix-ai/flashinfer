# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Backward-compatibility re-export shim for ``b12x.decode._bvt_layer``."""

from __future__ import annotations

import sys as _sys

from . import _bvt_layer as _canonical

_sys.modules[__name__] = _canonical
