# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Kunlunxin vendor override for ``linalg_solve``.

The generic implementation is a single fused Triton kernel (LU +
substitution) whose masked row copies/updates are miscompiled on the XPU
backend (the two per-loop masks collapse into one, so only column 0 of each
row is written and the solution is wrong / NaN for small matrices).  Reuse
the vendor LU factor and LU solve primitives, which are validated on this
backend.
"""

import logging

import torch

from .linalg_lu_factor import _linalg_lu_factor
from .linalg_lu_solve import linalg_lu_solve

logger = logging.getLogger(__name__)


def linalg_solve(A, B, *, left=True):
    logger.debug("GEMS_KUNLUNXIN LINALG_SOLVE")
    if not left:
        raise NotImplementedError("right=True (XA = B) is not yet supported")
    assert A.dtype in (
        torch.float32,
        torch.float64,
    ), f"linalg_solve requires float32/float64, got {A.dtype}"
    if A.ndim < 2 or B.ndim < 2:
        raise ValueError("A and B must be at least 2D")
    if A.shape[-1] != A.shape[-2]:
        raise ValueError("A must be a square matrix")
    n = A.shape[-1]
    if B.shape[-2] != n:
        raise ValueError("B must have compatible dimensions with A")
    if A.numel() == 0 or B.numel() == 0:
        return B.clone()

    lu, pivots = _linalg_lu_factor(A, True)
    return linalg_lu_solve(lu, pivots, B.contiguous())
