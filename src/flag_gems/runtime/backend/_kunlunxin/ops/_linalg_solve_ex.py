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

"""Kunlunxin override for ``aten::_linalg_solve_ex``.

The generic fused kernel does not produce the packed L column correctly on
this backend, so every solve result is wrong.  The tree-local
``_lu_with_info`` operator (the Triton panel LU shared with
``linalg_lu_factor``, plus its info scan) produces the packed factors, pivots
and info on the device, and the tree-local ``linalg_lu_solve`` handles the
triangular substitutions, so the override composes those two operators.

Complex inputs keep the generic implementation: the Triton factorization only
takes the real dtypes.
"""

import logging
import math

import torch

from flag_gems.ops._linalg_solve_ex import _TRITON_DTYPES, _check_solve_ex_args
from flag_gems.ops._linalg_solve_ex import _linalg_solve_ex as _generic_linalg_solve_ex
from flag_gems.ops._linalg_solve_ex import _raise_singular

from ._lu_with_info import _lu_with_info
from .linalg_lu_solve import linalg_lu_solve

logger = logging.getLogger(__name__)


def _linalg_solve_ex(A, B, *, left=True, check_errors=False):
    """Solve AX = B (or XA = B) and return (result, LU, pivots, info)."""
    logger.debug("GEMS_KUNLUNXIN _LINALG_SOLVE_EX")

    if A.dtype not in _TRITON_DTYPES:
        return _generic_linalg_solve_ex(A, B, left=left, check_errors=check_errors)

    vector_rhs, B_mat = _check_solve_ex_args(A, B, left)

    n = A.shape[-1]
    a_batch_shape = A.shape[:-2]
    batch_shape = torch.broadcast_shapes(a_batch_shape, B_mat.shape[:-2])
    rows, cols = B_mat.shape[-2:]

    if A.numel() == 0:
        result = B_mat.expand(batch_shape + (rows, cols)).clone()
        pivots = torch.empty(a_batch_shape + (n,), dtype=torch.int32, device=A.device)
        info = torch.zeros(a_batch_shape, dtype=torch.int32, device=A.device)
        if vector_rhs:
            result = result.squeeze(-1)
        return result, A.clone(), pivots, info

    batch = math.prod(batch_shape) if batch_shape else 1
    A_work = A.expand(batch_shape + (n, n)).reshape(batch, n, n).contiguous()
    B_work = (
        B_mat.expand(batch_shape + (rows, cols)).reshape(batch, rows, cols).contiguous()
    )

    LU, pivots, info = _lu_with_info(A_work, pivot=True, check_errors=False)

    if check_errors and bool((info != 0).any()):
        _raise_singular(info)

    X = linalg_lu_solve(LU, pivots, B_work, left=left)

    result = X.reshape(batch_shape + (rows, cols))
    if vector_rhs:
        result = result.squeeze(-1)

    LU = LU.reshape(batch_shape + (n, n))
    pivots = pivots.reshape(batch_shape + (n,))
    info = info.reshape(batch_shape)
    if batch_shape != a_batch_shape:
        offset = len(batch_shape) - len(a_batch_shape)
        index = tuple(
            slice(None) if dim == a_dim else slice(0, a_dim)
            for dim, a_dim in zip(
                batch_shape[offset:],
                a_batch_shape,
            )
        )
        LU = LU[(0,) * offset + index]
        pivots = pivots[(0,) * offset + index]
        info = info[(0,) * offset + index]

    return result, LU, pivots, info
