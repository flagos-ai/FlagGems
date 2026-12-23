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

"""Kunlunxin vendor override for ``linalg_solve_ex``.

The generic implementation is a single fused Triton kernel (LU +
substitution) whose masked row copies/updates are miscompiled on the XPU
backend (the two per-loop masks collapse into one, so only column 0 of each
row is written and the solution is wrong).  Reuse the vendor LU factor and
LU solve primitives, which are validated on this backend, and detect a zero
pivot on the diagonal of LU for the ``info`` output.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from .linalg_lu_factor import _linalg_lu_factor
from .linalg_lu_solve import linalg_lu_solve

logger = logging.getLogger(__name__)


@triton.jit
def _lu_first_zero_pivot_kernel(
    lu, info, n, lu_batch_stride, lu_row_stride, BLOCK: tl.constexpr
):
    """info[b] = 1-based index of the first zero diagonal entry of LU[b]."""
    pid = tl.program_id(0)
    base = lu + pid * lu_batch_stride
    first = 0
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < n
        # Clamp addresses instead of masking the load: a masked load is
        # unreliable on this backend.
        safe = tl.minimum(offs, n - 1)
        diag = tl.load(base + safe * lu_row_stride + safe).to(tl.float32)
        zero = m & (diag == 0.0)
        cand = tl.min(tl.where(zero, offs + 1, n + 1), axis=0)
        if first == 0:
            if cand <= n:
                first = cand
    tl.store(info + pid, first)


def _lu_zero_pivot_info(lu, n):
    batch_shape = lu.shape[:-2]
    batch = lu.reshape(-1, n, n).shape[0]
    info = torch.empty(batch_shape, dtype=torch.int32, device=lu.device)
    if batch == 0 or n == 0:
        return info
    lu_3d = lu.reshape(batch, n, n)
    block = min(triton.next_power_of_2(n), 1024)
    with torch_device_fn.device(lu.device):
        _lu_first_zero_pivot_kernel[(batch,)](
            lu_3d,
            info.reshape(batch),
            n,
            lu_3d.stride(0),
            lu_3d.stride(1),
            BLOCK=block,
        )
    return info


def linalg_solve_ex(A, B, *, left=True, check_errors=False):
    logger.debug("GEMS_KUNLUNXIN LINALG_SOLVE_EX")
    if not left:
        raise NotImplementedError("right=True (XA = B) is not yet supported")
    assert A.dtype in (
        torch.float32,
        torch.float64,
    ), f"linalg_solve_ex requires float32/float64, got {A.dtype}"
    if A.ndim < 2 or B.ndim < 2:
        raise ValueError("A and B must be at least 2D")
    if A.shape[-1] != A.shape[-2]:
        raise ValueError("A must be a square matrix")
    n = A.shape[-1]
    if B.shape[-2] != n:
        raise ValueError("B must have compatible dimensions with A")
    if A.numel() == 0 or B.numel() == 0:
        batch_shape = A.shape[:-2]
        info = torch.zeros(batch_shape, dtype=torch.int32, device=A.device)
        return B.clone(), info

    lu, pivots = _linalg_lu_factor(A, True)
    info = _lu_zero_pivot_info(lu, n)
    result = linalg_lu_solve(lu, pivots, B.contiguous())

    if check_errors and any(v != 0 for v in info.reshape(-1).tolist()):
        raise torch._C._LinAlgError(
            "linalg.solve_ex: The diagonal element of the LU decomposition is zero."
        )
    return result, info
