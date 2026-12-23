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

"""Kunlunxin vendor override for ``spsolve``.

The generic spsolve module binds the generic (non-vendor) ``linalg_solve`` at
import time, and that fused Triton kernel's masked row copies are miscompiled
on the XPU backend (NaN solution).  Densify with the generic CSR scatter
kernel and solve with the vendor ``linalg_solve`` override.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from .linalg_solve import linalg_solve

logger = logging.getLogger(__name__)


@triton.jit
def _csr_to_dense_kernel_xpu(
    crow_ptr,
    col_ptr,
    val_ptr,
    dense_ptr,
    n_rows,
    n_cols,
    BLOCK: tl.constexpr,
):
    """Scatter one CSR row into a dense buffer (whole-buffer pointer).

    The generic kernel mixes a masked load with a different masked store,
    and those masks collapse on this backend (rows with more than one
    nonzero lose entries).  Clamp every load address and redirect invalid
    lanes to a trailing scratch slot instead of masking the store.
    """
    row = tl.program_id(0)
    start = tl.load(crow_ptr + row).to(tl.int64)
    end = tl.load(crow_ptr + row + 1).to(tl.int64)
    row_base = row.to(tl.int64) * n_cols
    scratch = n_rows.to(tl.int64) * n_cols
    for blk in range(start, end, BLOCK):
        offs = blk + tl.arange(0, BLOCK)
        m = offs < end
        safe = tl.minimum(offs, end - 1)
        cols = tl.load(col_ptr + safe).to(tl.int64)
        vals = tl.load(val_ptr + safe)
        valid = m & (cols >= 0) & (cols < n_cols)
        dst = tl.where(valid, row_base + cols, scratch)
        tl.store(dense_ptr + dst, vals)


def _csr_to_dense_xpu(A):
    n_rows, n_cols = A.shape
    # Trailing scratch slot absorbs the unused lanes of each row tile.
    buf = torch.zeros(n_rows * n_cols + 1, dtype=A.dtype, device=A.device)
    dense = buf[: n_rows * n_cols].view(n_rows, n_cols)
    if n_rows == 0 or n_cols == 0:
        return dense
    crow = A.crow_indices().contiguous()
    col = A.col_indices().contiguous()
    val = A.values().contiguous()
    if val.numel() == 0:
        return dense
    with torch_device_fn.device(A.device):
        _csr_to_dense_kernel_xpu[(n_rows,)](
            crow, col, val, buf, n_rows, n_cols, BLOCK=128
        )
    return dense


def spsolve(A, B, *, left=True):
    logger.debug("GEMS_KUNLUNXIN SPSOLVE")
    if A.layout != torch.sparse_csr:
        raise RuntimeError(
            f"spsolve: expected A to have sparse_csr layout, but got {A.layout}"
        )
    if A.dim() != 2 or A.shape[0] != A.shape[1]:
        raise RuntimeError(
            f"spsolve: expected A to be a square 2-D matrix, but got shape {tuple(A.shape)}"
        )
    if not left:
        raise RuntimeError("spsolve: only left=True is supported")
    if B.dim() != 1:
        raise RuntimeError(
            f"spsolve: expected B to be a 1-D tensor, but got shape {tuple(B.shape)}"
        )
    if B.size(0) != A.size(0):
        raise RuntimeError(
            f"spsolve: linear system size mismatch: A is {tuple(A.shape)}, "
            f"B is {tuple(B.shape)}"
        )
    if B.device != A.device:
        raise RuntimeError(
            f"spsolve: expected A and B to be on the same device, "
            f"but got A on {A.device} and B on {B.device}"
        )

    A_dense = _csr_to_dense_xpu(A)

    out_dtype = A.dtype
    compute_dtype = (
        torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype
    )
    A_solve = A_dense.to(compute_dtype)
    B_solve = B.to(compute_dtype)

    X = linalg_solve(A_solve, B_solve.unsqueeze(-1))
    return X.squeeze(-1).to(out_dtype)
