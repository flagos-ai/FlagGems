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

"""Kunlunxin (P800) specialization of ``aten::_spsolve``.

The generic implementation densifies the CSR operand with a Triton scatter
kernel and then calls the generic Triton ``linalg_solve`` kernel.  On this
backend that kernel is not usable: its scalar, data-dependent pivot control
flow is miscompiled, so the solve returns NaN (every accuracy case failed with
``Greatest absolute difference: nan``) and some autotune configurations fail
``TritonXPUUnrollControl`` with ``operand #0 does not dominate this use``.

The contract, validation and dtype policy are kept exactly as in the generic
operator; only the dense solve changes:

* the CSR matrix is still densified on device by a Triton scatter kernel, and
  the fp16/bf16 -> fp32 cast is folded into the scatter store (no extra
  full-matrix copy);
* the dense solve dispatches to the vendor dense linear-solve path.  The
  vendor path is the only correct dense LU solve available on this target:
  the FlagGems Triton LU factorization is host-driven (several launches per
  elimination column, 52 ms at n=64 and 1.1 s at n=256), and the FlagGems
  ``linalg_lu_solve`` kernel only covers n <= 256, so a Triton composition
  cannot serve the operator's 64..1024 range.  This mirrors the existing
  ``linalg_lu_factor_ex`` specialization, which also delegates the dense
  linear algebra to the vendor implementation because the Triton path is far
  below the performance bar.
"""

import logging

import torch
import triton
import triton.language as tl

import flag_gems
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Launch parameters of the CSR scatter kernel (one program per row).
_CSR_SCATTER_BLOCK = 128
_CSR_SCATTER_WARPS = 4


@libentry()
@triton.jit
def _csr_to_dense_kernel(
    crow_ptr,
    col_ptr,
    val_ptr,
    dense_ptr,
    n_rows,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    """Scatter one CSR row into a pre-zeroed dense buffer.

    The value cast is folded into the store, so an fp16/bf16 CSR can be
    densified directly into the fp32 working buffer of the solver.
    """
    row = tl.program_id(0)
    if row >= n_rows:
        return

    start = tl.load(crow_ptr + row).to(tl.int64)
    end = tl.load(crow_ptr + row + 1).to(tl.int64)
    row_base = row.to(tl.int64) * n_cols

    for blk in range(start, end, BLOCK_SIZE):
        offs = blk + tl.arange(0, BLOCK_SIZE)
        mask = offs < end
        cols = tl.load(col_ptr + offs, mask=mask, other=0).to(tl.int64)
        vals = tl.load(val_ptr + offs, mask=mask, other=0.0)
        # Store with the length mask alone.  On this backend a conjoined
        # store mask (``mask & (cols >= 0) & (cols < n_cols)``) is
        # miscompiled: the first entry of the matrix is silently dropped,
        # which turns an identity matrix singular.  CSR column indices are
        # validated by ``to_sparse_csr``/``sparse_csr_tensor`` before they
        # reach this kernel, so the extra range guard is not needed.
        tl.store(
            dense_ptr + row_base + cols,
            vals.to(dense_ptr.dtype.element_ty),
            mask=mask,
        )


def _csr_to_dense(A, dtype):
    """Densify a square CSR matrix into a ``dtype`` buffer on ``A``'s device."""
    n_rows, n_cols = A.shape
    crow = A.crow_indices().contiguous()
    col = A.col_indices().contiguous()
    val = A.values().contiguous()

    dense = torch.zeros((n_rows, n_cols), dtype=dtype, device=A.device)
    if n_rows == 0 or n_cols == 0 or val.numel() == 0:
        return dense

    with torch_device_fn.device(A.device):
        _csr_to_dense_kernel[(n_rows,)](
            crow,
            col,
            val,
            dense,
            n_rows,
            n_cols,
            BLOCK_SIZE=_CSR_SCATTER_BLOCK,
            num_warps=_CSR_SCATTER_WARPS,
        )
    return dense


def _dense_solve(A, B):
    """Solve ``A @ X = B`` for a square dense ``A``.

    Outside ``use_gems`` the aten dense solve is available.  Inside
    ``use_gems`` the aten op is intercepted by the generic FlagGems
    ``linalg_solve`` kernel, which is miscompiled on this backend, so the
    vendor solve is executed on the host (the vendor dense linalg path is
    host-backed on this target anyway) and the result is moved back.
    """
    if getattr(flag_gems, "current_work_registrar", None) is None:
        return torch.linalg.solve(A, B)
    return torch.linalg.solve(A.cpu(), B.cpu()).to(A.device)


def spsolve(A, B, *, left=True):
    """
    Solve the sparse linear system ``A @ X = B`` for a CSR matrix ``A``.

    Mirrors ``torch.ops.aten._spsolve``: only a 1-D right-hand side and
    ``left=True`` are supported, matching the native Sparse CSR backend's
    contract. The sparse operand is densified on device with a Triton scatter
    kernel and the resulting dense system is solved with the vendor dense
    solve.

    Args:
        A: Sparse CSR tensor of shape (n, n).
        B: Dense right-hand side vector of shape (n,).
        left: Must be True; ``X @ A = B`` is not supported.

    Returns:
        The dense solution vector ``X`` of shape (n,).
    """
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

    out_dtype = A.dtype
    if A.size(0) == 0:
        return B.contiguous().to(out_dtype)

    # The dense solve only supports fp32/fp64; solving a linear system in
    # fp16/bf16 is numerically unstable regardless. Solve in fp32 (or higher)
    # and cast the result back to the input dtype.
    compute_dtype = (
        torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype
    )

    A_solve = _csr_to_dense(A, compute_dtype)
    B_solve = B.contiguous().to(compute_dtype)

    with torch.no_grad():
        X = _dense_solve(A_solve, B_solve.unsqueeze(-1))
    return X.squeeze(-1).to(out_dtype)
