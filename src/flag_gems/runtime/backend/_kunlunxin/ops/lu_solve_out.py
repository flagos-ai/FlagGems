# Copyright 2026, The FlagOS Contributors.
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

"""LU solve on Kunlunxin with device-side pivoting and triangular substitution."""

import logging

import torch
import triton
import triton.language as tl

from .linalg_lu_solve import linalg_lu_solve as _xpu_linalg_lu_solve
from .linalg_solve_triangular import linalg_solve_triangular
from .lu_unpack import _perm_kernel

logger = logging.getLogger(__name__)


@triton.jit
def _permute_rhs_kernel(B, perm, result, n, k, total, BLOCK: tl.constexpr):
    # perm maps each original row to its final destination after LAPACK swaps.
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    # Clamp the tail lanes so their addresses stay in bounds; the mask keeps
    # them from duplicating the final element's store.
    idx = tl.minimum(offs, total - 1)
    row = idx // k
    dest = tl.load(perm + row)
    dst = ((row // n) * n + dest) * k + idx % k
    tl.store(result + dst, tl.load(B + idx), mask=mask)


def _solve_factored(lu, pivots, rhs):
    batch, n, k = rhs.shape
    if n <= 256:
        return _xpu_linalg_lu_solve(lu, pivots, rhs)
    permutation = torch.empty((batch, n), dtype=torch.int32, device=lu.device)
    row_tile = 64
    _perm_kernel[(triton.cdiv(n, row_tile), batch)](
        pivots, permutation, n, n, pivots.stride(0), pivots.stride(1), row_tile
    )
    swapped = torch.empty_like(rhs)
    _permute_rhs_kernel[(triton.cdiv(rhs.numel(), 256),)](
        rhs, permutation, swapped, n, k, rhs.numel(), BLOCK=256
    )
    intermediate = linalg_solve_triangular(lu, swapped, upper=False, unitriangular=True)
    return linalg_solve_triangular(lu, intermediate, upper=True)


def _check_lu_solve_args(B, LU_data, LU_pivots):
    if B.dim() < 2:
        raise ValueError(
            "lu_solve: The input tensor B must have at least 2 dimensions."
        )
    if LU_data.dim() < 2:
        raise ValueError("lu_solve: LU_data must have at least 2 dimensions.")
    m = LU_data.shape[-1]
    if LU_data.shape[-2] != m:
        raise ValueError("lu_solve: LU_data must be a batch of square matrices.")
    if B.shape[-2] != m:
        raise ValueError(
            "lu_solve: The number of rows of B must be equal to the order of "
            "the matrices in LU_data."
        )
    if LU_pivots.shape[-1] != m:
        raise ValueError(
            "lu_solve: Number of pivots per batch should be same as the "
            "dimension of the matrix."
        )
    if B.dtype != LU_data.dtype:
        raise ValueError("lu_solve: B and LU_data must have the same dtype.")
    if LU_pivots.dtype != torch.int32:
        raise ValueError("lu_solve: pivots should be a Tensor of scalar type int32.")
    return m


def _lu_solve_impl(B, LU_data, LU_pivots, out):
    m = _check_lu_solve_args(B, LU_data, LU_pivots)

    batch_shape = torch.broadcast_shapes(B.shape[:-2], LU_data.shape[:-2])
    batch = 1
    for dim in batch_shape:
        batch *= dim
    n_rhs = B.shape[-1]
    org_shape = tuple(batch_shape) + (m, n_rhs)

    if n_rhs == 0 or m == 0 or batch == 0:
        if out is not None:
            return out
        return torch.empty(org_shape, dtype=B.dtype, device=B.device)

    if out is None:
        clean_out = None
        result = torch.empty(org_shape, dtype=B.dtype, device=B.device)
    elif out.is_contiguous() and tuple(out.shape) == org_shape:
        clean_out = None
        result = out
    else:
        # The kernels write a contiguous buffer; copy back into the strided
        # ``out`` afterwards so its layout contract is preserved.
        clean_out = out
        result = torch.empty(org_shape, dtype=B.dtype, device=B.device)

    # Flatten the broadcast batch dimensions and force contiguous operands:
    # this backend hangs on host->device copies and matmuls of non-contiguous
    # operands, and the flat form matches the register solver's addressing.
    B_v = B.expand(batch_shape + B.shape[-2:]).reshape(batch, m, n_rhs)
    LU_v = LU_data.expand(batch_shape + LU_data.shape[-2:]).reshape(batch, m, m)
    PIV_v = LU_pivots.expand(batch_shape + (m,)).reshape(batch, m)
    if not (B_v.is_contiguous() and LU_v.is_contiguous() and PIV_v.is_contiguous()):
        B_v = B_v.contiguous()
        LU_v = LU_v.contiguous()
        PIV_v = PIV_v.contiguous()
    X_v = result.reshape(batch, m, n_rhs)

    X_v.copy_(_solve_factored(LU_v, PIV_v, B_v))

    if clean_out is not None:
        clean_out.copy_(result)
        return clean_out
    return result


def lu_solve(B, LU_data, LU_pivots, *, out=None):
    logger.debug("GEMS_KUNLUNXIN LU_SOLVE")
    return _lu_solve_impl(B, LU_data, LU_pivots, out)


def lu_solve_out(B, LU_data, LU_pivots, *, out):
    logger.debug("GEMS_KUNLUNXIN LU_SOLVE_OUT")
    return _lu_solve_impl(B, LU_data, LU_pivots, out)
