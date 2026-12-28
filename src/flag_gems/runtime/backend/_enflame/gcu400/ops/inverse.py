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

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Largest matrix side handled by the register-resident kernel, per dtype. The
# kernel keeps two BLOCK x BLOCK tiles live per program (working matrix +
# inverse accumulator): 32 KiB of registers at BLOCK = 64 in fp32, double that
# in fp64, where the 64-wide tile already spills and loses to cuSOLVER on
# single matrices. Beyond the per-dtype bound the call falls through to the
# vendor (cuSOLVER) `aten::inverse.out`.
_INVERSE_KERNEL_MAX_N = {torch.float32: 64, torch.float64: 32}

# gcu400 has 48 SPs; capping the tiny-matrix grid here lets a program walk several matrices.
_INVERSE_GRID = 48


@libentry()
@triton.jit
def _inverse_kernel(
    A_ptr,
    Out_ptr,
    n,
    batch,
    stride,
    BLOCK: tl.constexpr,
    USE_GATHER: tl.constexpr = True,
):
    """Invert one matrix per loop iteration via pivoted Gauss-Jordan elimination.

    Each program walks ``stride``-spaced matrices of the batch, so a long batch
    of small matrices stays spread over the SPs while the tile-index vectors are
    built once per program instead of once per matrix.

    The augmented ``[A | I]`` tile is held in registers and receives every row
    swap, so partial pivoting is tracked exactly while the right half ends as
    the inverse. Rows and columns are extracted either with ``tl.gather`` or
    with a masked block-wide reduction, see ``USE_GATHER``.
    """
    pid = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    cols2 = tl.arange(0, 2 * BLOCK)
    col_in = cols2 % BLOCK
    is_left = cols2 < BLOCK

    r2 = rows[:, None]
    c2in = col_in[None, :]
    c2full = cols2[None, :]
    # Non-power-of-two sizes are padded to BLOCK with the identity, making the
    # padded system block diagonal; the leading n x n block is then the inverse.
    mat_mask = (r2 < n) & (c2in < n)
    load_mask = mat_mask & is_left[None, :]
    diag2 = r2 == c2in
    eye = tl.where(diag2, 1.0, 0.0)

    # Row/column index vectors for tl.gather: one row (axis 0) / column (axis 1).
    row_at = tl.full((1, 2 * BLOCK), 0, tl.int32)
    col_at = tl.full((BLOCK, 1), 0, tl.int32)

    for m in range(pid, batch, stride):
        base = m * n * n

        # Augmented [A | I] in one BLOCK x 2*BLOCK tile so every row op acts on
        # both halves at once and the right half ends as A^-1.
        A_load = tl.load(A_ptr + base + r2 * n + c2in, mask=load_mask, other=0.0)
        AUG = tl.where(is_left[None, :], tl.where(mat_mask, A_load, eye), eye)

        for k in range(n):
            is_k = r2 == k
            is_c = c2full == k

            # Partial pivoting: p = argmax_{i >= k} |AUG[i, k]|.
            if USE_GATHER:
                col_k = tl.sum(tl.gather(AUG, col_at + k, axis=1), axis=1)
            else:
                col_k = tl.sum(tl.where(is_c, AUG, 0.0), axis=1)
            pick = tl.where(rows >= k, tl.abs(col_k), -1.0)
            p = tl.argmax(pick, axis=0)
            is_p = r2 == p

            if USE_GATHER:
                row_k = tl.sum(tl.gather(AUG, row_at + k, axis=0), axis=0)
                row_p = tl.sum(tl.gather(AUG, row_at + p, axis=0), axis=0)
            else:
                row_k = tl.sum(tl.where(r2 == k, AUG, 0.0), axis=0)
                row_p = tl.sum(tl.where(r2 == p, AUG, 0.0), axis=0)

            # Swap rows k, p and normalize the new pivot row in one select. The
            # relocated pivot row is the old row p scaled by inv_pivot.
            pivot = tl.sum(tl.where(rows == p, col_k, 0.0))
            inv_pivot = 1.0 / pivot
            pivot_row = row_p * inv_pivot
            AUG = tl.where(
                is_k, pivot_row[None, :], tl.where(is_p, row_k[None, :], AUG)
            )

            # Eliminate column k on every other row: row_i -= AUG[i, k] * row_k.
            # The new column k is col_k with rows k, p exchanged and row k
            # scaled to 1, so the factor is rebuilt from col_k.
            col_k_k = tl.sum(tl.where(rows == k, col_k, 0.0))
            factor = tl.where(rows == k, 1.0, tl.where(rows == p, col_k_k, col_k))
            AUG = tl.where(is_k, AUG, AUG - factor[:, None] * pivot_row[None, :])

        out_col = c2full - BLOCK
        out_mask = (out_col >= 0) & (r2 < n) & (out_col < n)
        tl.store(Out_ptr + base + r2 * n + out_col, AUG, mask=out_mask)


def _inverse_kernel_impl(A):
    n = A.shape[-1]
    batch_shape = A.shape[:-2]
    batch = 1
    for dim in batch_shape:
        batch *= dim

    if batch == 0:
        return torch.empty_like(A)

    # Both buffers must be freshly materialized: `empty_like(A)` keeps the
    # input's strides, so for a non-contiguous operand the 2-D reshape below
    # would be a strided view while the kernel addresses flat `n*n` tiles.
    A_work = A.reshape(batch, n, n).contiguous()
    out_work = torch.empty((batch, n, n), dtype=A.dtype, device=A.device)

    block = max(triton.next_power_of_2(n), 8)
    # gcu400 only lowers ``tl.gather`` for a single warp; with num_warps > 1 the
    # compiler segfaults instead of raising, so the default path uses the masked
    # block-wide reduction, which has no such restriction.
    if block <= 32:
        use_gather, num_warps = False, 1
    else:
        use_gather, num_warps = False, 2
    if A.dtype is torch.float64:
        # fp64 was profiled with the gather extraction only; keep it unchanged.
        use_gather, num_warps = True, 1

    # Capping the grid only helps tiny batches; n=32/64 need one program per matrix to hide latency.
    grid_x = min(batch, _INVERSE_GRID) if block <= 16 else batch
    with torch_device_fn.device(A.device):
        _inverse_kernel[(grid_x,)](
            A_work,
            out_work,
            n,
            batch,
            grid_x,
            BLOCK=block,
            USE_GATHER=use_gather,
            num_warps=num_warps,
        )
    return out_work.reshape(A.shape)


def inverse(A):
    """Invert a square matrix (batched), equivalent to ``torch.inverse``.

    Args:
        A: tensor of shape (*, n, n) with floating point or complex dtype.

    Returns:
        A tensor of the same shape holding the inverse of every matrix.
    """
    logger.debug("GEMS_ENFLAME_GCU400 INVERSE")

    assert A.dim() >= 2, "inverse: input must be at least 2D"
    assert A.shape[-1] == A.shape[-2], "inverse: input must be a square matrix"
    # Low precision (fp16/bf16) and integer inputs are rejected by torch.inverse
    # itself; the generated kernel additionally only implements the real dtypes.
    assert A.dtype in (
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    ), f"inverse: unsupported dtype {A.dtype}"

    n = A.shape[-1]
    use_kernel = (
        A.dtype in _INVERSE_KERNEL_MAX_N and n <= _INVERSE_KERNEL_MAX_N[A.dtype]
    )

    if use_kernel:
        return _inverse_kernel_impl(A)

    # Larger real matrices spill the register tile, and complex inputs are not
    # implemented in the kernel, so both are routed through the vendor
    # (cuSOLVER) implementation. The `.out` overload is used so the call does
    # not re-enter the FlagGems `aten::inverse` registration.
    out = torch.empty_like(A)
    return torch.ops.aten.inverse.out(A, out=out)
