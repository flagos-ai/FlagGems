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
#
"""Keep per-tile statistics separate until all clusters finish their writes."""

import logging
import warnings

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_BLOCK = 1024
_NUM_WARPS = 4
_INT32_MAX = 2**31 - 1


@libentry()
@triton.jit
def _tile_stats(
    idx_ptr,
    stats_ptr,
    nnz,
    stride0,
    stride1,
    DO_COALESCED: tl.constexpr,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDE: tl.constexpr,
):
    pid = tl.program_id(0)
    # A row offset can exceed i32 even when the tile count fits.
    count = tl.num_programs(0).to(tl.int64)
    # The last tile can have a current coordinate but no right neighbor.
    # Predicate every scalar write on the current tile, including the flag.
    if WIDE:
        # Widen before multiplying. Keep the two load predicates on local
        # i32 lanes, including the right neighbor across the tile boundary.
        start = pid.to(tl.int64) * BLOCK
        stride0 = tl.cast(stride0, tl.int64)
        stride1 = tl.cast(stride1, tl.int64)
        idx_ptr = idx_ptr + start * stride1
        valid = start < nnz
        cols = tl.arange(0, BLOCK)
        limit = tl.minimum(nnz - start, BLOCK + 1).to(tl.int32)
    else:
        valid = pid * BLOCK < nnz
        cols = pid * BLOCK + tl.arange(0, BLOCK)
        limit = nnz
    mask = cols < limit

    if DO_COALESCED:
        # Keep the current lane active even when there is no next column.
        # Read the last column again, but exclude that pair from comparisons.
        cols1 = tl.minimum(cols + 1, limit - 1)
        # Equal coordinates are duplicates. Visit dimensions from last to
        # first so each differing pair overrides all less significant ones.
        bad = tl.full((BLOCK,), 1, tl.int64)

    for d in tl.static_range(R - 1, -1, -1):
        a = tl.load(idx_ptr + d * stride0 + cols * stride1, mask=mask, other=0)
        # Keep the actual extrema so the host reports the same first offending
        # dimension and value as ATen, including errors in the high-rank path.
        minimum = tl.min(tl.where(mask, a, 9223372036854775807), axis=0)
        maximum = tl.max(tl.where(mask, a, -9223372036854775808), axis=0)
        tl.store(stats_ptr + (2 * d) * count + pid, minimum, mask=valid)
        tl.store(stats_ptr + (2 * d + 1) * count + pid, maximum, mask=valid)

        if DO_COALESCED:
            b = tl.load(idx_ptr + d * stride0 + cols1 * stride1, mask=mask, other=0)
            bad = tl.where(a == b, bad, (a > b).to(tl.int64))

    if DO_COALESCED:
        # The last column has no pair. Reduce only actual pairs and keep
        # the flag in the same type as the extrema through the store.
        order = tl.max(tl.where(cols + 1 < limit, bad, 0), axis=0)
        tl.store(stats_ptr + 2 * R * count + pid, order, mask=valid)


@triton.jit
def _merge_stats(src, dst, count, rows, groups, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // groups
    cols = (pid % groups) * BLOCK + tl.arange(0, BLOCK)
    valid = cols < count
    # Empty lanes must not issue zero-length DMA on KL3. Read the last
    # available statistic and mask the lane in the reductions below.
    safe_cols = tl.minimum(cols, count - 1)
    data = tl.load(src + row.to(tl.int64) * count + safe_cols)
    # Rows are min, max pairs with an optional ordering error flag. Only
    # whether any tile saw an error matters, so combine that row by max.
    use_min = (row % 2 == 0) & (row != rows - 1)
    lo = tl.min(tl.where(valid, data, 9223372036854775807), axis=0)
    hi = tl.max(tl.where(valid, data, -9223372036854775808), axis=0)
    tl.store(dst + pid, tl.where(use_min, lo, hi))


def _collect_stats(indices, do_coalesced):
    rank, nnz = indices.shape
    # A column-broadcast view needs one coordinate for extrema and at most
    # one adjacent pair to detect duplicates, regardless of its logical size.
    if indices.stride(1) == 0:
        nnz = min(nnz, 2)
    # Without a pair to compare there is no ordering row to produce or read.
    check_order = do_coalesced and nnz > 1
    rows = 2 * rank + int(check_order)
    count = triton.cdiv(nnz, _BLOCK)
    device = indices.device
    # Include the right neighbor of the last lane, even when masked off.
    padded = count * _BLOCK
    wide = (
        max(padded, (rank - 1) * indices.stride(0) + padded * indices.stride(1))
        > _INT32_MAX
    )
    with torch_device_fn.device(device):
        stats = torch.empty((rows, count), dtype=torch.int64, device=device)
        _tile_stats[(count,)](
            indices,
            stats,
            nnz,
            indices.stride(0),
            indices.stride(1),
            DO_COALESCED=check_order,
            R=rank,
            BLOCK=_BLOCK,
            WIDE=wide,
            num_warps=_NUM_WARPS,
        )
        # Each launch finishes one level before the next reads its results.
        # A single tile already contains the final statistics.
        while count > 1:
            width = min(_BLOCK, max(64, triton.next_power_of_2(count)))
            groups = triton.cdiv(count, width)
            merged = torch.empty((rows, groups), dtype=torch.int64, device=device)
            _merge_stats[(rows * groups,)](
                stats, merged, count, rows, groups, BLOCK=width, num_warps=_NUM_WARPS
            )
            stats, count = merged, groups
    return stats.view(rows)


def _validate_inputs(indices, values, is_coalesced):
    if not isinstance(indices, torch.Tensor):
        raise TypeError(
            "aten::validate_sparse_coo_tensor_args(): argument 'indices' must be "
            "a Tensor"
        )
    if not isinstance(values, torch.Tensor):
        raise TypeError(
            "aten::validate_sparse_coo_tensor_args(): argument 'values' must be "
            "a Tensor"
        )

    if is_coalesced is not None and not isinstance(is_coalesced, bool):
        raise RuntimeError(
            "is_coalesced must be an Optional[bool], but got "
            + type(is_coalesced).__name__
        )

    if indices.dim() != 2:
        raise RuntimeError(
            "indices must be sparse_dim x nnz, but got: " + str(list(indices.shape))
        )
    if indices.layout != torch.strided:
        raise RuntimeError(
            "expected indices to be a dense tensor, but got indices of layout Sparse"
        )


def _validate_size(size, sparse_dim, dense_dim):
    if not isinstance(size, (list, tuple, torch.Size)):
        raise RuntimeError("size must be a list of ints")

    extents = []
    for extent in size:
        if isinstance(extent, bool) or not isinstance(extent, int):
            raise RuntimeError(
                "size must be a list of ints, but got an entry of type "
                + type(extent).__name__
            )
        extents.append(int(extent))

    if len(extents) != sparse_dim + dense_dim:
        raise RuntimeError(
            "'len(size) == sparse_dim + dense_dim' is not satisfied: len(size) = "
            + str(len(extents))
            + ", sparse_dim = "
            + str(sparse_dim)
            + ", dense_dim = "
            + str(dense_dim)
        )
    return extents


def _validate_storage(indices, values, check_pinning):
    if check_pinning is not False and indices.is_pinned() != values.is_pinned():
        raise RuntimeError(
            f"memory pinning of indices (={int(indices.is_pinned())}) must match "
            f"memory pinning of values (={int(values.is_pinned())})"
        )
    if not indices.numel():
        return
    if indices.dtype != torch.int64:
        # ATen's int64 accessor checks dtype after the metadata checks above.
        scalar_names = {
            torch.bool: "Bool",
            torch.uint8: "Byte",
            torch.int8: "Char",
            torch.int16: "Short",
            torch.int32: "Int",
            torch.float16: "Half",
            torch.bfloat16: "BFloat16",
            torch.float32: "Float",
            torch.float64: "Double",
        }
        name = scalar_names.get(indices.dtype, str(indices.dtype))
        raise RuntimeError(f"expected scalar type Long but found {name}")


def _validate_stats(result, extents, rank, nnz, do_coalesced):
    for dim in range(rank):
        minimum, maximum = result[2 * dim : 2 * dim + 2]
        if minimum < 0:
            raise RuntimeError(f"found negative index {minimum} for dim {dim}")
        if maximum >= extents[dim]:
            raise RuntimeError(
                f"size is inconsistent with indices: for dim {dim}, "
                f"size is {extents[dim]} but found index {maximum}"
            )
    if do_coalesced and nnz == 1:
        # Native coalescing reaches an empty diff reduction for this descriptor.
        raise RuntimeError(
            "min(): Expected reduction dim to be specified for input.numel() == 0. "
            "Specify the reduction dim with the 'dim' argument."
        )
    if do_coalesced and result[-1]:
        raise RuntimeError(
            "cannot set is_coalesced to true if indices correspond to uncoalesced COO tensor"
        )

    return None


def validate_sparse_coo_tensor_args(
    indices, values, size, is_coalesced=None, check_pinning=None
):
    logger.debug("GEMS_KUNLUNXIN VALIDATE_SPARSE_COO_TENSOR_ARGS")
    _validate_inputs(indices, values, is_coalesced)
    rank, nnz = indices.shape
    extents = _validate_size(size, rank, max(values.dim(), 1) - 1)
    _validate_storage(indices, values, check_pinning)
    if not indices.numel():
        return None

    do_coalesced = is_coalesced is True and values.ndim > 0 and values.shape[0] > 1
    stats = _collect_stats(indices, do_coalesced)
    return _validate_stats(stats.tolist(), extents, rank, nnz, do_coalesced)


def _validate_sparse_coo_tensor_args(
    indices, values, size, is_coalesced=None, check_pinning=None
):
    warnings.warn(
        "_validate_sparse_coo_tensor_args is deprecated "
        "and will be removed in a future release; "
        "use validate_sparse_coo_tensor_args instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return validate_sparse_coo_tensor_args(
        indices, values, size, is_coalesced, check_pinning
    )
