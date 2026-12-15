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

"""GCU400 specialization of aten::_validate_sparse_coo_tensor_args.

The device part is a single scan over the stored coordinates that reduces the
per-dimension extrema and flags coalesced-ordering violations.  On GCU400 the
tile grid is capped to a persistent set of programs (4 DIEs x 6 SIPs x 2
sub-threads) so the launch never runs into the 65535 grid limit and each
program amortises its atomic updates over several tiles, while the verdict is
still read back with a single device-to-host transfer.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)
# The dispatch regression test of this operator asserts on this exact logger
# name and message, so the GCU400 override keeps emitting the common record.
_dispatch_logger = logging.getLogger("flag_gems.ops._validate_sparse_coo_tensor_args")

# One tile spans 1024 stored coordinates; masks cover empty/tail entries.
_BLOCK = 1024
_NUM_WARPS = 4
# Fixed program count matched to GCU400 topology (4 DIEs x 6 SIPs x 2
# sub-threads); programs stride over the tile grid.
_NUM_PROGRAMS = 48
_INT64 = torch.int64


@triton.jit
def _init_coo_stats_kernel(stats, COUNT: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    initial = tl.where(offsets % 2 == 0, 9223372036854775807, -9223372036854775808)
    initial = tl.where(offsets == COUNT - 1, 0, initial)
    tl.store(stats + offsets, initial, offsets < COUNT)


@libentry()
@triton.jit
def _validate_coo_kernel(
    idx_ptr,
    stats_ptr,
    nnz,
    stride0,
    stride1,
    num_tiles,
    DO_COALESCED: tl.constexpr,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    """Reduce coordinate extrema and flag invalid coalesced ordering.

    Bounds: every stored coordinate must lie in ``[0, size[d])``.

    Ordering (``is_coalesced``): column ``k`` must precede column ``k + 1`` in
    last-dim-fastest lexicographic order, so the first dimension where the two
    columns differ decides, and two identical columns are a duplicate and hence
    also a violation.  Comparing ``cols`` against ``cols + 1`` also covers the
    pair that straddles a tile boundary, which is why the strided tile loop
    below stays correct.

    Sparse rank is a constexpr loop bound, with no fixed-rank extent buffer.
    """
    pid = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    # Persistent grid: every program sweeps a disjoint subset of the tiles, so
    # the atomic updates scale with the tile count instead of the program count.
    for tile in range(pid, num_tiles, NUM_PROGRAMS):
        cols = tile * BLOCK + lanes
        mask = cols < nnz
        cols1 = cols + 1
        mask1 = cols1 < nnz
        unresolved = mask & mask1
        bad = tl.zeros((BLOCK,), dtype=tl.int1)
        for d in tl.static_range(R):
            a = tl.load(idx_ptr + d * stride0 + cols * stride1, mask=mask, other=0)
            # Every dimension keeps its own extrema: the host reports the first
            # offending dimension and value exactly like ATen does.
            dim_min = tl.min(tl.where(mask, a, 9223372036854775807), axis=0)
            dim_max = tl.max(tl.where(mask, a, -9223372036854775808), axis=0)
            tl.atomic_min(stats_ptr + 2 * d, dim_min)
            tl.atomic_max(stats_ptr + 2 * d + 1, dim_max)
            if DO_COALESCED:
                b = tl.load(
                    idx_ptr + d * stride0 + cols1 * stride1, mask=mask1, other=0
                )
                diff = unresolved & (a != b)
                bad = bad | (diff & (a > b))
                unresolved = unresolved & (a == b)
        if DO_COALESCED:
            # Every dimension equal: the two columns hold the same coordinate.
            # The per-tile verdict is folded straight into the stats slot; a
            # cross-tile accumulator trips a GCU compiler crash for rank 1.
            if tl.sum((bad | unresolved).to(tl.int32), axis=0) > 0:
                tl.atomic_max(stats_ptr + 2 * R, 1)


def _validate_sparse_coo_tensor_args(
    indices, values, size, is_coalesced=None, check_pinning=None
):
    logger.debug("GEMS_ENFLAME_GCU400 _VALIDATE_SPARSE_COO_TENSOR_ARGS")
    _dispatch_logger.debug("GEMS _VALIDATE_SPARSE_COO_TENSOR_ARGS")
    # ---- Layer 1: descriptor-only preconditions, checked before any launch ----
    if not isinstance(indices, torch.Tensor):
        raise TypeError(
            "aten::_validate_sparse_coo_tensor_args(): argument 'indices' must be "
            "a Tensor"
        )
    if not isinstance(values, torch.Tensor):
        raise TypeError(
            "aten::_validate_sparse_coo_tensor_args(): argument 'values' must be "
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

    sparse_dim = indices.shape[0]
    dense_dim = max(values.dim(), 1) - 1
    if len(extents) != sparse_dim + dense_dim:
        raise RuntimeError(
            "'len(size) == sparse_dim + dense_dim' is not satisfied: len(size) = "
            + str(len(extents))
            + ", sparse_dim = "
            + str(sparse_dim)
            + ", dense_dim = "
            + str(dense_dim)
        )
    nnz = indices.shape[1]

    if check_pinning is not False and indices.is_pinned() != values.is_pinned():
        raise RuntimeError(
            f"memory pinning of indices (={int(indices.is_pinned())}) must match "
            f"memory pinning of values (={int(values.is_pinned())})"
        )
    do_coalesced = is_coalesced is True and (values.ndim > 0 and values.shape[0] > 1)
    # With no sparse dimension there is no stored coordinate to validate, and with
    # no stored column there is nothing to read, so neither needs a launch.
    if sparse_dim == 0 or nnz == 0:
        return None
    if indices.dtype != _INT64:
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

    # ---- Layer 2: coordinate validation on the target device ----
    device = indices.device
    stats = torch.empty(2 * sparse_dim + 1, dtype=_INT64, device=device)
    num_tiles = triton.cdiv(nnz, _BLOCK)
    grid = min(_NUM_PROGRAMS, num_tiles)
    with torch_device_fn.device(device):
        _init_coo_stats_kernel[(1,)](
            stats, COUNT=stats.numel(), BLOCK=triton.next_power_of_2(stats.numel())
        )

    with torch_device_fn.device(device):
        _validate_coo_kernel[(grid,)](
            indices,
            stats,
            nnz,
            indices.stride(0),
            indices.stride(1),
            num_tiles,
            DO_COALESCED=do_coalesced,
            R=sparse_dim,
            BLOCK=_BLOCK,
            NUM_PROGRAMS=_NUM_PROGRAMS,
            num_warps=_NUM_WARPS,
        )

    # One device-to-host transfer supplies both the verdict and exact native
    # error details; no PyTorch reduction participates in validation.
    result = stats.tolist()
    for dim in range(sparse_dim):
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
    if result[-1]:
        raise RuntimeError(
            "cannot set is_coalesced to true if indices correspond to uncoalesced COO tensor"
        )

    return None
