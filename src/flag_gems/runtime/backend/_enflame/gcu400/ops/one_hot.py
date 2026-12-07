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

from flag_gems.utils import triton_lang_extension as tle

logger = logging.getLogger(__name__)

# Below this output element count the single-kernel flat comparison path is
# cheaper; above it the two-stage "fill zeroes + scatter ones" path saturates the
# int64 write bandwidth.
_FLAT_MAX_ELEMENTS = 1 << 19
_BOUNDS_MAX_PROGRAMS = 48
_BOUNDS_BLOCK = 1024
_FLAT_BLOCK = 4096
_FILL_BLOCK = 32768
_SCATTER_BLOCK = 1024
# Single-dimension grid limit
_MAX_GRID_X = 65535
# Upper bounds on the number of flat blocks / bounds programs launched below.
_FLAT_FLAG_CAPACITY = 256
_BOUNDS_FLAG_CAPACITY = 2 * _BOUNDS_MAX_PROGRAMS

# The range check is unavoidable and needs a host read. The bound kernels write
# their per-block verdict straight into page-locked host memory so a single stream
# event synchronisation replaces the much slower device-to-host copy of .tolist().
_event = None
_pinned_flat = None
_pinned_bounds = None


def _sync_state():
    global _event, _pinned_flat, _pinned_bounds
    if _event is None:
        _event = torch.gcu.Event()
        _pinned_flat = torch.empty(
            _FLAT_FLAG_CAPACITY, dtype=torch.int32, pin_memory=True
        )
        _pinned_bounds = torch.empty(
            _BOUNDS_FLAG_CAPACITY, dtype=torch.int64, pin_memory=True
        )
    return _event, _pinned_flat, _pinned_bounds


@triton.jit
def one_hot_flat_kernel(
    index_ptr,
    out_ptr,
    flag_ptr,
    num_classes,
    total,
    BLOCK: tl.constexpr,
    NC_SHIFT: tl.constexpr,
    VALIDATE: tl.constexpr,
):
    """Flat comparison path: block the output elements contiguously and recover (row, col).

    Each program owns BLOCK consecutive int64 output elements and writes them with
    pure contiguous stores, which suits small to medium outputs (launch overhead
    dominates there, so one kernel beats the two-stage form).

    When ``num_classes`` is a power of two the host passes ``NC_SHIFT`` and the
    row/col split becomes a shift and a mask: the backend emulates integer
    division in software, so the per-element div/mod is a measurable share of the
    small-output case.

    ``VALIDATE`` folds the aten range check into the same launch: every program
    writes its out-of-range verdict to ``flag_ptr[block_id]``, which points at
    host-pinned memory, so the host can raise after a single event wait.
    """
    # For large outputs the block count exceeds the grid.x limit, so use a 2D grid
    block_id = tle.program_id(0) + tle.program_id(1) * tle.num_programs(0)
    out_offsets = block_id * BLOCK + tl.arange(0, BLOCK)
    mask = out_offsets < total

    if NC_SHIFT >= 0:
        row_index = out_offsets >> NC_SHIFT
        col_index = out_offsets & (num_classes - 1)
    else:
        row_index = out_offsets // num_classes
        col_index = out_offsets % num_classes
    target_class = tl.load(index_ptr + row_index, mask=mask, other=-1)

    tl.store(out_ptr + out_offsets, (target_class == col_index).to(tl.int64), mask=mask)

    if VALIDATE:
        bad = ((target_class < 0) | (target_class >= num_classes)) & mask
        tl.store(flag_ptr + block_id, tl.max(bad.to(tl.int32)))


@triton.jit
def one_hot_bounds_kernel(
    index_ptr,
    out_ptr,
    numel,
    GRID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Compute per-program min and max of the class indices.

    One program per BLOCK-sized chunk keeps the int64 reduction width small; the
    host folds the small partial arrays together after a single event wait.
    """
    pid = tl.program_id(0)
    running_min = tl.full((), 9223372036854775807, tl.int64)
    running_max = tl.full((), -9223372036854775808, tl.int64)
    for start in tl.range(pid * BLOCK, numel, GRID * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < numel
        vals = tl.load(index_ptr + idx, mask=mask, other=0)
        running_min = tl.minimum(
            running_min, tl.min(tl.where(mask, vals, 9223372036854775807))
        )
        running_max = tl.maximum(
            running_max, tl.max(tl.where(mask, vals, -9223372036854775808))
        )
    tl.store(out_ptr + 2 * pid, running_min)
    tl.store(out_ptr + 2 * pid + 1, running_max)


@triton.jit
def one_hot_fill_kernel(out_ptr, total, BLOCK: tl.constexpr):
    """Fill the whole output buffer with 0 (pure int64 fill, no computation)."""
    block_id = tle.program_id(0) + tle.program_id(1) * tle.num_programs(0)
    out_offsets = block_id * BLOCK + tl.arange(0, BLOCK)
    tl.store(
        out_ptr + out_offsets,
        tl.zeros([BLOCK], dtype=tl.int64),
        mask=out_offsets < total,
    )


@triton.jit
def one_hot_scatter_kernel(
    index_ptr,
    out_ptr,
    num_classes,
    numel,
    BLOCK: tl.constexpr,
):
    """Write 1 for every valid index: out[i * num_classes + index[i]] = 1."""
    block_id = tle.program_id(0) + tle.program_id(1) * tle.num_programs(0)
    row_offsets = block_id * BLOCK + tl.arange(0, BLOCK)
    mask = row_offsets < numel
    target_class = tl.load(index_ptr + row_offsets, mask=mask, other=0)
    tl.store(
        out_ptr + row_offsets * num_classes + target_class,
        tl.full([BLOCK], 1, tl.int64),
        mask=mask,
    )


def _nc_shift(num_classes):
    return num_classes.bit_length() - 1 if num_classes & (num_classes - 1) == 0 else -1


def _flat_flags(tensor, out, num_classes, total):
    """Launch the flat kernel with the fused range check; return True if bad."""
    event, pinned_flat, _ = _sync_state()
    flat_blocks = triton.cdiv(total, _FLAT_BLOCK)
    grid_y = triton.cdiv(flat_blocks, _MAX_GRID_X)
    grid_x = triton.cdiv(flat_blocks, grid_y)
    one_hot_flat_kernel[(grid_x, grid_y)](
        tensor,
        out,
        pinned_flat,
        num_classes,
        total,
        BLOCK=_FLAT_BLOCK,
        NC_SHIFT=_nc_shift(num_classes),
        VALIDATE=True,
    )
    event.record()
    event.synchronize()
    return bool(pinned_flat[: grid_x * grid_y].any())


def _launch_fill_scatter(tensor, out, num_classes, numel, total):
    fill_blocks = triton.cdiv(total, _FILL_BLOCK)
    fill_grid_y = triton.cdiv(fill_blocks, _MAX_GRID_X)
    one_hot_fill_kernel[(triton.cdiv(fill_blocks, fill_grid_y), fill_grid_y)](
        out,
        total,
        BLOCK=_FILL_BLOCK,
    )
    scatter_blocks = triton.cdiv(numel, _SCATTER_BLOCK)
    scatter_grid_y = triton.cdiv(scatter_blocks, _MAX_GRID_X)
    one_hot_scatter_kernel[
        (triton.cdiv(scatter_blocks, scatter_grid_y), scatter_grid_y)
    ](
        tensor,
        out,
        num_classes,
        numel,
        BLOCK=_SCATTER_BLOCK,
    )


def _index_bounds(tensor: torch.Tensor):
    """Return (min, max) of the class indices as Python ints.

    The scan is spread over several programs whose partials land in host-pinned
    memory, so only a single event wait is needed before folding.
    """
    event, _, pinned_bounds = _sync_state()
    numel = tensor.numel()
    grid = min(_BOUNDS_MAX_PROGRAMS, triton.cdiv(numel, _BOUNDS_BLOCK))
    one_hot_bounds_kernel[(grid,)](
        tensor,
        pinned_bounds,
        numel,
        GRID=grid,
        BLOCK=_BOUNDS_BLOCK,
    )
    event.record()
    event.synchronize()
    vals = pinned_bounds[: 2 * grid].tolist()
    return min(vals[0::2]), max(vals[1::2])


def one_hot(tensor: torch.Tensor, num_classes: int = -1) -> torch.Tensor:
    logger.debug("GEMS_ENFLAME ONE_HOT")
    numel = tensor.numel()
    # Validate exactly like aten::one_hot: `num_classes=-1` infers the class count
    # from the largest index, every index must be non-negative, and every index
    # must stay below `num_classes`. On this backend an out-of-range index makes
    # the native scatter trigger a SIP assert that aborts the process, so the
    # kernel must reject it and the host must raise instead.
    if numel == 0:
        # On this backend the max reduction on a tensor with no elements aborts
        # the process instead of raising, so mirror torch.nn.functional.one_hot's
        # Python-level error here.
        if num_classes == -1:
            raise RuntimeError(
                "cannot perform reduction function max on tensor with no elements "
                "because the operation does not have an identity"
            )
        return torch.empty(
            (*tensor.shape, num_classes), device=tensor.device, dtype=torch.int64
        )

    if not tensor.is_contiguous():
        tensor = tensor.contiguous()

    if num_classes == -1:
        min_index, max_index = _index_bounds(tensor)
        if min_index < 0:
            raise RuntimeError("Class values must be non-negative.")
        num_classes = max_index + 1
        out = torch.empty(
            (*tensor.shape, num_classes), device=tensor.device, dtype=torch.int64
        )
        total = numel * num_classes
        if total <= _FLAT_MAX_ELEMENTS:
            one_hot_flat_kernel[(triton.cdiv(total, _FLAT_BLOCK), 1)](
                tensor,
                out,
                out,
                num_classes,
                total,
                BLOCK=_FLAT_BLOCK,
                NC_SHIFT=_nc_shift(num_classes),
                VALIDATE=False,
            )
        else:
            _launch_fill_scatter(tensor, out, num_classes, numel, total)
        return out

    out = torch.empty(
        (*tensor.shape, num_classes), device=tensor.device, dtype=torch.int64
    )
    total = numel * num_classes
    if total <= _FLAT_MAX_ELEMENTS:
        if _flat_flags(tensor, out, num_classes, total):
            raise RuntimeError("Class values must be smaller than num_classes.")
        return out

    # The scatter path writes past the row for out-of-range indices, so it needs
    # the bounds proven before the launch.
    min_index, max_index = _index_bounds(tensor)
    if min_index < 0:
        raise RuntimeError("Class values must be non-negative.")
    if max_index >= num_classes:
        raise RuntimeError("Class values must be smaller than num_classes.")
    _launch_fill_scatter(tensor, out, num_classes, numel, total)
    return out
