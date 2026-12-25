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

_BOUNDS_MAX_PROGRAMS = 48
_BOUNDS_BLOCK = 1024
_FILL_BLOCK = 8192
_SCATTER_BLOCK = 1024
_FLAT_BLOCK = 4096
# Single-dimension grid limit; the helper below spills into grid.y beyond it.
_MAX_GRID_X = 65535
_BOUNDS_FLAG_CAPACITY = 2 * _BOUNDS_MAX_PROGRAMS
_SCATTER_FLAG_CAPACITY = 4096

# The range check needs one host read. The scatter kernel writes one verdict per
# program into page-locked host memory, so a single event wait replaces a slower
# device-to-host copy of the index tensor.
_event = None
_pinned_bounds = None
_pinned_scatter = None


def _sync_state():
    global _event, _pinned_bounds, _pinned_scatter
    if _event is None:
        _event = torch.gcu.Event()
        _pinned_bounds = torch.empty(
            _BOUNDS_FLAG_CAPACITY, dtype=torch.int64, pin_memory=True
        )
        _pinned_scatter = torch.empty(
            _SCATTER_FLAG_CAPACITY, dtype=torch.int32, pin_memory=True
        )
    return _event, _pinned_bounds, _pinned_scatter


def _grid_2d(n_blocks):
    """Split n_blocks into (grid_x, grid_y) keeping grid.y under the 255 limit."""
    grid_y = triton.cdiv(n_blocks, _MAX_GRID_X)
    grid_x = triton.cdiv(n_blocks, grid_y)
    return (grid_x, grid_y)


def _nc_shift(num_classes):
    return num_classes.bit_length() - 1 if num_classes & (num_classes - 1) == 0 else -1


@triton.jit
def one_hot_flat_kernel(
    index_ptr,
    out_ptr,
    num_classes,
    total,
    BLOCK: tl.constexpr,
    NC_SHIFT: tl.constexpr,
):
    """Flat comparison path: block the output contiguously and recover (row, col).

    Used on the inferred-num_classes path, where the host already knows the class
    count from the bounds scan; a single launch after the host wait keeps the
    stream from idling between two kernels.
    """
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
    flag_ptr,
    num_classes,
    numel,
    BLOCK: tl.constexpr,
    VALIDATE: tl.constexpr,
):
    """Write 1 for every valid index: out[i * num_classes + index[i]] = 1.

    With ``VALIDATE`` an out-of-range index is clamped to column 0 (so the store
    stays in bounds) and each program writes its verdict to ``flag_ptr``, which
    points at host-pinned memory; the host raises after a single event wait.
    """
    block_id = tle.program_id(0) + tle.program_id(1) * tle.num_programs(0)
    row_offsets = block_id * BLOCK + tl.arange(0, BLOCK)
    mask = row_offsets < numel
    target_class = tl.load(index_ptr + row_offsets, mask=mask, other=0)
    if VALIDATE:
        bad = ((target_class < 0) | (target_class >= num_classes)) & mask
        safe_class = tl.where(bad, 0, target_class)
        tl.store(
            out_ptr + row_offsets * num_classes + safe_class,
            tl.full([BLOCK], 1, tl.int64),
            mask=mask,
        )
        tl.store(flag_ptr + block_id, tl.max(bad.to(tl.int32)))
    else:
        tl.store(
            out_ptr + row_offsets * num_classes + target_class,
            tl.full([BLOCK], 1, tl.int64),
            mask=mask,
        )


def _launch_fill(out, total):
    n_blocks = triton.cdiv(total, _FILL_BLOCK)
    one_hot_fill_kernel[_grid_2d(n_blocks)](out, total, BLOCK=_FILL_BLOCK)


def _launch_scatter(tensor, out, num_classes, numel, validate):
    n_blocks = triton.cdiv(numel, _SCATTER_BLOCK)
    if not validate:
        one_hot_scatter_kernel[_grid_2d(n_blocks)](
            tensor,
            out,
            out,
            num_classes,
            numel,
            BLOCK=_SCATTER_BLOCK,
            VALIDATE=False,
        )
        return False
    event, _, pinned_scatter = _sync_state()
    one_hot_scatter_kernel[_grid_2d(n_blocks)](
        tensor,
        out,
        pinned_scatter,
        num_classes,
        numel,
        BLOCK=_SCATTER_BLOCK,
        VALIDATE=True,
    )
    event.record()
    event.synchronize()
    return bool(pinned_scatter[0].item())


def _index_bounds(tensor: torch.Tensor):
    """Return (min, max) of the class indices as Python ints.

    The scan is spread over several programs whose partials land in host-pinned
    memory, so only a single event wait is needed before folding.
    """
    event, pinned_bounds, _ = _sync_state()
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
    logger.debug("GEMS_ENFLAME_GCU400 ONE_HOT")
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

    inferred = num_classes == -1
    if inferred:
        min_index, max_index = _index_bounds(tensor)
        if min_index < 0:
            raise RuntimeError("Class values must be non-negative.")
        num_classes = max_index + 1
        total = numel * num_classes
        out = torch.empty(
            (*tensor.shape, num_classes), device=tensor.device, dtype=torch.int64
        )
        # The bounds scan already validated every index, so a single flat kernel
        # after the wait avoids a second launch while the stream is idle.
        one_hot_flat_kernel[_grid_2d(triton.cdiv(total, _FLAT_BLOCK))](
            tensor,
            out,
            num_classes,
            total,
            BLOCK=_FLAT_BLOCK,
            NC_SHIFT=_nc_shift(num_classes),
        )
        return out

    out = torch.empty(
        (*tensor.shape, num_classes), device=tensor.device, dtype=torch.int64
    )
    _launch_fill(out, numel * num_classes)
    if _launch_scatter(tensor, out, num_classes, numel, validate=True):
        raise RuntimeError("Class values must be smaller than num_classes.")
    return out
