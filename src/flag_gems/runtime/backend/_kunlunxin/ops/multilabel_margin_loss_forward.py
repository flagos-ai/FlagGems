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
import sys as _sys

import torch
import triton
import triton.language as tl

import flag_gems
from flag_gems.ops.multilabel_margin_loss_forward import (
    _VALIDATION_BLOCK,
    _check_inputs,
    _empty_batch_result,
    _normalize_reduction,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Single-shot validation holds the whole target row in one lane vector.  This
# is the common case; wider class dimensions fall back to the tiled kernel.
_FAST_VALIDATE_MAX_CLASSES = 4096
# Widest class tile that stays inside the per-core vector register budget when
# the loop unroll control pass is enabled.
_MAX_CLASS_BLOCK = 512
# Fixed row-reduction tile.  A single-CTA vector of ``next_power_of_2(n_rows)``
# lanes exceeds the backend vector/register budget for large batches (e.g.
# 131072 rows), so the row reduction streams the vector in fixed-width tiles
# and reduces the per-lane accumulator once after the loop.
_ROW_REDUCE_BLOCK = 256


@libentry()
@triton.jit
def _mlml_validate_fast_kernel(
    target_ptr,
    target_lengths_ptr,
    invalid_flags_ptr,
    n_classes,
    BLOCK: tl.constexpr,
):
    """One program per row, no loop: validate every target entry, record the
    active prefix length (first ``-1`` sentinel) and a per-row invalid count."""
    row = tl.program_id(0)
    row_base = row * n_classes
    offs = tl.arange(0, BLOCK)
    mask = offs < n_classes
    safe = tl.minimum(tl.maximum(offs, 0), n_classes - 1)
    tids = tl.load(target_ptr + row_base + safe)
    valid = (tids == -1) | ((tids >= 0) & (tids < n_classes))
    row_invalid = tl.sum((mask & ~valid).to(tl.int32), axis=0)
    sentinel = tl.where(mask & (tids == -1), offs, n_classes)
    tl.store(target_lengths_ptr + row, tl.min(sentinel, axis=0))
    tl.store(invalid_flags_ptr + row, row_invalid.to(tl.float32))


@libentry()
@triton.jit
def _mlml_validate_kernel(
    target_ptr,
    target_lengths_ptr,
    invalid_flags_ptr,
    n_classes,
    BLOCK: tl.constexpr,
):
    """Fallback for very wide class rows: validate every target entry and find
    the active prefix length with a tiled loop.

    The loop accumulates per-lane vectors and reduces them once after the loop;
    a scalar loop accumulator miscompiles on XPU for partial tail tiles.  Loads
    are unmasked with a double-clamped offset, matching the fast path."""
    row = tl.program_id(0)
    row_base = row * n_classes

    stop_lanes = tl.full((BLOCK,), n_classes, dtype=tl.int32)
    invalid_lanes = tl.zeros((BLOCK,), dtype=tl.int32)
    for target_start in range(0, n_classes, BLOCK):
        offs = target_start + tl.arange(0, BLOCK)
        mask = offs < n_classes
        safe = tl.minimum(tl.maximum(offs, 0), n_classes - 1)
        tids = tl.load(target_ptr + row_base + safe)
        valid = (tids == -1) | ((tids >= 0) & (tids < n_classes))
        invalid_lanes += (mask & ~valid).to(tl.int32)
        sentinel = tl.where(mask & (tids == -1), offs, n_classes)
        stop_lanes = tl.minimum(stop_lanes, sentinel)

    tl.store(target_lengths_ptr + row, tl.min(stop_lanes, axis=0))
    tl.store(invalid_flags_ptr + row, tl.sum(invalid_lanes, axis=0).to(tl.float32))


@libentry()
@triton.jit
def _mlml_fused_loss_kernel(
    input_ptr,
    target_ptr,
    target_lengths_ptr,
    is_target_ptr,
    partial_ptr,
    n_classes,
    class_tiles,
    BLOCK_C: tl.constexpr,
    STORE_ROW: tl.constexpr,
):
    """One program per (row, class tile): build ``is_target`` and accumulate
    the row loss in a single class-vector pass over the active targets.

    ``is_target`` is written in the first loop; the second loop sums the hinge
    margins of every non-target class in the tile.  Both loops only visit the
    active target prefix, so a ``-1`` sentinel stops the work.  ``STORE_ROW``
    writes the completed row loss directly when the grid owns one class tile;
    otherwise the partial is reduced by the finalize kernel."""
    row = tl.program_id(0)
    class_tile = tl.program_id(1)
    row_base = row * n_classes
    target_length = tl.load(target_lengths_ptr + row)

    class_off = class_tile * BLOCK_C + tl.arange(0, BLOCK_C)
    class_mask = class_off < n_classes
    class_safe = tl.minimum(tl.maximum(class_off, 0), n_classes - 1)
    class_values = tl.load(input_ptr + row_base + class_safe).to(tl.float32)

    is_t = tl.zeros((BLOCK_C,), dtype=tl.int32)
    for ti in range(0, target_length):
        tid = tl.load(target_ptr + row_base + ti).to(tl.int32)
        is_t = tl.where(class_safe == tid, 1, is_t)
    non_target = class_mask & (is_t == 0)
    # Store without a mask: out-of-range lanes clamp to the last class and
    # compute the same ``is_t`` as that lane, so they write the same value to
    # the same address.  A masked store here miscompiles the subsequent
    # ``tl.sum(lane_acc)`` on this backend (a tail-tile probe returned
    # 5 * 509 instead of 25).
    tl.store(
        is_target_ptr + row_base + class_safe,
        tl.where(is_t != 0, 1.0, 0.0),
    )

    lane_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for ti in range(0, target_length):
        tid = tl.load(target_ptr + row_base + ti).to(tl.int32)
        tid_safe = tl.minimum(tl.maximum(tid, 0), n_classes - 1)
        target_value = tl.load(input_ptr + row_base + tid_safe).to(tl.float32)
        margins = 1.0 - target_value + class_values
        contrib = tl.where(non_target & (margins > 0.0), margins, 0.0)
        lane_acc += contrib
    row_sum = tl.sum(lane_acc, axis=0)
    if STORE_ROW:
        tl.store(partial_ptr + row, row_sum / n_classes)
    else:
        tl.store(partial_ptr + row * class_tiles + class_tile, row_sum)


@libentry()
@triton.jit
def _mlml_finalize_tiles_kernel(
    partial_ptr,
    row_loss_ptr,
    n_rows,
    class_tiles,
    n_classes,
    BLOCK_CT: tl.constexpr,
):
    """Combine the per-class-tile partials of one row and divide by the class
    count.  A 1-D class-tile vector avoids the large 2-D row reduction that
    does not legalize on this backend.  The load is unmasked with a clamped
    offset and the range mask is applied afterwards: on this backend a masked
    load drops its ``other`` value, so out-of-range lanes would add garbage."""
    row = tl.program_id(0)
    ct = tl.arange(0, BLOCK_CT)
    mask = ct < class_tiles
    safe_ct = tl.minimum(tl.maximum(ct, 0), class_tiles - 1)
    vals = tl.load(partial_ptr + row * class_tiles + safe_ct)
    vals = tl.where(mask, vals, 0.0)
    tl.store(row_loss_ptr + row, tl.sum(vals, axis=0) / n_classes)


@libentry()
@triton.jit
def _mlml_reduce_rows_kernel(
    row_loss_ptr,
    output_ptr,
    n_rows,
    divisor,
    BLOCK: tl.constexpr,
):
    """Sum a 1-D row vector into one scalar (used for the mean/sum loss and
    for the invalid-target flag reduction).

    ``BLOCK`` is a fixed tile width rather than ``next_power_of_2(n_rows)``:
    the loop streams the rows in tiles so the per-program vector stays inside
    the backend vector/register budget regardless of the batch size.  The
    per-lane accumulator is reduced once after the loop; accumulating the
    scalar block sum inside the loop miscompiles on XPU for partial tail
    tiles.  Loads are unmasked with a clamped offset and the range mask is
    applied afterwards because a masked load drops its ``other`` value."""
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    max_offs = tl.maximum(n_rows - 1, 0)
    for row_start in range(0, n_rows, BLOCK):
        offs = row_start + tl.arange(0, BLOCK)
        mask = offs < n_rows
        safe_offs = tl.minimum(tl.maximum(offs, 0), max_offs)
        vals = tl.load(row_loss_ptr + safe_offs).to(tl.float32)
        vals = tl.where(mask, vals, 0.0)
        acc += vals
    tl.store(output_ptr, tl.sum(acc, axis=0) / divisor)


def _mlml_forward_impl(input: torch.Tensor, target: torch.Tensor, reduction=1):
    reduction = _normalize_reduction(reduction)
    n_rows, n_classes = _check_inputs(input, target)

    if n_rows == 0:
        return _empty_batch_result(input, n_classes, reduction)

    input_c = input.contiguous()
    target_c = target.contiguous()
    is_target = torch.empty(input.shape, dtype=input.dtype, device=input.device)
    target_lengths = torch.empty((n_rows,), dtype=torch.int64, device=input.device)

    scalar_or_vector = input.ndim <= 1
    reduction_divisor = float(n_rows) if reduction == 1 else 1.0

    if n_classes <= 64:
        block_c = max(16, triton.next_power_of_2(n_classes))
    else:
        block_c = min(_MAX_CLASS_BLOCK, triton.next_power_of_2(n_classes))
    class_tiles = triton.cdiv(n_classes, block_c)
    store_row = class_tiles == 1

    if scalar_or_vector or reduction == 0:
        loss = torch.empty(
            () if scalar_or_vector else (n_rows,),
            dtype=input.dtype,
            device=input.device,
        )
        row_loss = loss
    else:
        loss = torch.empty((), dtype=input.dtype, device=input.device)
        row_loss = torch.empty((n_rows,), dtype=torch.float32, device=input.device)

    if store_row:
        partial = row_loss
    else:
        partial = torch.empty(
            (n_rows, class_tiles), dtype=torch.float32, device=input.device
        )

    with torch_device_fn.device(input.device):
        invalid_flags = torch.empty((n_rows,), dtype=torch.float32, device=input.device)
        if n_classes <= _FAST_VALIDATE_MAX_CLASSES:
            _mlml_validate_fast_kernel[(n_rows,)](
                target_c,
                target_lengths,
                invalid_flags,
                n_classes,
                BLOCK=triton.next_power_of_2(n_classes),
            )
        else:
            _mlml_validate_kernel[(n_rows,)](
                target_c,
                target_lengths,
                invalid_flags,
                n_classes,
                BLOCK=_VALIDATION_BLOCK,
            )
        invalid = torch.empty((), dtype=torch.float32, device=input.device)
        _mlml_reduce_rows_kernel[(1,)](
            invalid_flags,
            invalid,
            n_rows,
            1.0,
            BLOCK=_ROW_REDUCE_BLOCK,
        )

        if int(invalid.item()) != 0:
            raise RuntimeError(
                "multilabel_margin_loss_forward: target values must be -1 or in [0, C)"
            )

        _mlml_fused_loss_kernel[(n_rows, class_tiles)](
            input_c,
            target_c,
            target_lengths,
            is_target,
            partial,
            n_classes,
            class_tiles,
            BLOCK_C=block_c,
            STORE_ROW=store_row,
            num_warps=4,
            isCloseUnrollControl=block_c > 64,
        )

        if not store_row:
            _mlml_finalize_tiles_kernel[(n_rows,)](
                partial,
                row_loss,
                n_rows,
                class_tiles,
                n_classes,
                BLOCK_CT=triton.next_power_of_2(class_tiles),
            )

        if not scalar_or_vector and reduction != 0:
            _mlml_reduce_rows_kernel[(1,)](
                row_loss,
                loss,
                n_rows,
                reduction_divisor,
                BLOCK=_ROW_REDUCE_BLOCK,
            )

    return loss, is_target


# The entry is called directly (``flag_gems.multilabel_margin_loss_forward``),
# i.e. outside the dispatcher, so the autograd node has to be built here: the
# kernel call alone returned a loss with no history and
# ``torch.autograd.grad`` on it raised "does not require grad".  The backward
# goes through the registered derivative entry, so a vendor override of it is
# picked up automatically.
class MultilabelMarginLossForwardFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, target, reduction):
        normalized_reduction = _normalize_reduction(reduction)
        loss, is_target = _mlml_forward_impl(input, target, normalized_reduction)
        ctx.reduction = normalized_reduction
        ctx.save_for_backward(input, target, is_target)
        ctx.mark_non_differentiable(is_target)
        ctx.set_materialize_grads(False)
        return loss, is_target

    @staticmethod
    def backward(ctx, grad_loss, grad_is_target):
        input, target, is_target = ctx.saved_tensors
        grad_input = flag_gems.multilabel_margin_loss_forward_backward(
            grad_loss, input, target, ctx.reduction, is_target
        )
        return grad_input, None, None


def multilabel_margin_loss_forward(
    input: torch.Tensor, target: torch.Tensor, reduction=1
):
    logger.debug("GEMS_KUNLUNXIN MULTILABEL_MARGIN_LOSS_FORWARD")
    if torch.is_grad_enabled() and input.requires_grad:
        return MultilabelMarginLossForwardFunction.apply(input, target, reduction)
    return _mlml_forward_impl(input, target, reduction)


_generic_ops_module = _sys.modules.get("flag_gems.ops")
if _generic_ops_module is not None:
    setattr(
        _generic_ops_module,
        "multilabel_margin_loss_forward",
        multilabel_margin_loss_forward,
    )
