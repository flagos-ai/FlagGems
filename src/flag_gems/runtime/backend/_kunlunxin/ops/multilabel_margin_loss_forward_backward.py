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

"""XPU override for ``multilabel_margin_loss_forward_backward``.

The generic kernel tiles the hinge pairs two ways (``[own, other]`` for the
term of an own class that is a target, ``[target position, own]`` for the
mirrored term) and reduces 2-D tiles, once along axis 0.  Neither shape
survives this backend: an axis-0 reduction of a 2-D tile fails
``TritonXPULegalize``, and a pair tile whose address is constant along one
axis (the ``[own, other]`` operand of the generic kernel is gathered with a
stride-0 second index) compiles but reads the wrong elements -- a 16x16 probe
whose every row should reduce to the same sum returns the right value in two
rows and 0 in the others.  So the generic derivative never produced a usable
gradient here.

This kernel stays in 1-D.  A program owns one (row, own-class tile) and runs
two scalar loops over the class axis, accumulating into lane vectors:

* loop over the target positions: ``right[c] += 1`` for every own non-target
  class whose hinge against that position is active, and ``mult[c] += 1`` for
  the class the position names;
* loop over all classes: ``left[c] += 1`` for every own class that is a target
  (at least one position names it) whose hinge against a non-target class is
  active.

``grad = right - mult * left`` then holds both terms, because a target class
is the left side of the hinge once per position that names it.  No reduction
runs inside a loop -- the forward kernel in this tree documents that a reduce
inside the target loop miscompiles -- and none is needed at all.  Tiles wider
than 64 lanes only compile with ``isCloseUnrollControl=True`` (the unroll
budget is computed per lane vector and the pass aborts from 128 lanes on).

Only the target prefix before the first ``-1`` counts, as in ATen: the prefix
length is measured first, with a lane vector that keeps the earliest ``-1``
position of every position tile and is reduced once.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.multilabel_margin_loss_forward import (
    _SUPPORTED_INPUT_DTYPES,
    _normalize_reduction,
)
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# Own-class tile.  256 lanes is the widest tile that compiles with the unroll
# control pass off; wider tiles do not fit the per-core vector register file.
_OWN_BLOCK = 256
# Position tile used to measure the target prefix length.
_LENGTH_BLOCK = 256


@triton.jit
def _mlml_bwd_kernel(
    x_ptr,
    target_ptr,
    is_target_ptr,
    grad_ptr,
    grad_output_ptr,
    n_classes,
    x_row_stride,
    x_class_stride,
    target_row_stride,
    target_class_stride,
    is_target_row_stride,
    is_target_class_stride,
    grad_row_stride,
    grad_class_stride,
    grad_output_stride,
    mean_divisor,
    BLOCK_C: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    x_base = row * x_row_stride
    target_base = row * target_row_stride
    is_target_base = row * is_target_row_stride
    grad_base = row * grad_row_stride

    grad_output = tl.load(grad_output_ptr + row * grad_output_stride).to(tl.float32)
    scale = grad_output / (n_classes * mean_divisor)

    # Loads are unmasked with a clamped offset and the range test is applied
    # afterwards: on this backend a masked load drops its ``other`` value (a
    # 32-lane probe: five zeros with ``other=-7`` reduce to 0, not -189).
    own_offsets = tile * BLOCK_C + tl.arange(0, BLOCK_C)
    own_mask = own_offsets < n_classes
    safe_own = tl.where(own_mask, own_offsets, 0)
    x_own = tl.load(x_ptr + x_base + safe_own * x_class_stride).to(tl.float32)
    own_membership = tl.load(
        is_target_ptr + is_target_base + safe_own * is_target_class_stride
    )
    own_is_non_target = tl.where(own_mask, own_membership == 0.0, False)

    # Length of the target prefix: the first position holding -1, or n_classes.
    position = tl.arange(0, BLOCK_T)
    first_stop = tl.full((BLOCK_T,), n_classes, dtype=tl.int32)
    for start in range(0, n_classes, BLOCK_T):
        offsets = start + position
        in_range = offsets < n_classes
        ids = tl.load(
            target_ptr
            + target_base
            + tl.where(in_range, offsets, 0) * target_class_stride
        )
        first_stop = tl.minimum(
            first_stop, tl.where(in_range & (ids < 0), offsets, n_classes)
        )
    target_length = tl.min(first_stop, axis=0)

    # Target positions: mirrored term and the multiplicity of every own class.
    right = tl.zeros((BLOCK_C,), dtype=tl.float32)
    multiplicity = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for ti in range(0, target_length):
        tid = tl.load(target_ptr + target_base + ti * target_class_stride)
        valid_tid = (tid >= 0) & (tid < n_classes)
        safe_id = tl.where(valid_tid, tid, 0)
        x_target = tl.load(x_ptr + x_base + safe_id * x_class_stride).to(tl.float32)
        hit = own_is_non_target & valid_tid & ((x_own + (1.0 - x_target)) > 0.0)
        right += hit.to(tl.float32)
        multiplicity += (valid_tid & (own_offsets == tid)).to(tl.float32)
    own_is_target = multiplicity > 0.0

    # Class axis: an own class that is a target is the left side of every
    # hinge against a non-target class.
    left = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for cj in range(0, n_classes):
        x_other = tl.load(x_ptr + x_base + cj * x_class_stride).to(tl.float32)
        other_membership = tl.load(
            is_target_ptr + is_target_base + cj * is_target_class_stride
        )
        hit = (
            own_is_target
            & (other_membership == 0.0)
            & (((1.0 - x_own) + x_other) > 0.0)
        )
        left += hit.to(tl.float32)

    accumulator = right - multiplicity * left
    tl.store(
        grad_ptr + grad_base + safe_own * grad_class_stride,
        accumulator * scale,
        mask=own_mask,
    )


def _row_class(tensor):
    if tensor.dim() == 0:
        return 1, 1
    if tensor.dim() == 1:
        return 1, int(tensor.shape[0])
    return int(tensor.shape[0]), int(tensor.shape[1])


def _strides(tensor):
    if tensor.dim() == 0:
        return 1, 1
    if tensor.dim() == 1:
        return 0, tensor.stride(0)
    return tensor.stride(0), tensor.stride(1)


def multilabel_margin_loss_forward_backward(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    target: torch.Tensor,
    reduction: int,
    is_target: torch.Tensor,
):
    """Pure Triton derivative used by the forward autograd node."""
    logger.debug("GEMS_KUNLUNXIN MULTILABEL_MARGIN_LOSS_FORWARD_BACKWARD")
    reduction = _normalize_reduction(reduction)
    if input.dim() > 2 or input.dtype not in _SUPPORTED_INPUT_DTYPES:
        raise RuntimeError(
            "multilabel_margin_loss_forward_backward: input must be a floating "
            "scalar, vector or matrix"
        )
    if (
        target.device != input.device
        or is_target.device != input.device
        or grad_output.device != input.device
    ):
        raise RuntimeError(
            "multilabel_margin_loss_forward_backward: all tensors must share a device"
        )
    rows, n_classes = _row_class(input)
    if tuple(target.shape) != tuple(input.shape) or tuple(is_target.shape) != tuple(
        input.shape
    ):
        raise RuntimeError(
            "multilabel_margin_loss_forward_backward: saved tensors must match input"
        )
    if target.dtype != torch.int64 or is_target.dtype != input.dtype:
        raise RuntimeError(
            "multilabel_margin_loss_forward_backward: invalid saved tensor dtype"
        )
    if n_classes == 0:
        raise RuntimeError(
            "multilabel_margin_loss_forward_backward: class dimension must be non-empty"
        )
    if rows == 0:
        return torch.empty_like(input)
    if reduction == 0 and grad_output.dim() > 0 and grad_output.numel() != rows:
        raise RuntimeError(
            "multilabel_margin_loss_forward_backward: expected one grad per row"
        )

    grad_input = torch.empty_like(input, memory_format=torch.preserve_format)
    xrs, xcs = _strides(input)
    trs, tcs = _strides(target)
    irs, ics = _strides(is_target)
    grs, gcs = _strides(grad_input)
    grad_output_stride = (
        grad_output.stride(0) if reduction == 0 and grad_output.dim() == 1 else 0
    )
    block_c = min(_OWN_BLOCK, max(16, triton.next_power_of_2(n_classes)))
    grid = (rows, triton.cdiv(n_classes, block_c))
    with torch_device_fn.device(input.device):
        _mlml_bwd_kernel[grid](
            input,
            target,
            is_target,
            grad_input,
            grad_output,
            n_classes,
            xrs,
            xcs,
            trs,
            tcs,
            irs,
            ics,
            grs,
            gcs,
            grad_output_stride,
            rows if reduction == 1 else 1,
            BLOCK_C=block_c,
            BLOCK_T=_LENGTH_BLOCK,
            num_warps=4,
            isCloseUnrollControl=True,
        )
    return grad_input
