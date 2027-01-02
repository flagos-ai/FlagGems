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
"""Kunlunxin (XPU) implementation of ``multi_margin_loss``.

The common kernels cannot run on XPU for two reasons:

1. ``debug=True`` (and the ``tl.device_assert`` fallback) lowers masked
   accesses to a ``__assert_fail`` call, and the XPU linker does not provide
   that symbol, so every launch fails during the link step.
2. FlagTree XPU3 cannot legalize a ``tt.reduce`` carried by a runtime loop.
   The common kernel accumulates ``loss_sum += tl.sum(term, axis=0)`` inside
   the class-block loop, which is itself inside the row loop, and lowering
   fails at ``convert-triton-xpu-to-llvm`` with

       failed to legalize operation 'tt.reduce' that was explicitly marked
       illegal

The kernels below keep the common launch contract (one program per row with a
grid-stride row loop) but fold each class block into a vector and reduce
exactly once after the loop. Class blocks stay at 128 lanes because XPU3 also
rejects a wider tile inside a dynamic loop. The target range is validated
before the launch, since the kernels cannot report it through a device
assertion.

This module owns its entry points and the common operator source is left
untouched. The entry points are additionally bound into the ``flag_gems.ops``
namespace: ``tests/test_multi_margin_loss.py`` calls
``flag_gems.ops.multi_margin_loss*``, and the backend registrar only rewrites
the top-level ``flag_gems`` globals (same pattern as
``_enflame/gcu300/ops/div.py``).
"""

import logging
import sys

import torch
import triton
import triton.language as tl

from flag_gems.ops.multi_margin_loss import (
    _MAX_GRID_SIZE,
    _REDUCE_BLOCK_SIZE,
    _check_grad_output,
    _check_inputs,
    _empty_forward,
    _multi_margin_loss_reduce_kernel,
    _normalize_p,
    _normalize_reduction,
    _output_shape,
    _validate_target_range,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# XPU3 aborts TritonXPUUnrollControl on a tile of 256+ lanes inside a dynamic
# loop, so the class block never grows past 128 lanes.
_BLOCK_C_CAP = 128


@libentry()
@triton.jit(do_not_specialize=["N", "C", "margin"])
def _multi_margin_loss_xpu_kernel(
    input_ptr,
    target_ptr,
    weight_ptr,
    output_ptr,
    N,
    C,
    margin,
    P: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    acc_dtype = tl.float64 if input_ptr.type.element_ty == tl.float64 else tl.float32
    margin = margin.to(acc_dtype)
    pid = tl.program_id(0)
    program_count = tl.num_programs(0)

    for row in range(pid, N, program_count):
        target = tl.load(target_ptr + row)
        valid_target = (target >= 0) & (target < C)

        # Every indirect access stays in range; the range itself is validated
        # synchronously before the launch.
        safe_target = tl.where(valid_target, target, 0)
        row_offset = row * C
        target_value = tl.load(
            input_ptr + row_offset + safe_target,
            mask=valid_target,
            other=0.0,
        ).to(acc_dtype)

        loss_vec = tl.zeros([BLOCK_C], dtype=acc_dtype)
        for class_start in range(0, C, BLOCK_C):
            classes = class_start + tl.arange(0, BLOCK_C)
            class_mask = classes < C
            values = tl.load(
                input_ptr + row_offset + classes,
                mask=class_mask,
                other=0.0,
            ).to(acc_dtype)
            z = margin - target_value + values
            active = class_mask & valid_target & (classes != safe_target) & (z > 0)
            term = tl.where(active, z, 0.0)
            if P == 2:
                term = term * term
            loss_vec += term
        # Single reduce, after the class loop: XPU3 cannot legalize a
        # ``tt.reduce`` nested inside two runtime loops.
        loss_sum = tl.sum(loss_vec, axis=0)

        if HAS_WEIGHT:
            target_weight = tl.load(
                weight_ptr + safe_target,
                mask=valid_target,
                other=0.0,
            ).to(acc_dtype)
        else:
            target_weight = tl.full((), 1.0, acc_dtype)

        loss = target_weight * loss_sum / C.to(acc_dtype)
        tl.store(output_ptr + row, loss)


@libentry()
@triton.jit(do_not_specialize=["N", "C", "margin"])
def _multi_margin_loss_backward_xpu_kernel(
    grad_output_ptr,
    input_ptr,
    target_ptr,
    weight_ptr,
    grad_input_ptr,
    N,
    C,
    margin,
    P: tl.constexpr,
    REDUCTION: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    acc_dtype = tl.float64 if input_ptr.type.element_ty == tl.float64 else tl.float32
    margin = margin.to(acc_dtype)
    pid = tl.program_id(0)
    program_count = tl.num_programs(0)

    for row in range(pid, N, program_count):
        target = tl.load(target_ptr + row)
        valid_target = (target >= 0) & (target < C)

        safe_target = tl.where(valid_target, target, 0)
        row_offset = row * C
        target_value = tl.load(
            input_ptr + row_offset + safe_target,
            mask=valid_target,
            other=0.0,
        ).to(acc_dtype)

        if HAS_WEIGHT:
            target_weight = tl.load(
                weight_ptr + safe_target,
                mask=valid_target,
                other=0.0,
            ).to(acc_dtype)
        else:
            target_weight = tl.full((), 1.0, acc_dtype)

        if REDUCTION == 0:
            grad_output = tl.load(grad_output_ptr + row).to(acc_dtype)
        else:
            grad_output = tl.load(grad_output_ptr).to(acc_dtype)

        scale = grad_output * target_weight / C.to(acc_dtype)
        if REDUCTION == 1:
            scale /= N.to(acc_dtype)

        target_grad_vec = tl.zeros([BLOCK_C], dtype=acc_dtype)
        for class_start in range(0, C, BLOCK_C):
            classes = class_start + tl.arange(0, BLOCK_C)
            class_mask = classes < C
            values = tl.load(
                input_ptr + row_offset + classes,
                mask=class_mask,
                other=0.0,
            ).to(acc_dtype)
            z = margin - target_value + values
            active = class_mask & valid_target & (classes != safe_target) & (z > 0)
            if P == 1:
                grad = tl.where(active, scale, 0.0)
            else:
                grad = tl.where(active, 2.0 * z * scale, 0.0)
            target_grad_vec += grad
            tl.store(
                grad_input_ptr + row_offset + classes,
                grad,
                mask=class_mask,
            )

        tl.store(
            grad_input_ptr + row_offset + safe_target,
            -tl.sum(target_grad_vec, axis=0),
            mask=valid_target,
        )


def _block_c(C: int) -> int:
    return min(_BLOCK_C_CAP, triton.next_power_of_2(C))


def _check_inputs_xpu(input, target, weight):
    """Check the arguments and reject out-of-range targets before the launch."""
    input, target, weight, N, C, is_batched = _check_inputs(input, target, weight)
    if N > 0:
        # The contiguous target is the validation-cache key: an in-place update
        # advances Tensor._version, which forces the re-check.
        _validate_target_range(target, target, N, C)
    return input, target, weight, N, C, is_batched


def _compute_forward_xpu(
    input,
    target,
    weight,
    N,
    C,
    is_batched,
    p,
    margin,
    reduction,
    output=None,
):
    if N == 0:
        return _empty_forward(input, N, is_batched, reduction)

    if output is None:
        output = torch.empty(
            _output_shape(N, is_batched, reduction),
            dtype=input.dtype,
            device=input.device,
        )

    # A real pointer is passed for the no-weight specialization so every
    # supported Triton fork sees a valid pointer argument.
    weight_ptr = input if weight is None else weight
    has_weight = weight is not None
    grid_size = min(N, _MAX_GRID_SIZE)
    block_c = _block_c(C)

    with torch_device_fn.device(input.device):
        if not is_batched or N == 1 or reduction == 0:
            _multi_margin_loss_xpu_kernel[(grid_size,)](
                input,
                target,
                weight_ptr,
                output,
                N,
                C,
                margin,
                P=p,
                HAS_WEIGHT=has_weight,
                BLOCK_C=block_c,
            )
        else:
            # Row losses stay in fp32/fp64 so the second reduction cannot
            # amplify low-precision error.
            accumulator_dtype = (
                torch.float64 if input.dtype == torch.float64 else torch.float32
            )
            partial = torch.empty((N,), dtype=accumulator_dtype, device=input.device)
            _multi_margin_loss_xpu_kernel[(grid_size,)](
                input,
                target,
                weight_ptr,
                partial,
                N,
                C,
                margin,
                P=p,
                HAS_WEIGHT=has_weight,
                BLOCK_C=block_c,
            )
            _multi_margin_loss_reduce_kernel[(1,)](
                partial,
                output,
                N,
                REDUCTION=reduction,
                BLOCK_SIZE=_REDUCE_BLOCK_SIZE,
            )
    return output


def _compute_backward_xpu(
    grad_output,
    input,
    target,
    weight,
    N,
    C,
    p,
    margin,
    reduction,
    grad_input=None,
):
    if grad_input is None:
        grad_input = torch.empty_like(input)
    if N == 0:
        return grad_input

    weight_ptr = input if weight is None else weight
    grid_size = min(N, _MAX_GRID_SIZE)
    with torch_device_fn.device(input.device):
        _multi_margin_loss_backward_xpu_kernel[(grid_size,)](
            grad_output,
            input,
            target,
            weight_ptr,
            grad_input,
            N,
            C,
            margin,
            P=p,
            REDUCTION=reduction,
            HAS_WEIGHT=weight is not None,
            BLOCK_C=_block_c(C),
        )
    return grad_input


def multi_margin_loss(
    input: torch.Tensor,
    target: torch.Tensor,
    p=1,
    margin=1,
    weight=None,
    reduction=1,
) -> torch.Tensor:
    logger.debug("GEMS_KUNLUNXIN MULTI_MARGIN_LOSS")
    p = _normalize_p(p)
    reduction = _normalize_reduction(reduction)
    try:
        margin = float(margin)
    except (TypeError, ValueError) as error:
        raise RuntimeError("multi_margin_loss: margin must be a real scalar") from error
    input, target, weight, N, C, is_batched = _check_inputs_xpu(input, target, weight)
    return _compute_forward_xpu(
        input,
        target,
        weight,
        N,
        C,
        is_batched,
        p,
        margin,
        reduction,
    )


def multi_margin_loss_out(
    input: torch.Tensor,
    target: torch.Tensor,
    p=1,
    margin=1,
    weight=None,
    reduction=1,
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    logger.debug("GEMS_KUNLUNXIN MULTI_MARGIN_LOSS_OUT")
    p = _normalize_p(p)
    reduction = _normalize_reduction(reduction)
    try:
        margin = float(margin)
    except (TypeError, ValueError) as error:
        raise RuntimeError("multi_margin_loss: margin must be a real scalar") from error
    input, target, weight, N, C, is_batched = _check_inputs_xpu(input, target, weight)
    if out.device != input.device:
        raise RuntimeError("multi_margin_loss.out: out must be on the input device")
    if out.dtype != input.dtype:
        raise RuntimeError("multi_margin_loss.out: out must have the input dtype")

    shape = _output_shape(N, is_batched, reduction)
    if tuple(out.shape) != shape:
        out.resize_(shape)
    destination = out if out.is_contiguous() else None
    result = _compute_forward_xpu(
        input,
        target,
        weight,
        N,
        C,
        is_batched,
        p,
        margin,
        reduction,
        output=destination,
    )
    if result is not out:
        out.copy_(result)
    return out


def multi_margin_loss_backward(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    target: torch.Tensor,
    p,
    margin,
    weight=None,
    reduction=1,
) -> torch.Tensor:
    logger.debug("GEMS_KUNLUNXIN MULTI_MARGIN_LOSS_BACKWARD")
    p = _normalize_p(p)
    reduction = _normalize_reduction(reduction)
    try:
        margin = float(margin)
    except (TypeError, ValueError) as error:
        raise RuntimeError("multi_margin_loss: margin must be a real scalar") from error
    input, target, weight, N, C, is_batched = _check_inputs_xpu(input, target, weight)
    grad_output = _check_grad_output(grad_output, input, N, is_batched, reduction)
    return _compute_backward_xpu(
        grad_output,
        input,
        target,
        weight,
        N,
        C,
        p,
        margin,
        reduction,
    )


def multi_margin_loss_backward_out(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    target: torch.Tensor,
    p,
    margin,
    weight=None,
    reduction=1,
    *,
    grad_input: torch.Tensor,
) -> torch.Tensor:
    logger.debug("GEMS_KUNLUNXIN MULTI_MARGIN_LOSS_BACKWARD_OUT")
    p = _normalize_p(p)
    reduction = _normalize_reduction(reduction)
    try:
        margin = float(margin)
    except (TypeError, ValueError) as error:
        raise RuntimeError("multi_margin_loss: margin must be a real scalar") from error
    input, target, weight, N, C, is_batched = _check_inputs_xpu(input, target, weight)
    grad_output = _check_grad_output(grad_output, input, N, is_batched, reduction)
    if grad_input.device != input.device:
        raise RuntimeError(
            "multi_margin_loss_backward.grad_input: output must be on the input device"
        )
    if grad_input.dtype != input.dtype:
        raise RuntimeError(
            "multi_margin_loss_backward.grad_input: output must have the input dtype"
        )
    if tuple(grad_input.shape) != tuple(input.shape):
        grad_input.resize_(input.shape)

    destination = grad_input if grad_input.is_contiguous() else None
    result = _compute_backward_xpu(
        grad_output,
        input,
        target,
        weight,
        N,
        C,
        p,
        margin,
        reduction,
        grad_input=destination,
    )
    if result is not grad_input:
        grad_input.copy_(result)
    return grad_input


def _bind_generic_namespace():
    """Expose the XPU entry points through the ``flag_gems.ops`` namespace.

    ``tests/test_multi_margin_loss.py`` resolves the operator through
    ``flag_gems.ops.multi_margin_loss*``, while the backend registrar only
    rewrites the top-level ``flag_gems`` globals. Bind the package attributes
    so both call paths run this implementation; the common operator source and
    the test files stay untouched.
    """
    ops_module = sys.modules.get("flag_gems.ops")
    if ops_module is None:
        return
    ops_module.multi_margin_loss = multi_margin_loss
    ops_module.multi_margin_loss_out = multi_margin_loss_out
    ops_module.multi_margin_loss_backward = multi_margin_loss_backward
    ops_module.multi_margin_loss_backward_out = multi_margin_loss_backward_out


_bind_generic_namespace()

__all__ = [
    "multi_margin_loss",
    "multi_margin_loss_backward",
    "multi_margin_loss_backward_out",
    "multi_margin_loss_out",
]
