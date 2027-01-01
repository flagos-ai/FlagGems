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

from flag_gems.ops.multi_margin_loss import (
    _MAX_GRID_SIZE,
    _REDUCE_BLOCK_SIZE,
    _backward,
    _block_c,
    _forward,
    _launch_backward,
    _launch_forward,
    _multi_margin_loss_reduce_kernel,
)
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


_MTHREADS_BLOCK_N = 4
_MTHREADS_BACKWARD_BLOCK_SIZE = 256


@libentry()
@triton.jit(do_not_specialize=["N", "C", "margin"])
def _multi_margin_loss_mthreads_rows_kernel(
    input_ptr,
    target_ptr,
    weight_ptr,
    output_ptr,
    N,
    C,
    margin,
    P: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Compute several rows per program to avoid MUSA scalar-grid stalls."""
    acc_dtype = tl.float64 if input_ptr.type.element_ty == tl.float64 else tl.float32
    margin = margin.to(acc_dtype)
    pid = tl.program_id(0)
    row_stride = tl.num_programs(0) * BLOCK_N

    for row_start in range(pid * BLOCK_N, N, row_stride):
        rows = row_start + tl.arange(0, BLOCK_N)[:, None]
        row_mask = rows < N
        targets = tl.load(target_ptr + rows, mask=row_mask, other=0)
        valid_target = (targets >= 0) & (targets < C)
        safe_targets = tl.where(valid_target, targets, 0)
        target_values = tl.load(
            input_ptr + rows * C + safe_targets,
            mask=row_mask & valid_target,
            other=0.0,
        ).to(acc_dtype)

        loss_sums = tl.zeros((BLOCK_N,), dtype=acc_dtype)
        for class_start in range(0, C, BLOCK_C):
            classes = class_start + tl.arange(0, BLOCK_C)[None, :]
            class_mask = classes < C
            values = tl.load(
                input_ptr + rows * C + classes,
                mask=row_mask & class_mask,
                other=0.0,
            ).to(acc_dtype)
            z = margin - target_values + values
            active = (
                row_mask
                & class_mask
                & valid_target
                & (classes != safe_targets)
                & (z > 0)
            )
            term = tl.where(active, z, 0.0)
            if P == 2:
                term = term * term
            loss_sums += tl.sum(term, axis=1)

        if HAS_WEIGHT:
            target_weights = tl.load(
                weight_ptr + safe_targets,
                mask=row_mask & valid_target,
                other=0.0,
            ).to(acc_dtype)
        else:
            target_weights = tl.full((BLOCK_N, 1), 1.0, acc_dtype)

        losses = target_weights * loss_sums[:, None] / C.to(acc_dtype)
        tl.store(output_ptr + rows, losses, mask=row_mask)


@libentry()
@triton.jit
def _multi_margin_loss_mthreads_flat_backward_kernel(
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
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    element_count = N * C
    element_stride = tl.num_programs(0) * BLOCK_SIZE
    margin = margin.to(tl.float32)

    for start in range(pid * BLOCK_SIZE, element_count, element_stride):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < element_count
        rows = offsets // C
        classes = offsets % C
        targets = tl.load(target_ptr + rows, mask=mask, other=0)
        safe_targets = tl.where((targets >= 0) & (targets < C), targets, 0)
        target_values = tl.load(
            input_ptr + rows * C + safe_targets,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        values = tl.load(input_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

        if HAS_WEIGHT:
            target_weights = tl.load(
                weight_ptr + safe_targets,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
        else:
            target_weights = tl.full((BLOCK_SIZE,), 1.0, tl.float32)

        if REDUCTION == 0:
            grad_output = tl.load(
                grad_output_ptr + rows,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
        else:
            grad_output = tl.load(grad_output_ptr).to(tl.float32)

        scale = grad_output * target_weights / C.to(tl.float32)
        if REDUCTION == 1:
            scale /= N.to(tl.float32)
        z = margin - target_values + values
        active = mask & (classes != safe_targets) & (z > 0)
        if P == 1:
            grads = tl.where(active, scale, 0.0)
        else:
            grads = tl.where(active, 2.0 * z * scale, 0.0)
        tl.store(grad_input_ptr + offsets, grads, mask=mask)


@libentry()
@triton.jit
def _multi_margin_loss_mthreads_target_backward_kernel(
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
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    row_stride = tl.num_programs(0) * BLOCK_N
    margin = margin.to(tl.float32)

    for row_start in range(pid * BLOCK_N, N, row_stride):
        rows = row_start + tl.arange(0, BLOCK_N)[:, None]
        row_mask = rows < N
        targets = tl.load(target_ptr + rows, mask=row_mask, other=0)
        safe_targets = tl.where((targets >= 0) & (targets < C), targets, 0)
        target_values = tl.load(
            input_ptr + rows * C + safe_targets,
            mask=row_mask,
            other=0.0,
        ).to(tl.float32)

        if HAS_WEIGHT:
            target_weights = tl.load(
                weight_ptr + safe_targets,
                mask=row_mask,
                other=0.0,
            ).to(tl.float32)
        else:
            target_weights = tl.full((BLOCK_N, 1), 1.0, tl.float32)

        if REDUCTION == 0:
            grad_output = tl.load(
                grad_output_ptr + rows,
                mask=row_mask,
                other=0.0,
            ).to(tl.float32)
        else:
            grad_output = tl.load(grad_output_ptr).to(tl.float32)

        scale = grad_output * target_weights / C.to(tl.float32)
        if REDUCTION == 1:
            scale /= N.to(tl.float32)

        target_grads = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for class_start in range(0, C, BLOCK_C):
            classes = class_start + tl.arange(0, BLOCK_C)[None, :]
            class_mask = classes < C
            values = tl.load(
                input_ptr + rows * C + classes,
                mask=row_mask & class_mask,
                other=0.0,
            ).to(tl.float32)
            z = margin - target_values + values
            active = row_mask & class_mask & (classes != safe_targets) & (z > 0)
            if P == 1:
                grads = tl.where(active, scale, 0.0)
            else:
                grads = tl.where(active, 2.0 * z * scale, 0.0)
            target_grads -= tl.sum(grads, axis=1)

        tl.store(
            grad_input_ptr + rows * C + safe_targets,
            target_grads[:, None],
            mask=row_mask,
        )


def _launch_mthreads_forward(
    input, target, weight, N, C, p, margin, reduction, output, use_device_assert
):
    if N == 1:
        return _launch_forward(
            input, target, weight, N, C, p, margin, reduction, output, use_device_assert
        )
    weight_ptr = input if weight is None else weight
    has_weight = weight is not None
    block_c = _block_c(C)
    grid_size = min(
        triton.cdiv(N, _MTHREADS_BLOCK_N),
        _MAX_GRID_SIZE,
    )
    if reduction == 0:
        row_losses = output
    else:
        row_losses = torch.empty(
            (N,),
            dtype=torch.float32,
            device=input.device,
        )
    _multi_margin_loss_mthreads_rows_kernel[(grid_size,)](
        input,
        target,
        weight_ptr,
        row_losses,
        N,
        C,
        margin,
        P=p,
        HAS_WEIGHT=has_weight,
        BLOCK_N=_MTHREADS_BLOCK_N,
        BLOCK_C=block_c,
    )
    if reduction != 0:
        _multi_margin_loss_reduce_kernel[(1,)](
            row_losses,
            output,
            N,
            REDUCTION=reduction,
            BLOCK_SIZE=_REDUCE_BLOCK_SIZE,
        )


def _launch_mthreads_backward(
    grad_output,
    input,
    target,
    weight,
    N,
    C,
    p,
    margin,
    reduction,
    grad_input,
    use_device_assert,
):
    if N == 1:
        return _launch_backward(
            grad_output,
            input,
            target,
            weight,
            N,
            C,
            p,
            margin,
            reduction,
            grad_input,
            use_device_assert,
        )
    weight_ptr = input if weight is None else weight
    flat_grid = min(
        triton.cdiv(N * C, _MTHREADS_BACKWARD_BLOCK_SIZE),
        _MAX_GRID_SIZE,
    )
    row_grid = min(
        triton.cdiv(N, _MTHREADS_BLOCK_N),
        _MAX_GRID_SIZE,
    )
    _multi_margin_loss_mthreads_flat_backward_kernel[(flat_grid,)](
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
        BLOCK_SIZE=_MTHREADS_BACKWARD_BLOCK_SIZE,
    )
    _multi_margin_loss_mthreads_target_backward_kernel[(row_grid,)](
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
        BLOCK_N=_MTHREADS_BLOCK_N,
        BLOCK_C=_block_c(C),
    )


def multi_margin_loss(
    input: torch.Tensor,
    target: torch.Tensor,
    p=1,
    margin=1,
    weight=None,
    reduction=1,
) -> torch.Tensor:
    logger.debug("GEMS_MTHREADS MULTI_MARGIN_LOSS")
    return _forward(
        input,
        target,
        p,
        margin,
        weight,
        reduction,
        launch=_launch_mthreads_forward,
        use_device_assert=False,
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
    logger.debug("GEMS_MTHREADS MULTI_MARGIN_LOSS_OUT")
    return _forward(
        input,
        target,
        p,
        margin,
        weight,
        reduction,
        out=out,
        launch=_launch_mthreads_forward,
        use_device_assert=False,
    )


def multi_margin_loss_backward(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    target: torch.Tensor,
    p,
    margin,
    weight=None,
    reduction=1,
) -> torch.Tensor:
    logger.debug("GEMS_MTHREADS MULTI_MARGIN_LOSS_BACKWARD")
    return _backward(
        grad_output,
        input,
        target,
        p,
        margin,
        weight,
        reduction,
        launch=_launch_mthreads_backward,
        use_device_assert=False,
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
    logger.debug("GEMS_MTHREADS MULTI_MARGIN_LOSS_BACKWARD_OUT")
    return _backward(
        grad_output,
        input,
        target,
        p,
        margin,
        weight,
        reduction,
        grad_input=grad_input,
        launch=_launch_mthreads_backward,
        use_device_assert=False,
    )
