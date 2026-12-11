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
    _backward,
    _block_c,
    _forward,
    _full_class_tile_config,
    _launch_backward,
    _launch_forward,
    _launch_tiled_forward,
    _multi_margin_loss_rows_backward_kernel,
)
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


_HYGON_FUSED_REDUCED_MAX_ELEMENTS = 2048
_HYGON_ROWS_BLOCK_N = 4


@libentry()
@triton.jit(
    debug=True,
    do_not_specialize=["N", "C", "margin"],
)
def _multi_margin_loss_hygon_fused_reduced_kernel(
    input_ptr,
    target_ptr,
    weight_ptr,
    output_ptr,
    N,
    C,
    margin,
    P: tl.constexpr,
    REDUCTION: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    USE_DEVICE_ASSERT: tl.constexpr,
    BLOCK_NC: tl.constexpr,
):
    acc_dtype = tl.float64 if input_ptr.type.element_ty == tl.float64 else tl.float32
    margin = margin.to(acc_dtype)
    offsets = tl.arange(0, BLOCK_NC)
    element_count = N * C
    mask = offsets < element_count
    rows = offsets // C
    classes = offsets - rows * C

    targets = tl.load(target_ptr + rows, mask=mask, other=0)
    valid_target = (targets >= 0) & (targets < C)
    if USE_DEVICE_ASSERT:
        invalid_count = tl.sum((mask & ~valid_target).to(tl.int32), axis=0)
        tl.device_assert(
            invalid_count == 0,
            "multi_margin_loss: target index is out of bounds",
        )

    safe_targets = tl.where(valid_target, targets, 0)
    target_values = tl.load(
        input_ptr + rows * C + safe_targets,
        mask=mask & valid_target,
        other=0.0,
    ).to(acc_dtype)
    values = tl.load(input_ptr + offsets, mask=mask, other=0.0).to(acc_dtype)
    z = margin - target_values + values
    active = mask & valid_target & (classes != safe_targets) & (z > 0)
    terms = tl.where(active, z, 0.0)
    if P == 2:
        terms = terms * terms

    if HAS_WEIGHT:
        target_weights = tl.load(
            weight_ptr + safe_targets,
            mask=mask & valid_target,
            other=0.0,
        ).to(acc_dtype)
        terms = terms * target_weights

    total = tl.sum(terms, axis=0) / C.to(acc_dtype)
    if REDUCTION == 1:
        total /= N.to(acc_dtype)
    tl.store(output_ptr, total)


def _launch_hygon_forward(
    input, target, weight, N, C, p, margin, reduction, output, use_device_assert
):
    if N > 1 and reduction != 0 and N * C <= _HYGON_FUSED_REDUCED_MAX_ELEMENTS:
        weight_ptr = input if weight is None else weight
        has_weight = weight is not None
        _multi_margin_loss_hygon_fused_reduced_kernel[(1,)](
            input,
            target,
            weight_ptr,
            output,
            N,
            C,
            margin,
            P=p,
            REDUCTION=reduction,
            HAS_WEIGHT=has_weight,
            USE_DEVICE_ASSERT=use_device_assert,
            BLOCK_NC=triton.next_power_of_2(N * C),
        )
        return
    tile_config = _full_class_tile_config(N, C) if N > 1 else None
    if tile_config is not None:
        return _launch_tiled_forward(
            input,
            target,
            weight,
            N,
            C,
            p,
            margin,
            reduction,
            output,
            use_device_assert,
            tile_config,
        )
    return _launch_forward(
        input, target, weight, N, C, p, margin, reduction, output, use_device_assert
    )


def _launch_hygon_backward(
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
    grid_size = min(
        triton.cdiv(N, _HYGON_ROWS_BLOCK_N),
        _MAX_GRID_SIZE,
    )
    _multi_margin_loss_rows_backward_kernel[(grid_size,)](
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
        USE_DEVICE_ASSERT=use_device_assert,
        BLOCK_N=_HYGON_ROWS_BLOCK_N,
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
    logger.debug("GEMS_HYGON MULTI_MARGIN_LOSS")
    return _forward(
        input, target, p, margin, weight, reduction, launch=_launch_hygon_forward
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
    logger.debug("GEMS_HYGON MULTI_MARGIN_LOSS_OUT")
    return _forward(
        input,
        target,
        p,
        margin,
        weight,
        reduction,
        out=out,
        launch=_launch_hygon_forward,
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
    logger.debug("GEMS_HYGON MULTI_MARGIN_LOSS_BACKWARD")
    return _backward(
        grad_output,
        input,
        target,
        p,
        margin,
        weight,
        reduction,
        launch=_launch_hygon_backward,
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
    logger.debug("GEMS_HYGON MULTI_MARGIN_LOSS_BACKWARD_OUT")
    return _backward(
        grad_output,
        input,
        target,
        p,
        margin,
        weight,
        reduction,
        grad_input=grad_input,
        launch=_launch_hygon_backward,
    )
