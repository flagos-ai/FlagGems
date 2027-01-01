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

"""Ascend multi-margin loss with a row-tiled backward kernel."""

import functools
import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.multi_margin_loss import (
    _MAX_GRID_SIZE,
    _backward,
    _forward,
    _launch_backward,
)
from flag_gems.runtime.backend._ascend.utils import CORE_NUM
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


# Largest class dimension handled by the single-pass tile kernel. Rows keep a
# whole class range in one vector block; wider inputs fall back to the generic
# class-blocked kernel.
_MAX_BLOCK_C = 2048
_MAX_BLOCK_N = 8
# Elements per program. Every element materializes several fp32 temporaries
# (values, z, mask, term, offsets) that the compiler double-buffers, so the
# budget is set by the fp32 working set regardless of the input dtype: 2048
# elements stay inside the 192 KiB unified buffer, 4096 overflows it.
_TILE_ELEMENTS = 2048
_ACC_DTYPE = tl.float32


@libentry()
@triton.jit(do_not_specialize=["N", "C", "margin"])
def multi_margin_loss_backward_kernel(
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
    margin = margin.to(_ACC_DTYPE)
    classes = tl.arange(0, BLOCK_C)[None, :]
    class_mask = classes < C

    row_start = pid * BLOCK_N
    while row_start < N:
        rows = row_start + tl.arange(0, BLOCK_N)[:, None]
        row_mask = rows < N

        target = tl.load(target_ptr + rows, mask=row_mask, other=0).to(tl.int32)
        valid_target = (target >= 0) & (target < C)
        # Clamp instead of device-asserting: an Ascend device assert is not
        # recoverable. The host has already checked the target range.
        safe_target = tl.where(valid_target, target, 0)

        target_value = tl.load(
            input_ptr + rows * C + safe_target,
            mask=row_mask,
            other=0.0,
        ).to(_ACC_DTYPE)

        if HAS_WEIGHT:
            target_weight = tl.load(
                weight_ptr + safe_target,
                mask=row_mask,
                other=0.0,
            ).to(_ACC_DTYPE)
        else:
            target_weight = tl.full((BLOCK_N, 1), 1.0, _ACC_DTYPE)

        if REDUCTION == 0:
            grad_output = tl.load(
                grad_output_ptr + rows,
                mask=row_mask,
                other=0.0,
            ).to(_ACC_DTYPE)
        else:
            grad_output = tl.load(grad_output_ptr).to(_ACC_DTYPE)

        # Same association order as torch / the generic kernel so the rounding
        # of every element matches to within one fp32 ulp.
        scale = grad_output * target_weight / C.to(_ACC_DTYPE)
        if REDUCTION == 1:
            scale = scale / N.to(_ACC_DTYPE)

        values = tl.load(
            input_ptr + rows * C + classes,
            mask=row_mask & class_mask,
            other=0.0,
        ).to(_ACC_DTYPE)

        z = margin - target_value + values
        active = row_mask & class_mask & valid_target & (classes != safe_target)
        active = active & (z > 0)
        if P == 1:
            grads = tl.where(active, scale, 0.0)
        else:
            grads = tl.where(active, 2.0 * z * scale, 0.0)

        # The target column receives the negative sum of the remaining
        # columns, exactly like the generic kernel's trailing store.
        target_grad = -tl.sum(grads, axis=1)
        grads = tl.where(classes == safe_target, target_grad[:, None], grads)

        tl.store(
            grad_input_ptr + rows * C + classes,
            grads.to(grad_input_ptr.dtype.element_ty),
            mask=row_mask & class_mask,
        )
        row_start += row_stride


@functools.lru_cache(maxsize=128)
def _tile_config(N, C):
    block_c = triton.next_power_of_2(C)
    block_n = max(1, min(_MAX_BLOCK_N, _TILE_ELEMENTS // block_c, N))
    # Spread the rows over at least ~2 programs per vector core when there are
    # enough rows, so small class counts still fill the device.
    wanted = max(1, triton.cdiv(N, 2 * CORE_NUM))
    block_n = min(block_n, max(1, wanted))
    grid = min(triton.cdiv(N, block_n), _MAX_GRID_SIZE)
    return block_c, block_n, grid


def _launch_ascend_backward(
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
    if C > _MAX_BLOCK_C:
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
    block_c, block_n, grid = _tile_config(N, C)
    weight_ptr = input if weight is None else weight
    multi_margin_loss_backward_kernel[(grid,)](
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
        BLOCK_N=block_n,
        BLOCK_C=block_c,
    )


def multi_margin_loss(
    input: torch.Tensor,
    target: torch.Tensor,
    p=1,
    margin=1,
    weight=None,
    reduction=1,
) -> torch.Tensor:
    logger.debug("GEMS_ASCEND MULTI_MARGIN_LOSS")
    return _forward(
        input, target, p, margin, weight, reduction, use_device_assert=False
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
    logger.debug("GEMS_ASCEND MULTI_MARGIN_LOSS_OUT")
    return _forward(
        input, target, p, margin, weight, reduction, out=out, use_device_assert=False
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
    logger.debug("GEMS_ASCEND MULTI_MARGIN_LOSS_BACKWARD")
    return _backward(
        grad_output,
        input,
        target,
        p,
        margin,
        weight,
        reduction,
        launch=_launch_ascend_backward,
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
    logger.debug("GEMS_ASCEND MULTI_MARGIN_LOSS_BACKWARD_OUT")
    return _backward(
        grad_output,
        input,
        target,
        p,
        margin,
        weight,
        reduction,
        grad_input=grad_input,
        launch=_launch_ascend_backward,
        use_device_assert=False,
    )
