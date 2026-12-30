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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, "COMPLEX_TO_FLOAT")])
@triton.jit
def abs_func(x):
    return tl.abs(x)


@libentry()
@triton.jit
def _abs_backward_kernel(
    grad_output_ptr,
    input_ptr,
    grad_input_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    LARGE: tl.constexpr,
):
    pid = tl.program_id(0)
    if LARGE:
        pid = pid.to(tl.int64)
    tile_start = pid * BLOCK_SIZE
    offsets = tile_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    grad_output = tl.load(grad_output_ptr + offsets, mask=mask, other=0.0)
    input = tl.load(input_ptr + offsets, mask=mask, other=0.0)
    sign = (input > 0).to(tl.float32) - (input < 0).to(tl.float32)
    tl.store(grad_input_ptr + offsets, grad_output * sign, mask=mask)


def abs_backward(grad_output, input):
    """Fused gradient of real abs: ``grad_output * sign(input)``."""
    logger.debug("GEMS_TSINGMICRO ABS_BACKWARD")
    if grad_output.device != input.device:
        raise ValueError("abs_backward: grad_output and input must be on one device")
    if grad_output.shape != input.shape:
        raise ValueError("abs_backward: grad_output and input must have the same shape")
    if grad_output.dtype != input.dtype:
        raise ValueError("abs_backward: grad_output and input must have the same dtype")

    input = input.contiguous()
    grad_output = grad_output.contiguous()
    grad_input = torch.empty_like(input, memory_format=torch.contiguous_format)
    n_elements = input.numel()
    if n_elements == 0:
        return grad_input

    block_size = 1024
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    with torch_device_fn.device(input.device):
        _abs_backward_kernel[grid](
            grad_output.reshape(-1),
            input.reshape(-1),
            grad_input.reshape(-1),
            n_elements,
            BLOCK_SIZE=block_size,
            LARGE=n_elements > 2147483647,
        )
    return grad_input


class AbsFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        input = input.contiguous()
        ctx.save_for_backward(input)
        return abs_func(input)

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        return abs_backward(grad_output, input)


def abs(A):
    logger.debug("GEMS_TSINGMICRO_TX81 ABS")
    if torch.is_grad_enabled() and A.requires_grad:
        return AbsFunction.apply(A)
    return abs_func(A)


def abs_(A):
    logger.debug("GEMS_TSINGMICRO_TX81 ABS_")
    abs_func(A, out0=A)
    return A
