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
from flag_gems.utils import libentry, tl_extra_shim

from ..utils.pointwise_dynamic import pointwise_dynamic

_acos = tl_extra_shim.acos
logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit()
def acos_kernel(x):
    # TODO: use flag_gems.utils.tl_extra_shim help apis
    return _acos(x.to(tl.float32))


@libentry()
@triton.jit
def _acos_backward_kernel(
    grad_output_ptr,
    input_ptr,
    grad_input_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    LARGE: tl.constexpr,
    CHUNK: tl.constexpr,
):
    pid = tl.program_id(0)
    if LARGE:
        pid = pid.to(tl.int64)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    grad_output = tl.load(grad_output_ptr + offsets, mask=mask, other=0.0)
    input = tl.load(input_ptr + offsets, mask=mask, other=0.0)

    # ATen keeps the square and the +1 in the input dtype, but evaluates the
    # reciprocal sqrt on an fp32 vector path and falls back to a scalar path
    # (sqrt rounded to the input dtype, then 1/x) for the last `chunk % 32`
    # elements of every chunk. Reproduce both, or those elements differ by
    # 1 ulp in low precision.
    product = (-input * input).to(input.dtype)
    radicand = (product + 1.0).to(input.dtype)
    value = radicand.to(tl.float32)
    vector_path = tl.rsqrt(value)
    scalar_path = 1.0 / tl.sqrt(value).to(input.dtype).to(tl.float32)
    # Each ATen block is CHUNK long except the last one, which holds the
    # remainder. The scalar tail is the last `block_len % 32` elements of
    # every block, so the last block needs its own (shorter) tail bound.
    block_start = (offsets // CHUNK) * CHUNK
    block_len = tl.minimum(CHUNK, n_elements - block_start)
    tail_start = block_len - (block_len % 32)
    tail = (block_len >= 32) & (offsets - block_start >= tail_start)
    inverse_sqrt = tl.where(tail, scalar_path, vector_path)
    # ATen rounds the reciprocal sqrt back to the input dtype before the
    # final multiply; keeping it in fp32 changes the result for ~30% of
    # elements in low precision.
    inverse_sqrt = inverse_sqrt.to(input.dtype)
    grad = (
        grad_output if grad_output.dtype == tl.float64 else grad_output.to(tl.float32)
    )
    grad_input = grad * (-inverse_sqrt.to(grad.dtype))
    tl.store(grad_input_ptr + offsets, grad_input, mask=mask)


def _aten_chunk(n_elements):
    """Chunk size used by the ATen elementwise kernel on this device."""
    num_blocks = min(-(-n_elements // 32768), 80)
    return -(-n_elements // num_blocks)


def acos_backward(grad_output, input):
    """Fused real acos gradient: ``-grad_output / sqrt(1 - input**2)``."""
    logger.debug("GEMS_TSINGMICRO ACOS_BACKWARD")
    if grad_output.device != input.device:
        raise ValueError("acos_backward: grad_output and input must be on one device")
    if grad_output.shape != input.shape:
        raise ValueError(
            "acos_backward: grad_output and input must have the same shape"
        )
    if grad_output.dtype != input.dtype:
        raise ValueError(
            "acos_backward: grad_output and input must have the same dtype"
        )

    input = input.contiguous()
    grad_output = grad_output.contiguous()
    grad_input = torch.empty_like(input, memory_format=torch.contiguous_format)
    n_elements = input.numel()
    if n_elements == 0:
        return grad_input

    block_size = 1024
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    with torch_device_fn.device(input.device):
        _acos_backward_kernel[grid](
            grad_output.reshape(-1),
            input.reshape(-1),
            grad_input.reshape(-1),
            n_elements,
            BLOCK_SIZE=block_size,
            LARGE=n_elements > 2147483647,
            CHUNK=_aten_chunk(n_elements),
        )
    return grad_input


class AcosFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        input = input.contiguous()
        ctx.save_for_backward(input)
        return acos_kernel(input)

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None
        return acos_backward(grad_output, input)


def acos(x):
    logger.debug("GEMS_TSINGMICRO_TX81 ACOS")
    if torch.is_grad_enabled() and x.requires_grad and not x.is_complex():
        return AcosFunction.apply(x)
    return acos_kernel(x)
