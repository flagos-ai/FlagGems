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

from ..utils.pointwise_dynamic import pointwise_dynamic
from .asin import (
    _ATEN_VECTOR_WIDTH,
    _correctly_rounded_reciprocal,
    _correctly_rounded_sqrt,
    _memory_order_perm,
)

logger = logging.getLogger(__name__)

_LOWP_DTYPES = (torch.float16, torch.bfloat16)
# torch_txda's elementwise kernels launch min(ceil(numel / 32768), 80) blocks,
# give each block one contiguous chunk of the memory order, and hand that
# chunk's trailing ``chunk % 32`` elements to a scalar loop.
_ATEN_ELEMENTS_PER_BLOCK = 32768
_ATEN_MAX_BLOCKS = 80


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def rsqrt_func(x):
    return 1.0 / tl.sqrt(x.to(tl.float32))


@triton.jit
def _rsqrt_vector_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    """torch_txda's fp32 vector loop: round(1 / round(sqrt(x))), then round."""
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n_elements
    x = tl.load(x_ptr + idx, mask=mask, other=1.0)
    root = _correctly_rounded_sqrt(x.to(tl.float32))
    out = _correctly_rounded_reciprocal(root)
    tl.store(out_ptr + idx, out.to(x.dtype), mask=mask)


@triton.jit
def _rsqrt_scalar_kernel(
    x_ptr,
    out_ptr,
    n_scalar,
    num_chunks,
    chunk,
    full_tail,
    full_tail_start,
    last_tail_start,
    BLOCK: tl.constexpr,
):
    """torch_txda's scalar loop: sqrt rounded to the tensor dtype, then 1/root."""
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = j < n_scalar
    full_total = (num_chunks - 1) * full_tail
    in_last_chunk = j >= full_total
    divisor = tl.maximum(full_tail, 1)
    chunk_id = tl.where(in_last_chunk, num_chunks - 1, j // divisor)
    offset = tl.where(
        in_last_chunk,
        last_tail_start + (j - full_total),
        full_tail_start + j % divisor,
    )
    idx = chunk_id.to(tl.int64) * chunk + offset
    x = tl.load(x_ptr + idx, mask=mask, other=1.0)
    root = _correctly_rounded_sqrt(x.to(tl.float32)).to(x.dtype)
    out = _correctly_rounded_reciprocal(root.to(tl.float32))
    tl.store(out_ptr + idx, out.to(x.dtype), mask=mask)


def _rsqrt_lowp(x):
    """Reproduce torch_txda's low-precision rsqrt bit for bit.

    The device kernel evaluates an fp32 vector loop over every chunk's leading
    ``32 * k`` elements and a scalar loop, which rounds the square root to the
    tensor dtype before the reciprocal, over the chunk's trailing
    ``chunk % 32`` elements.  Triton's own ``tl.sqrt`` and ``/`` are 1-ulp
    approximations here, so both loops are reproduced with the correctly
    rounded primitives from ``asin``.
    """
    perm = _memory_order_perm(x)
    if perm:
        x_ordered = x.permute(*perm).contiguous()
    else:
        # 0-dim tensors have no permutation to apply.
        x_ordered = x.contiguous()
    out = torch.empty_like(x_ordered)
    n_elements = x_ordered.numel()
    if n_elements:
        block = 1024
        grid = (triton.cdiv(n_elements, block),)
        num_chunks = min(
            triton.cdiv(n_elements, _ATEN_ELEMENTS_PER_BLOCK), _ATEN_MAX_BLOCKS
        )
        chunk = triton.cdiv(n_elements, num_chunks)
        full_tail = chunk % _ATEN_VECTOR_WIDTH
        last_chunk = n_elements - (num_chunks - 1) * chunk
        last_tail = last_chunk % _ATEN_VECTOR_WIDTH
        n_scalar = (num_chunks - 1) * full_tail + last_tail
        with torch_device_fn.device(x_ordered.device):
            _rsqrt_vector_kernel[grid](
                x_ordered, out, n_elements, BLOCK=block, num_warps=4
            )
            if n_scalar:
                _rsqrt_scalar_kernel[(triton.cdiv(n_scalar, block),)](
                    x_ordered,
                    out,
                    n_scalar,
                    num_chunks,
                    chunk,
                    full_tail,
                    chunk - full_tail,
                    last_chunk - last_tail,
                    BLOCK=block,
                    num_warps=4,
                )
    if perm != tuple(range(x.dim())):
        inverse = tuple(perm.index(d) for d in range(x.dim()))
        out = out.permute(*inverse)
    return out


def _rsqrt_impl(x):
    if x.dtype in _LOWP_DTYPES:
        return _rsqrt_lowp(x)
    return rsqrt_func(x)


@pointwise_dynamic(is_tensor=[True, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def rsqrt_backward_func(grad, result):
    # ATen builds rsqrt's adjoint from the saved forward result as
    # ``grad * (-0.5 * result.pow(3))``.  torch_txda's pow evaluates the cube in
    # fp32 for fp16 and rounds once to fp16 before the final multiply, but
    # multiplies stepwise in bfloat16; both chains are reproduced here.
    grad_f32 = grad.to(tl.float32)
    result_f32 = result.to(tl.float32)
    if result.dtype == tl.bfloat16:
        cube = (result_f32 * result_f32).to(tl.bfloat16)
        cube = (cube.to(tl.float32) * result_f32).to(tl.bfloat16)
        derivative = (cube.to(tl.float32) * -0.5).to(tl.bfloat16)
    else:
        derivative = (((-0.5 * result_f32) * result_f32) * result_f32).to(result.dtype)
    return (grad_f32 * derivative.to(tl.float32)).to(grad.dtype)


class RsqrtAutogradFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A):
        result = _rsqrt_impl(A)
        ctx.save_for_backward(result)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        (result,) = ctx.saved_tensors
        return rsqrt_backward(grad_output, result)


def rsqrt(A):
    logger.debug("GEMS_TSINGMICRO_TX81 RSQRT")
    if torch.is_grad_enabled() and A.requires_grad:
        return RsqrtAutogradFunction.apply(A)
    return _rsqrt_impl(A)


def rsqrt_backward(grad, result):
    """Fused -0.5 * grad * result**3, matching ATen's per-dtype roundings."""
    logger.debug("GEMS_TSINGMICRO RSQRT_BACKWARD")
    return rsqrt_backward_func(grad, result)


def rsqrt_(A):
    logger.debug("GEMS_TSINGMICRO_TX81 RSQRT_")
    if A.dtype in _LOWP_DTYPES:
        A.copy_(_rsqrt_lowp(A))
        return A
    return rsqrt_func(A, out0=A)
