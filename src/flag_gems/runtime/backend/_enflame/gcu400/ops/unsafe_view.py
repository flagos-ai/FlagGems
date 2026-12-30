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
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.indexing import contiguous_strides
from flag_gems.utils.shape_utils import computeStride

logger = logging.getLogger(__name__)
_as_strided = torch.as_strided
_is_grad_enabled = torch.is_grad_enabled


@triton.jit
def _strided_offset(index, shape: tl.constexpr, strides: tl.constexpr):
    remaining = index.to(tl.int64)
    result = tl.full(index.shape, 0, tl.int64)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        result += remaining % shape[axis] * strides[axis]
        remaining //= shape[axis]
    return result


@triton.jit
def _copy_strided_kernel(
    source,
    destination,
    count,
    shape: tl.constexpr,
    strides: tl.constexpr,
    block: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    offset = _strided_offset(index, shape, strides)
    value = tl.load(source + offset, index < count, other=0)
    tl.store(destination + index, value, index < count)


def _logical_copy(grad_output, shape):
    neg = bool(grad_output.is_neg())
    conj = bool(grad_output.is_conj())
    src = grad_output
    # Toggle the logical flags on metadata so the copy reads raw storage, then
    # reapply them to the dense result, preserving native flag semantics.
    if conj:
        src = src.conj()
    if neg:
        src = src._neg_view()
    if src.is_complex():
        if src.dtype == torch.complex64:
            real_dtype = torch.float32
        elif src.dtype == torch.complex128:
            real_dtype = torch.float64
        else:
            real_dtype = torch.float16
        src = torch.view_as_real(src)
        out = torch.empty(src.shape, dtype=real_dtype, device=src.device)
        n = out.numel()
        if n:
            with torch_device_fn.device(src.device):
                _copy_strided_kernel[(triton.cdiv(n, 256),)](
                    src, out, n, tuple(src.shape), tuple(src.stride()), 256
                )
        result = torch.view_as_complex(out).reshape(shape)
    else:
        out = torch.empty(shape, dtype=src.dtype, device=src.device)
        n = out.numel()
        if n:
            with torch_device_fn.device(src.device):
                _copy_strided_kernel[(triton.cdiv(n, 256),)](
                    src, out, n, tuple(src.shape), tuple(src.stride()), 256
                )
        result = out
    if conj:
        result = result.conj()
    if neg:
        result = result._neg_view()
    return result


def unsafe_view_backward(grad_output, input_shape):
    """Reshape a contiguous upstream gradient as a view; otherwise copy it.

    The contiguous result aliases grad_output, matching ATen's view derivative.
    """
    input_shape = tuple(input_shape)
    if math.prod(input_shape) != grad_output.numel():
        raise RuntimeError("invalid backward view shape")
    if grad_output.is_contiguous():
        return torch.as_strided(
            grad_output, input_shape, contiguous_strides(input_shape)
        )
    return _logical_copy(grad_output, input_shape)


def _view_forward(x, size):
    size = list(size)
    if size.count(-1) > 1:
        raise RuntimeError("multiple inferred dimensions")
    if -1 in size:
        known = math.prod((n for n in size if n != -1))
        if known == 0 or x.numel() % known:
            raise RuntimeError("invalid view shape")
        size[size.index(-1)] = x.numel() // known
    if math.prod(size) != x.numel():
        raise RuntimeError("invalid view shape")
    strides = computeStride(x.shape, x.stride(), size)
    if strides is None:
        raise RuntimeError("unsafe view requires compatible strides")
    # set_ binds storage without creating a differentiable view of x. Native
    # _unsafe_view has an independent version counter and permits output writes.
    out = torch.empty(0, dtype=x.dtype, device=x.device)
    out.set_(x.untyped_storage(), x.storage_offset(), tuple(size), strides)
    if x.is_conj():
        out = out.conj()
    if x.is_neg():
        out = out._neg_view()
    # Drop the view relationship introduced by the logical flags while
    # retaining the flags, storage and independent version counter.
    return out.detach() if x.is_conj() or x.is_neg() else out


class IndexBackwardFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, size):
        ctx.input_shape = x.shape
        ctx.input_strides = contiguous_strides(tuple(x.shape))
        return _view_forward(x, size)

    @staticmethod
    def backward(ctx, grad):
        if _is_grad_enabled():
            return _once_backward(ctx, grad)
        input_shape = ctx.input_shape
        if grad.shape == input_shape:
            return grad, None
        if not grad.is_contiguous():
            return unsafe_view_backward(grad, input_shape), None
        return _as_strided(grad, input_shape, ctx.input_strides), None


@torch.autograd.function.once_differentiable
def _once_backward(ctx, grad):
    return IndexBackwardFunction.backward(ctx, grad)


def unsafe_view(self, size):
    logger.debug("GEMS_ENFLAME_GCU400 UNSAFE_VIEW")
    size = tuple(size)
    if torch.is_grad_enabled() and self.requires_grad:
        return IndexBackwardFunction.apply(self, size)
    return _view_forward(self, size)


__all__ = ["unsafe_view", "unsafe_view_backward"]
