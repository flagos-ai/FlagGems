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

from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.scalar_promotion import (
    cast_operand,
    comparison_dtype,
    comparison_payload,
    kernel_dtype,
    pointwise_output,
)

logger = logging.getLogger(__name__)


@pointwise_dynamic(
    is_tensor=[True, True, False],
    dtypes=[None, None, tl.constexpr],
    promotion_methods=[(0, 1, "ALWAYS_BOOL")],
)
@triton.jit
def gt_func(x, y, DTYPE: tl.constexpr):
    return x.to(DTYPE) > y.to(DTYPE)


@pointwise_dynamic(
    is_tensor=[True, False, False, False],
    dtypes=[None, None, tl.constexpr, tl.constexpr],
    promotion_methods=[(0, 1, "ALWAYS_BOOL")],
)
@triton.jit
def gt_func_scalar(x, y, DTYPE: tl.constexpr, Y_BITS: tl.constexpr):
    return x.to(DTYPE) > cast_operand(y, DTYPE, Y_BITS)


def gt(A, B):
    logger.debug("GEMS GT")
    if not isinstance(B, torch.Tensor):
        return gt_scalar(A, B)
    dtype = comparison_dtype(A, B)
    out = pointwise_output((A, B), torch.bool)
    return gt_func(A, B, kernel_dtype(dtype), out0=out)


def gt_scalar(A, B):
    logger.debug("GEMS GT_SCALAR")
    dtype = comparison_dtype(A, B)
    out = pointwise_output((A,), torch.bool)
    value, is_bits = comparison_payload(B, dtype)
    return gt_func_scalar(A, value, kernel_dtype(dtype), is_bits, out0=out)


def _gt_write(receiver, other, scalar):
    dtype = comparison_dtype(receiver, other)
    pointwise_output((receiver, other), torch.bool, receiver)
    if scalar:
        value, is_bits = comparison_payload(other, dtype)
        return gt_func_scalar(
            receiver, value, kernel_dtype(dtype), is_bits, out0=receiver
        )
    return gt_func(receiver, other, kernel_dtype(dtype), out0=receiver)


def _is_fp8(t):
    return t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)


class _GtInplace(torch.autograd.Function):
    """Record the in-place write and its zero comparison gradients."""

    @staticmethod
    def forward(ctx, receiver, other, scalar):
        ctx.mark_dirty(receiver)
        if receiver.numel():
            if scalar:
                _gt_write(receiver, other, True)
            else:
                _gt_write(receiver, other, False)
        if not scalar:
            ctx.other_shape = other.shape
            ctx.other_dtype = other.dtype
            ctx.other_device = other.device
        return receiver

    @staticmethod
    def backward(ctx, grad_output):
        grad_receiver = (
            torch.zeros_like(grad_output) if ctx.needs_input_grad[0] else None
        )
        grad_other = (
            torch.zeros(ctx.other_shape, device=ctx.other_device, dtype=ctx.other_dtype)
            if ctx.needs_input_grad[1]
            else None
        )
        return grad_receiver, grad_other, None


def _gt_inplace(receiver, other, scalar):
    if torch.is_grad_enabled() and (
        receiver.requires_grad or (not scalar and other.requires_grad)
    ):
        # Reject leaves (and views of leaves) before writing, as native gt_ does.
        if receiver.requires_grad and receiver.is_leaf:
            raise RuntimeError(
                "a leaf Variable that requires grad is being used in an in-place operation."
            )
        if (
            receiver.requires_grad
            and receiver._base is not None
            and receiver._base.is_leaf
        ):
            raise RuntimeError(
                "a view of a leaf Variable that requires grad is being used in an in-place operation."
            )
        return _GtInplace.apply(receiver, other, scalar)

    if receiver.numel():
        if scalar:
            _gt_write(receiver, other, True)
        else:
            _gt_write(receiver, other, False)
    torch.autograd.graph.increment_version(receiver)
    return receiver


def gt_tensor_(A, B):
    logger.debug("GEMS GT__TENSOR")
    if _is_fp8(A):
        raise NotImplementedError("gt_ is not implemented for fp8 inputs")
    return _gt_inplace(A, B, False)


def gt_scalar_(A, B):
    logger.debug("GEMS GT__SCALAR")
    if _is_fp8(A):
        raise NotImplementedError("gt_ is not implemented for fp8 inputs")
    return _gt_inplace(A, B, True)
