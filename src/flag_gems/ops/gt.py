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
from flag_gems.utils.scalar_utils import wrap_scalar_to_dtype

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, 1, "ALWAYS_BOOL")])
@triton.jit
def gt_func(x, y):
    # Compare in a dtype that does not discard information: FP32 represents
    # fp16/bf16 exactly, but it rounds integers above 2**24 (so distinct ids
    # can compare in the wrong order) and truncates fp64 values.  Integer
    # operands must therefore stay in an integer type, and fp64 must stay in
    # fp64.  Mirrors eq_func in ops/eq.py.
    if x.dtype.is_fp64() or y.dtype.is_fp64():
        return x.to(tl.float64) > y.to(tl.float64)
    elif x.dtype.is_floating() or y.dtype.is_floating():
        return x.to(tl.float32) > y.to(tl.float32)
    elif x.dtype.is_int_unsigned() or y.dtype.is_int_unsigned():
        # Unsigned values above 2**63 flip sign when reinterpreted as int64,
        # so an int64 compare orders them backwards; uint64 keeps the
        # magnitude intact. Same for every unsigned width.
        return x.to(tl.uint64) > y.to(tl.uint64)
    else:
        return x.to(tl.int64) > y.to(tl.int64)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "ALWAYS_BOOL")])
@triton.jit
def gt_func_scalar(x, y):
    # A floating-point scalar promotes the comparison to floating point (it
    # must not be truncated to an integer), while an integer scalar keeps
    # integer semantics so that large integer values stay exact.
    # ATen rounds wrapped scalars to the floating tensor's precision first.
    if x.dtype.is_fp16() or x.dtype.is_bf16():
        y = y.to(x.dtype)
    if y.dtype.is_floating() or x.dtype.is_floating():
        if x.dtype.is_fp64() or y.dtype.is_fp64():
            return x.to(tl.float64) > y.to(tl.float64)
        return x.to(tl.float32) > y.to(tl.float32)
    return x.to(tl.int64) > y.to(tl.int64)


def gt(A, B):
    logger.debug("GEMS GT")
    if isinstance(B, torch.Tensor):
        return gt_func(A, B)
    return gt_scalar(A, B)


def gt_scalar(A, B):
    logger.debug("GEMS GT_SCALAR")
    return gt_func_scalar(A, wrap_scalar_to_dtype(B, A.dtype))


def _is_fp8(t):
    return t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)


class _GtInplace(torch.autograd.Function):
    """Record the in-place write and its zero comparison gradients."""

    @staticmethod
    def forward(ctx, receiver, other, scalar):
        ctx.mark_dirty(receiver)
        if receiver.numel():
            if scalar:
                gt_func_scalar(receiver, other, out0=receiver)
            else:
                gt_func(receiver, other, out0=receiver)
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
            gt_func_scalar(receiver, other, out0=receiver)
        else:
            gt_func(receiver, other, out0=receiver)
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
    return _gt_inplace(A, wrap_scalar_to_dtype(B, A.dtype), True)
