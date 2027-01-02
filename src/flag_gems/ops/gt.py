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
from functools import wraps

import torch
import triton
import triton.language as tl

from flag_gems.runtime import device as runtime_device
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.comparison import check_comparison_write, comparison_backward
from flag_gems.utils.scalar_promotion import (
    cast_operand,
    comparison_dtype,
    comparison_payload,
    kernel_dtype,
    narrow_ascend_weak_fp64_tensors,
    pointwise_output,
    scalar_payload,
)
from flag_gems.utils.scalar_utils import comparison_scalar, wrap_scalar_to_dtype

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


# Keep the two-argument kernels above for backend fallbacks.
# The generic gt entry points pass the ATen dtype and runtime scalar bits.
@pointwise_dynamic(
    is_tensor=[True, True, False],
    dtypes=[None, None, tl.constexpr],
    promotion_methods=[(0, 1, "ALWAYS_BOOL")],
)
@triton.jit
def _gt_tensor_typed(x, y, DTYPE: tl.constexpr):
    return x.to(DTYPE) > y.to(DTYPE)


@pointwise_dynamic(
    is_tensor=[True, False, False, False],
    dtypes=[None, None, tl.constexpr, tl.constexpr],
    promotion_methods=[(0, 1, "ALWAYS_BOOL")],
)
@triton.jit
def _gt_scalar_typed(x, y, DTYPE: tl.constexpr, Y_BITS: tl.constexpr):
    return x.to(DTYPE) > cast_operand(y, DTYPE, Y_BITS)


def gt(A, B):
    logger.debug("GEMS GT")
    if not isinstance(B, torch.Tensor):
        return gt_scalar(A, B)
    dtype = comparison_dtype(A, B)
    out = pointwise_output((A, B), torch.bool)
    if (
        A.device.type == "npu" or runtime_device.vendor_name == "iluvatar"
    ) and dtype == torch.float64:
        from flag_gems.runtime.backend._ascend.compare_fp64 import compare_tensor

        return compare_tensor(A, B, out, "gt")
    if (A.device.type == "npu" or runtime_device.vendor_name == "iluvatar") and (
        A.dtype == torch.float64 or B.dtype == torch.float64
    ):
        A, B = narrow_ascend_weak_fp64_tensors(A, B, dtype)
    return _gt_tensor_typed(A, B, kernel_dtype(dtype), out0=out)


def gt_scalar(A, B):
    logger.debug("GEMS GT_SCALAR")
    dtype = comparison_dtype(A, B)
    if dtype == torch.float64 and runtime_device.vendor_name == "iluvatar":
        from flag_gems.runtime.backend._ascend.compare_fp64 import compare_scalar

        return compare_scalar(A, B, "gt")
    out = pointwise_output((A,), torch.bool)
    value, is_bits = scalar_payload(comparison_scalar(B, dtype), dtype)
    return _gt_scalar_typed(A, value, kernel_dtype(dtype), is_bits, out0=out)


def gt_backward_(grad_output, other_shape=None, *, other_dtype=None, need_self=True):
    """Compute the zero derivatives of the in-place ATen gt_ comparison.

    The receiver uses the output shape. A broadcast tensor needs a gradient
    in its original shape and dtype. A scalar or frozen operand gets None.
    """
    logger.debug("GEMS GT_BACKWARD_")
    return comparison_backward(grad_output, other_shape, other_dtype, need_self)


def _write_inplace(receiver, other):
    scalar = not isinstance(other, torch.Tensor)
    dtype = comparison_dtype(receiver, other)
    pointwise_output((receiver, other), torch.bool, receiver)
    if scalar:
        value, is_bits = comparison_payload(other, dtype)
        return _gt_scalar_typed(
            receiver, value, kernel_dtype(dtype), is_bits, out0=receiver
        )
    return _gt_tensor_typed(receiver, other, kernel_dtype(dtype), out0=receiver)


class _GtInplace(torch.autograd.Function):
    """Record the in-place write and its zero comparison gradients."""

    @staticmethod
    def forward(ctx, receiver, other, write):
        ctx.mark_dirty(receiver)
        if receiver.numel():
            write(receiver, other)
        # The derivatives are constant, so backward needs no saved input values.
        ctx.other_shape = other.shape if ctx.needs_input_grad[1] else None
        ctx.other_dtype = other.dtype if ctx.needs_input_grad[1] else None
        return receiver

    @staticmethod
    def backward(ctx, grad_output):
        dx, dy = gt_backward_(
            grad_output,
            ctx.other_shape,
            other_dtype=ctx.other_dtype,
            need_self=ctx.needs_input_grad[0],
        )
        return dx, dy, None


def _gt_inplace(receiver, other, *, scalar, write=_write_inplace):
    """Keep validation, autograd and versioning independent of the device writer."""
    if receiver.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        raise NotImplementedError("gt_ is not implemented for fp8 inputs")
    if scalar:
        if isinstance(other, torch.Tensor):
            other = other.item()
        other = wrap_scalar_to_dtype(other, receiver.dtype)
        # Backend scalar kernels use flat offsets. Use indexed writes for views.
        if not receiver.is_contiguous():
            write = _write_inplace
    check_comparison_write(receiver, other)
    if torch.is_grad_enabled() and (
        receiver.requires_grad or (not scalar and other.requires_grad)
    ):
        return _GtInplace.apply(receiver, other, write)

    if receiver.numel():
        write(receiver, other)
    torch.autograd.graph.increment_version(receiver)
    return receiver


def gt_tensor_(A, B):
    logger.debug("GEMS GT_TENSOR_")
    return _gt_inplace(A, B, scalar=False)


def gt_scalar_(A, B):
    logger.debug("GEMS GT_SCALAR_")
    return _gt_inplace(A, B, scalar=True)


def _with_gt_autograd(write, *, scalar):
    """Use a backend's in-place writer inside the same autograd function."""

    @wraps(write)
    def wrapped(A, B):
        return _gt_inplace(A, B, scalar=scalar, write=write)

    return wrapped
