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
from functools import wraps

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.scalar_promotion import (
    FP8_STORAGE_DTYPES,
    cast_operand,
    checked_clamp_scalar,
    kernel_dtype,
    pointwise_output,
    promoted_dtypes,
    scalar_payload,
)

logger = logging.getLogger(__name__)


@pointwise_dynamic(
    is_tensor=[True, True, True, False],
    dtypes=[None, None, None, tl.constexpr],
    promotion_methods=[(0, 1, 2, "DEFAULT")],
)
@triton.jit
def clamp_func_tensor(x, mini, maxi, DTYPE: tl.constexpr):
    return tl.minimum(
        maxi.to(DTYPE),
        tl.maximum(mini.to(DTYPE), x.to(DTYPE), propagate_nan=tl.PropagateNan.ALL),
        propagate_nan=tl.PropagateNan.ALL,
    )


@pointwise_dynamic(
    is_tensor=[True, True, False, False],
    dtypes=[None, None, tl.constexpr, tl.constexpr],
    promotion_methods=[(0, 1, "DEFAULT")],
)
@triton.jit
def clamp_bound_tensor(x, bound, DTYPE: tl.constexpr, IS_MIN: tl.constexpr):
    if IS_MIN:
        return tl.maximum(
            bound.to(DTYPE), x.to(DTYPE), propagate_nan=tl.PropagateNan.ALL
        )
    return tl.minimum(bound.to(DTYPE), x.to(DTYPE), propagate_nan=tl.PropagateNan.ALL)


@pointwise_dynamic(
    is_tensor=[True, False, False, False, False, False],
    dtypes=[None, None, None, tl.constexpr, tl.constexpr, tl.constexpr],
    promotion_methods=[(0, 1, 2, "DEFAULT")],
)
@triton.jit
def clamp_func(
    x, mini, maxi, DTYPE: tl.constexpr, MIN_BITS: tl.constexpr, MAX_BITS: tl.constexpr
):
    low = cast_operand(mini, DTYPE, MIN_BITS)
    high = cast_operand(maxi, DTYPE, MAX_BITS)
    return tl.minimum(
        high,
        tl.maximum(low, x.to(DTYPE), propagate_nan=tl.PropagateNan.ALL),
        propagate_nan=tl.PropagateNan.ALL,
    )


@pointwise_dynamic(
    is_tensor=[True, False, False, False, False],
    dtypes=[None, None, tl.constexpr, tl.constexpr, tl.constexpr],
    promotion_methods=[(0, 1, "DEFAULT")],
)
@triton.jit
def clamp_bound_scalar(
    x, bound, DTYPE: tl.constexpr, IS_BITS: tl.constexpr, IS_MIN: tl.constexpr
):
    value = cast_operand(bound, DTYPE, IS_BITS)
    if IS_MIN:
        return tl.maximum(value, x.to(DTYPE), propagate_nan=tl.PropagateNan.ALL)
    return tl.minimum(value, x.to(DTYPE), propagate_nan=tl.PropagateNan.ALL)


def _is_ascend_fp64(A):
    return A.dtype == torch.float64 and A.device.type == "npu"


def _ascend_fp64_clamp_grad(grad_output, A, mini, maxi):
    from flag_gems.runtime.backend._ascend.clamp_fp64 import scalar_backward

    return scalar_backward(grad_output, A, mini, maxi)


def _lone_nan_scalar_bound(mini, maxi):
    if (mini is None) == (maxi is None):
        return False
    bound = maxi if mini is None else mini
    return isinstance(bound, float) and math.isnan(bound)


def _with_clamp_scalar_nan(backend_clamp, shared_clamp):
    @wraps(backend_clamp)
    def clamp_scalar(A, mini=None, maxi=None):
        if _lone_nan_scalar_bound(mini, maxi):
            return shared_clamp(A, mini, maxi)
        return backend_clamp(A, mini, maxi)

    return clamp_scalar


def _clamp_impl(
    A, mini=None, maxi=None, *, tensor_bounds=False, out=None, one_bound_op=False
):
    if mini is None and maxi is None:
        raise ValueError("At least one of mini or maxi must not be None")
    operands = (A,) + tuple(x for x in (mini, maxi) if x is not None)
    _, dtype = promoted_dtypes(*operands, allow_fp8_storage=True)
    if (
        not tensor_bounds
        and _is_ascend_fp64(A)
        and dtype == torch.float64
        and (out is None or out.dtype == torch.float64)
    ):
        from flag_gems.runtime.backend._ascend.clamp_fp64 import (
            scalar_forward,
            scalar_output,
        )

        output = (
            scalar_output(A) if out is None else pointwise_output(operands, dtype, out)
        )
        return scalar_forward(A, mini, maxi, output, one_bound_op=one_bound_op)
    output = pointwise_output(operands, dtype, out)
    if tensor_bounds and _is_ascend_fp64(A) and output.dtype == torch.float64:
        from flag_gems.runtime.backend._ascend.clamp_fp64 import (
            supports_tensor_bounds,
            tensor_forward,
        )

        if supports_tensor_bounds(A, mini, maxi):
            return tensor_forward(A, mini, maxi, output)
    # FP8 is the storage dtype. Widen once for comparison and write back
    # through the preallocated FP8 output, matching the original clamp path.
    scalar_dtype = torch.float32 if dtype in FP8_STORAGE_DTYPES else dtype
    compute = kernel_dtype(scalar_dtype)
    if tensor_bounds:
        if mini is not None and maxi is not None:
            return clamp_func_tensor(A, mini, maxi, compute, out0=output)
        bound = maxi if mini is None else mini
        return clamp_bound_tensor(A, bound, compute, mini is not None, out0=output)
    # Only clamp(Scalar) treats a lone NaN as an unbounded side. Keep
    # the original bound in the autograd context for the inclusive VJP.
    if not one_bound_op and _lone_nan_scalar_bound(mini, maxi):
        if mini is None:
            maxi = math.inf
        else:
            mini = -math.inf
    if mini is not None:
        mini, min_bits = scalar_payload(
            checked_clamp_scalar(mini, scalar_dtype), scalar_dtype
        )
    if maxi is not None:
        maxi, max_bits = scalar_payload(
            checked_clamp_scalar(maxi, scalar_dtype), scalar_dtype
        )
    if mini is not None and maxi is not None:
        return clamp_func(A, mini, maxi, compute, min_bits, max_bits, out0=output)
    bound, bits = (maxi, max_bits) if mini is None else (mini, min_bits)
    return clamp_bound_scalar(A, bound, compute, bits, mini is not None, out0=output)


def clamp_tensor(A, mini=None, maxi=None):
    logger.debug("GEMS CLAMP_TENSOR")
    return _clamp_impl(A, mini, maxi, tensor_bounds=True)


def clamp_tensor_(A, mini=None, maxi=None):
    logger.debug("GEMS CLAMP__TENSOR")
    return _clamp_impl(A, mini, maxi, tensor_bounds=True, out=A)


class ClampMinFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, mini):
        ctx.save_for_backward(A)
        ctx.mini = mini
        return _clamp_impl(A, mini=mini, one_bound_op=True)

    @staticmethod
    def backward(ctx, grad_output):
        # ``aten::clamp_min`` has no standalone backward operator, so the
        # gradient runs a Triton kernel from
        # ``flag_gems.ops.clamp_min_backward``.
        (A,) = ctx.saved_tensors
        if _is_ascend_fp64(A) and grad_output.dtype == torch.float64:
            return _ascend_fp64_clamp_grad(grad_output, A, ctx.mini, None), None
        from flag_gems.ops.clamp_min_backward import clamp_min_backward

        return clamp_min_backward(grad_output, A, ctx.mini), None


def clamp_min(A, mini):
    logger.debug("GEMS CLAMP_MIN")
    if mini is None:
        raise ValueError("Mini must not be None")
    if torch.is_grad_enabled() and A.requires_grad:
        return ClampMinFunction.apply(A, mini)
    return _clamp_impl(A, mini=mini, one_bound_op=True)


def clamp_min_(A, mini):
    logger.debug("GEMS CLAMP__MIN")
    return _clamp_impl(A, mini=mini, out=A, one_bound_op=True)


class ClampFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, mini, maxi):
        ctx.save_for_backward(A)
        ctx.mini = mini
        ctx.maxi = maxi
        return _clamp_impl(A, mini, maxi)

    @staticmethod
    def backward(ctx, grad_output):
        # ``aten::clamp`` has no standalone backward operator, so the gradient
        # runs a Triton kernel from ``flag_gems.ops.clamp_backward``. A missing
        # bound degrades to the clamp_min / clamp_max gradient, as ATen does.
        (A,) = ctx.saved_tensors
        if _is_ascend_fp64(A) and grad_output.dtype == torch.float64:
            return (
                _ascend_fp64_clamp_grad(grad_output, A, ctx.mini, ctx.maxi),
                None,
                None,
            )
        from flag_gems.ops.clamp_backward import clamp_backward

        return clamp_backward(grad_output, A, ctx.mini, ctx.maxi), None, None


def clamp(A, mini=None, maxi=None):
    logger.debug("GEMS CLAMP")
    if torch.is_grad_enabled() and A.requires_grad:
        return ClampFunction.apply(A, mini, maxi)
    return _clamp_impl(A, mini, maxi)


def clamp_(A, mini=None, maxi=None):
    logger.debug("GEMS CLAMP_")
    return _clamp_impl(A, mini, maxi, out=A)


if runtime.device.vendor_name == "kunlunxin":
    from _kunlunxin.utils.clamp_bounds import with_bounds_functions

    (
        clamp_func_tensor,
        clamp_bound_tensor,
        clamp_func,
        clamp_bound_scalar,
    ) = with_bounds_functions(
        clamp_func_tensor,
        clamp_bound_tensor,
        clamp_func,
        clamp_bound_scalar,
    )
