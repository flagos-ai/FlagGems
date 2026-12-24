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

from flag_gems import runtime
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.type_utils import convert_scalar_to_dtype

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, 1, 2, "DEFAULT")])
@triton.jit
def clamp_func_tensor(x, mini, maxi):
    return tl.minimum(
        maxi,
        tl.maximum(mini, x.to(tl.float32), propagate_nan=tl.PropagateNan.ALL),
        propagate_nan=tl.PropagateNan.ALL,
    )


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def clamp_func_min_tensor(x, mini):
    return tl.maximum(mini, x.to(tl.float32), propagate_nan=tl.PropagateNan.ALL)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def clamp_func_max_tensor(x, maxi):
    return tl.minimum(maxi, x.to(tl.float32), propagate_nan=tl.PropagateNan.ALL)


def clamp_tensor(A, mini=None, maxi=None):
    logger.debug("GEMS CLAMP_TENSOR")
    if mini is None and maxi is None:
        raise ValueError("At least one of mini or maxi must not be None")
    elif mini is None:
        return clamp_func_max_tensor(A, maxi)
    elif maxi is None:
        return clamp_func_min_tensor(A, mini)
    else:
        return clamp_func_tensor(A, mini, maxi)


def clamp_tensor_(A, mini=None, maxi=None):
    logger.debug("GEMS CLAMP__TENSOR")
    if mini is None and maxi is None:
        raise ValueError("At least one of mini or maxi must not be None")
    elif mini is None:
        return clamp_func_max_tensor(A, maxi, out0=A)
    elif maxi is None:
        return clamp_func_min_tensor(A, mini, out0=A)
    else:
        return clamp_func_tensor(A, mini, maxi, out0=A)


@pointwise_dynamic(
    is_tensor=[True, False, False], promotion_methods=[(0, 1, 2, "DEFAULT")]
)
@triton.jit
def clamp_func(x, mini, maxi):
    return tl.minimum(
        maxi,
        tl.maximum(mini, x.to(tl.float32), propagate_nan=tl.PropagateNan.ALL),
        propagate_nan=tl.PropagateNan.ALL,
    )


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def clamp_func_min(x, mini):
    return tl.maximum(mini, x.to(tl.float32), propagate_nan=tl.PropagateNan.ALL)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def clamp_func_max(x, maxi):
    return tl.minimum(maxi, x.to(tl.float32), propagate_nan=tl.PropagateNan.ALL)


class ClampMinFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, mini):
        ctx.save_for_backward(A)
        ctx.mini = mini
        return clamp_func_min(A, mini)

    @staticmethod
    def backward(ctx, grad_output):
        # ``aten::clamp_min`` has no standalone backward operator, so the
        # gradient runs a Triton kernel from
        # ``flag_gems.ops.clamp_min_backward``.
        (A,) = ctx.saved_tensors
        from flag_gems.ops.clamp_min_backward import clamp_min_backward

        return clamp_min_backward(grad_output, A, ctx.mini), None


def clamp_min(A, mini):
    logger.debug("GEMS CLAMP_MIN")
    if mini is None:
        raise ValueError("Mini must not be None")
    # ATen casts integral scalars to the tensor's dtype before the op; match
    # its overflow rules here (see convert_scalar_to_dtype).
    mini = convert_scalar_to_dtype(mini, A.dtype)
    if torch.is_grad_enabled() and A.requires_grad:
        return ClampMinFunction.apply(A, mini)
    return clamp_func_min(A, mini)


def clamp_min_(A, mini):
    logger.debug("GEMS CLAMP__MIN")
    if mini is None:
        raise ValueError("Mini must not be None")
    mini = convert_scalar_to_dtype(mini, A.dtype)
    return clamp_func_min(A, mini, out0=A)


class ClampFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, mini, maxi):
        ctx.save_for_backward(A)
        ctx.mini = mini
        ctx.maxi = maxi
        if mini is None:
            return clamp_func_max(A, maxi)
        if maxi is None:
            return clamp_func_min(A, mini)
        return clamp_func(A, mini, maxi)

    @staticmethod
    def backward(ctx, grad_output):
        # ``aten::clamp`` has no standalone backward operator, so the gradient
        # runs a Triton kernel from ``flag_gems.ops.clamp_backward``. A missing
        # bound degrades to the clamp_min / clamp_max gradient, as ATen does.
        (A,) = ctx.saved_tensors
        from flag_gems.ops.clamp_backward import clamp_backward

        return clamp_backward(grad_output, A, ctx.mini, ctx.maxi), None, None


def clamp(A, mini=None, maxi=None):
    logger.debug("GEMS CLAMP")
    if mini is None and maxi is None:
        raise ValueError("At least one of mini or maxi must not be None")
    # Same scalar-conversion contract as clip (see convert_scalar_to_dtype).
    # Convert before the autograd dispatch so the bounds saved on ctx match the
    # dtype the backward kernel compares against.
    if maxi is not None:
        maxi = convert_scalar_to_dtype(maxi, A.dtype)
    if mini is not None:
        mini = convert_scalar_to_dtype(mini, A.dtype)
    if torch.is_grad_enabled() and A.requires_grad:
        return ClampFunction.apply(A, mini, maxi)
    elif mini is None:
        return clamp_func_max(A, maxi)
    elif maxi is None:
        return clamp_func_min(A, mini)
    else:
        return clamp_func(A, mini, maxi)


def clamp_(A, mini=None, maxi=None):
    logger.debug("GEMS CLAMP_")
    if mini is None and maxi is None:
        raise ValueError("At least one of mini or maxi must not be None")
    if maxi is not None:
        maxi = convert_scalar_to_dtype(maxi, A.dtype)
    if mini is not None:
        mini = convert_scalar_to_dtype(mini, A.dtype)
    if mini is None:
        return clamp_func_max(A, maxi, out0=A)
    elif maxi is None:
        return clamp_func_min(A, mini, out0=A)
    else:
        return clamp_func(A, mini, maxi, out0=A)


if runtime.device.vendor_name == "kunlunxin":
    from _kunlunxin.utils.clamp_bounds import with_bounds

    clamp_func = with_bounds(clamp_func, "both", False)
    clamp_func_tensor = with_bounds(clamp_func_tensor, "both", True)
    clamp_func_min = with_bounds(clamp_func_min, "min", False)
    clamp_func_min_tensor = with_bounds(clamp_func_min_tensor, "min", True)
    clamp_func_max = with_bounds(clamp_func_max, "max", False)
    clamp_func_max_tensor = with_bounds(clamp_func_max_tensor, "max", True)
