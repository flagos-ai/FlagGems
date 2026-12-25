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
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from ..utils.clamp_bounds import with_bounds
from ..utils.pointwise_dynamic import pointwise_dynamic
from .clamp_max import _checked_clamp_scalar
from .clamp_max import clamp_max as _clamp_max_forward
from .clamp_max import fill_nan_ as _fill_nan_
from .clamp_max_backward import clamp_max_backward
from .clamp_min_backward import clamp_min_backward

logger = logging.getLogger(__name__)

# clamp_max is a pure memory-bound elementwise op (reads 1 tensor + scalar,
# writes 1) whose only compute is a min. Without a tuned config the default
# codegen emits a tiny 256-element tile with no unrolling, badly underutilizing
# the XPU (~1000x slower than torch: 49ms vs 0.04ms on 4096^2). Use div.py's
# tuned recipe (larger buffer + unroll) but keep vectorization OPEN
# (isCloseVectorization=False): this op is 1-in/1-out so wide vector DMA (esp.
# packing fp16/bf16) is the bandwidth lever. Measured on 4096^2: vec-open fp16
# 0.092ms vs vec-closed 0.155ms; [10000,65536] fp16 1.43ms vs 5.29ms. Unlike
# addcdiv (3-in, vec-closed best), always measure per op.
clamp_max_config = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=False,
    unroll_num=8,
    kunlunAutoGrid=True,
)

clamp_tensor_config = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=False,
    unroll_num=8,
    kunlunAutoGrid=True,
)


@pointwise_dynamic(promotion_methods=[(0, 1, 2, "DEFAULT")], config=clamp_tensor_config)
@triton.jit
def clamp_func_tensor(x, mini, maxi):
    return tl.minimum(maxi, tl.maximum(mini, x))


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")], config=clamp_tensor_config)
@triton.jit
def clamp_func_min_tensor(x, mini):
    return tl.maximum(mini.to(tl.float32), x.to(tl.float32))


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")], config=clamp_tensor_config)
@triton.jit
def clamp_func_max_tensor(x, maxi):
    if x.dtype.is_floating() or maxi.dtype.is_floating():
        # Select NaN operands explicitly in fp32: on the bf16 lowering even
        # fp32 cast + propagate_nan drops a NaN from the second operand
        # (min(nan, bound) returned bound).  Keep fp64 at fp64 if present.
        if x.dtype == tl.float64 or maxi.dtype == tl.float64:
            xf = x.to(tl.float64)
            mf = maxi.to(tl.float64)
        else:
            xf = x.to(tl.float32)
            mf = maxi.to(tl.float32)
        r = tl.minimum(mf, xf)
        r = tl.where(xf == xf, r, xf)
        r = tl.where(mf == mf, r, mf)
    else:
        # Integral operands must compare exactly (no fp32 rounding).
        r = tl.minimum(maxi, x)
    return r


def _clamp_out_alloc_ok(a, *others):
    """True when the promoted clamp result is provably ``a`` itself in shape and
    dtype, so ``out0=torch.empty_like(a)`` is a valid pre-allocation.

    Level-③ gate (see clamp_max's out0 comment for levels ①/②): the benchmark
    passes three same-shape tensors, and for a vector/tensor bound every arg must
    match a in BOTH shape and dtype -- a shape-only or dtype-only check silently
    produces wrong values (broadcast or widening) while still "running".
    """
    return a.is_floating_point() and all(
        isinstance(o, torch.Tensor) and o.shape == a.shape and o.dtype == a.dtype
        for o in others
    )


def clamp_tensor(A, mini=None, maxi=None):
    logger.debug("GEMS_KUNLUNXIN CLAMP_TENSOR")
    if mini is None and maxi is None:
        raise ValueError("At least one of mini or maxi must not be None")
    elif mini is None:
        if _clamp_out_alloc_ok(A, maxi):
            return clamp_func_max_tensor(A, maxi, out0=torch.empty_like(A))
        return clamp_func_max_tensor(A, maxi)
    elif maxi is None:
        if _clamp_out_alloc_ok(A, mini):
            return clamp_func_min_tensor(A, mini, out0=torch.empty_like(A))
        return clamp_func_min_tensor(A, mini)
    else:
        if _clamp_out_alloc_ok(A, mini, maxi):
            return clamp_func_tensor(A, mini, maxi, out0=torch.empty_like(A))
        return clamp_func_tensor(A, mini, maxi)


def clamp_tensor_(A, mini=None, maxi=None):
    logger.debug("GEMS_KUNLUNXIN CLAMP_TENSOR_")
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
    return tl.minimum(maxi, tl.maximum(mini, x))


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def clamp_func_min(x, mini):
    return tl.maximum(mini, x)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def clamp_func_max(x, maxi):
    return tl.minimum(maxi, x)


@pointwise_dynamic(
    is_tensor=[True, False],
    promotion_methods=[(0, 1, "DEFAULT")],
    config=clamp_max_config,
)
@triton.jit
def clamp_max_func(x, maxi):
    return tl.minimum(x, maxi, propagate_nan=tl.PropagateNan.ALL)


class ClampMaxFunction(torch.autograd.Function):
    """Autograd wrapper for the Kunlunxin ``clamp_max`` override.

    ``_FULL_CONFIG`` registers ``clamp_max`` with an Autograd-key fallthrough,
    so this device-key override replaces ATen's own autograd formula. Without
    a wrapper the forward launches the Triton kernel but builds no graph:
    ``flag_gems.clamp_max`` / ``torch.clamp_max`` on a differentiable input
    returns ``requires_grad=False`` and the backward tests fail with
    "element 0 of tensors does not require grad and does not have a grad_fn".
    The ``backward`` below runs the XPU-tuned ``clamp_max_backward`` kernel
    (ATen has no ``aten::clamp_max_backward`` operator to override).
    """

    @staticmethod
    def forward(ctx, A, max_value):
        ctx.save_for_backward(A)
        ctx.max_value = max_value
        # Round the bound to the element dtype once here (the forward is not
        # on the hot backward path) and reuse it in the VJP predicate.
        ctx.bound = (
            torch.tensor(max_value, dtype=A.dtype).item()
            if A.is_floating_point() and type(max_value) in (int, float)
            else None
        )
        return _clamp_max_forward(A, max_value)

    @staticmethod
    def backward(ctx, grad_output):
        (A,) = ctx.saved_tensors
        return clamp_max_backward(grad_output, A, ctx.max_value, bound=ctx.bound), None


def clamp_max(A, max_value):
    logger.debug("GEMS_KUNLUNXIN CLAMP_MAX")
    if max_value is None:
        raise ValueError("max_value must not be None")
    # Only a differentiable input with a scalar bound needs the wrapper; the
    # forward-only path (inference, integer tensors, tensor bounds) keeps the
    # plain kernel launch and does not pay for autograd bookkeeping.
    if torch.is_grad_enabled() and A.requires_grad and not torch.is_tensor(max_value):
        return ClampMaxFunction.apply(A, max_value)
    return _clamp_max_forward(A, max_value)


def clamp_max_(A, max_value):
    logger.debug("GEMS_KUNLUNXIN CLAMP_MAX_")
    if max_value is None:
        raise ValueError("max_value must not be None")
    max_value = _checked_clamp_scalar(max_value, A.dtype)
    if A.is_floating_point() and isinstance(max_value, float) and math.isnan(max_value):
        return _fill_nan_(A)
    return clamp_max_func(A, max_value, out0=A)


class ClampMinFunction(torch.autograd.Function):
    """Autograd wrapper for the Kunlunxin ``clamp_min`` override.

    ``_FULL_CONFIG`` registers ``clamp_min`` with an Autograd-key fallthrough,
    so this device-key override replaces ATen's own autograd formula. Without
    a wrapper the forward launches the Triton kernel but builds no graph:
    ``flag_gems.clamp_min`` / ``torch.clamp_min`` on a differentiable input
    returns ``requires_grad=False`` and the backward tests fail with
    "element 0 of tensors does not require grad and does not have a grad_fn".
    The ``backward`` below runs the XPU-tuned ``clamp_min_backward`` kernel
    (ATen has no ``aten::clamp_min_backward`` operator to override).
    """

    @staticmethod
    def forward(ctx, A, min_value):
        ctx.save_for_backward(A)
        ctx.min_value = min_value
        # Round the bound to the element dtype once here (the forward is not
        # on the hot backward path) and reuse it in the VJP predicate.
        ctx.bound = (
            torch.tensor(min_value, dtype=A.dtype).item()
            if A.is_floating_point() and type(min_value) in (int, float)
            else None
        )
        if A.is_floating_point() and type(min_value) in (int, float):
            return clamp_func_min(A, min_value, out0=torch.empty_like(A))
        return clamp_func_min(A, min_value)

    @staticmethod
    def backward(ctx, grad_output):
        (A,) = ctx.saved_tensors
        return clamp_min_backward(grad_output, A, ctx.min_value, bound=ctx.bound), None


def clamp_min(A, mini):
    logger.debug("GEMS_KUNLUNXIN CLAMP_MIN")
    if mini is None:
        raise ValueError("Mini must not be None")
    # Only a differentiable input with a scalar bound needs the wrapper; the
    # forward-only path (inference, integer tensors, tensor bounds) keeps the
    # plain kernel launch and does not pay for autograd bookkeeping.
    if torch.is_grad_enabled() and A.requires_grad and not torch.is_tensor(mini):
        return ClampMinFunction.apply(A, mini)
    return clamp_func_min(A, mini)


def clamp_min_(A, mini):
    logger.debug("GEMS_KUNLUNXIN CLAMP_MIN_")
    if mini is None:
        raise ValueError("Mini must not be None")
    return clamp_func_min(A, mini, out0=A)


def clamp(A, mini=None, maxi=None):
    logger.debug("GEMS_KUNLUNXIN CLAMP")
    if mini is None and maxi is None:
        raise ValueError("At least one of mini or maxi must not be None")
    elif mini is None:
        return clamp_func_max(A, maxi)
    elif maxi is None:
        return clamp_func_min(A, mini)
    else:
        return clamp_func(A, mini, maxi)


def clamp_(A, mini=None, maxi=None):
    logger.debug("GEMS_KUNLUNXIN CLAMP_")
    if mini is None and maxi is None:
        raise ValueError("At least one of mini or maxi must not be None")
    elif mini is None:
        return clamp_func_max(A, maxi, out0=A)
    elif maxi is None:
        return clamp_func_min(A, mini, out0=A)
    else:
        return clamp_func(A, mini, maxi, out0=A)


clamp_func = with_bounds(clamp_func, "both", False)
clamp_func_tensor = with_bounds(clamp_func_tensor, "both", True)
clamp_func_min = with_bounds(clamp_func_min, "min", False)
clamp_func_min_tensor = with_bounds(clamp_func_min_tensor, "min", True)
clamp_func_max = with_bounds(clamp_func_max, "max", False)
clamp_func_max_tensor = with_bounds(clamp_func_max_tensor, "max", True)
