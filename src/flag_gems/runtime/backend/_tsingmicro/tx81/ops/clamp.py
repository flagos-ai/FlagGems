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

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)


def _convert_scalar(value, dtype):
    """Mirror ATen's integral-scalar conversion for clamp bounds.

    ATen converts an integral scalar to the tensor's dtype before the op:
    values outside the dtype's range raise "value cannot be converted ...
    without overflow" and unsigned dtypes wrap negatives modulo 2**bits.
    Floating-point scalars are left untouched (they promote the result).
    """
    if not isinstance(value, int) or isinstance(value, bool):
        return value
    if dtype.is_floating_point or dtype == torch.bool:
        return value
    info = torch.iinfo(dtype)
    if dtype == torch.uint8:
        # torch accepts unsigned scalars in [-255, 255] (mod 256).
        if value < -255 or value > 255:
            raise RuntimeError(
                f"value cannot be converted to type {dtype} without overflow"
            )
        return value % 256
    if value < info.min or value > info.max:
        raise RuntimeError(
            f"value cannot be converted to type {dtype} without overflow"
        )
    return value


@pointwise_dynamic(promotion_methods=[(0, 1, 2, "DEFAULT")])
@triton.jit
def clamp_func_tensor(x, mini, maxi):
    return tl.minimum(maxi, tl.maximum(mini, x.to(tl.float32)))


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def clamp_func_min_tensor(x, mini):
    return tl.maximum(mini, x.to(tl.float32))


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def clamp_func_max_tensor(x, maxi):
    return tl.minimum(maxi, x.to(tl.float32))


def clamp_tensor(A, mini=None, maxi=None):
    logger.debug("GEMS_TSINGMICRO CLAMP_TENSOR")
    if mini is None and maxi is None:
        raise ValueError("At least one of mini or maxi must not be None")
    elif mini is None:
        return clamp_func_max_tensor(A, maxi)
    elif maxi is None:
        return clamp_func_min_tensor(A, mini)
    else:
        return clamp_func_tensor(A, mini, maxi)


def clamp_tensor_(A, mini=None, maxi=None):
    logger.debug("GEMS_TSINGMICRO CLAMP_TENSOR_")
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
    return tl.minimum(maxi, tl.maximum(mini, x.to(tl.float32)))


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def clamp_func_min(x, mini):
    return tl.maximum(mini, x.to(tl.float32))


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def clamp_func_max(x, maxi):
    return tl.minimum(maxi, x.to(tl.float32))


class ClampMinFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, mini):
        ctx.save_for_backward(A)
        ctx.mini = mini
        return clamp_func_min(A, _convert_scalar(mini, A.dtype))

    @staticmethod
    def backward(ctx, grad_output):
        (A,) = ctx.saved_tensors
        from .clamp_min_backward import clamp_min_backward

        return clamp_min_backward(grad_output, A, ctx.mini), None


def clamp_min(A, mini):
    logger.debug("GEMS_TSINGMICRO CLAMP_MIN")
    if mini is None:
        raise ValueError("Mini must not be None")
    if torch.is_grad_enabled() and A.requires_grad:
        return ClampMinFunction.apply(A, mini)
    return clamp_func_min(A, _convert_scalar(mini, A.dtype))


def clamp_min_(A, mini):
    logger.debug("GEMS_TSINGMICRO CLAMP_MIN_")
    if mini is None:
        raise ValueError("Mini must not be None")
    return clamp_func_min(A, _convert_scalar(mini, A.dtype), out0=A)


def clamp(A, mini=None, maxi=None):
    logger.debug("GEMS_TSINGMICRO_TX81 CLAMP")
    if mini is None and maxi is None:
        raise ValueError("At least one of mini or maxi must not be None")
    elif mini is None:
        return clamp_func_max(A, _convert_scalar(maxi, A.dtype))
    elif maxi is None:
        return clamp_func_min(A, _convert_scalar(mini, A.dtype))
    else:
        return clamp_func(
            A, _convert_scalar(mini, A.dtype), _convert_scalar(maxi, A.dtype)
        )


def clamp_(A, mini=None, maxi=None):
    logger.debug("GEMS_TSINGMICRO_TX81 CLAMP_")
    if mini is None and maxi is None:
        raise ValueError("At least one of mini or maxi must not be None")
    elif mini is None:
        return clamp_func_max(A, _convert_scalar(maxi, A.dtype), out0=A)
    elif maxi is None:
        return clamp_func_min(A, _convert_scalar(mini, A.dtype), out0=A)
    else:
        return clamp_func(
            A,
            _convert_scalar(mini, A.dtype),
            _convert_scalar(maxi, A.dtype),
            out0=A,
        )
