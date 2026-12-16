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
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from flag_gems.ops.acosh import acosh_backward

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)


# Without an explicit CodeGenConfig, pointwise_dynamic specializes the kernel
# per input shape on XPU -> per-shape recompile -> IR explosion, and the default
# tiny tile no-unroll codegen underutilizes the XPU badly (baseline ~0.019-0.83x
# torch, with 16M-element shapes running at ~42ms vs ~0.79ms native).
# kunlunAutoGrid=True + prefer_1d_tile + bounded tile makes the kernel
# shape-independent so it compiles ONCE and covers large tensors. Mirrors
# acos/asin/logaddexp2. isCloseVectorization stays False (vec OPEN) as this is
# a log/sqrt transcendental kernel.
config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=False,
    kunlunAutoGrid=True,
    unroll_num=8,
)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")], config=config_)
@triton.jit
def acosh_kernel(x):
    # acosh(x) = log(x + sqrt(x*x - 1)); domain [1, inf), NaN for x < 1.
    # The naive form is unsafe on two fronts:
    # 1. Overflow: for |x| > ~1.8e19, x*x rounds to inf, so the naive form
    #    returns log(inf) = +inf instead of the correct value (~89 for fp32
    #    max) and +inf for x << 0 where ATen returns NaN.
    # 2. Cancellation: for x < 1, x + sqrt(x*x - 1) cancels catastrophically
    #    (or hits sqrt(negative) = NaN) and yields +-inf where ATen returns
    #    NaN.
    # Overflow-free factored identity, single-log form:
    #   acosh(x) = log(x) + log(1 + sqrt(1 - 1/x^2))
    #            = log((x/2) * (1 + sqrt(1 - 1/x^2))) + log(2)
    # The x/2 scaling keeps (x/2)*(1+t) <= finfo.max up to x = fp32 max
    # (0.5*max*2 == max exactly). Outside the domain the expression yields NaN
    # on its own (sqrt of a negative for 0<|x|<1, log of a negative for
    # x < -1), matching ATen's NaN contract without an explicit select.
    x_f32 = x.to(tl.float32)
    sqrt_term = tl.sqrt(1.0 - 1.0 / (x_f32 * x_f32))
    arg = (x_f32 * 0.5) * (1.0 + sqrt_term)
    return tl.log(arg) + 0.6931471805599453  # + log(2)


class AcoshFunction(torch.autograd.Function):
    # The dispatch entry carries an Autograd fallthrough, so the differentiable
    # path is owned by this wrapper (same contract as the generic acosh).
    @staticmethod
    def forward(ctx, input):
        input = input.contiguous()
        ctx.save_for_backward(input)
        return acosh_kernel(input)

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None
        return acosh_backward(grad_output, input)


def acosh(A):
    logger.debug("GEMS_KUNLUNXIN ACOSH")
    if torch.is_grad_enabled() and A.requires_grad and not A.is_complex():
        return AcoshFunction.apply(A)
    return acosh_kernel(A)


def acosh_(A):
    logger.debug("GEMS_KUNLUNXIN ACOSH_")
    # ATen rejects in-place acosh on integer and bool inputs (the float result
    # cannot be cast back into the output buffer); mirror that instead of
    # silently truncating.
    if not A.dtype.is_floating_point:
        raise RuntimeError(
            "result type Float can't be cast to the desired output type " f"{A.dtype}"
        )
    acosh_kernel(A, out0=A)
    return A
