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

from flag_gems.utils import pointwise_dynamic, tl_extra_shim
from flag_gems.utils.codegen_config_utils import CodeGenConfig

logger = logging.getLogger(__name__)


try:
    import torch_npu  # noqa: F401

    atan2 = tl_extra_shim.atan2
except ImportError:  # noqa: E722
    atan2 = tl_extra_shim.atan2

config_ = CodeGenConfig(
    256,
    (40, 1, 1),
    32,
    False,
    prefer_1d_tile=int(triton.__version__[0]) < 3,
)


@pointwise_dynamic(
    is_tensor=[True, True], promotion_methods=[(0, "DEFAULT")], config=config_
)
@triton.jit
def angle_func(real, imag):
    real_last, imag_last = (
        (real.to(tl.float32), imag.to(tl.float32))
        if real.dtype == tl.float16
        else (real, imag)
    )
    result = atan2(imag_last, real_last)
    return result


@pointwise_dynamic(is_tensor=[True], promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def angle_float_and_int(real):
    zero = 0.0
    pi = math.pi
    real_positive = real >= zero
    result = tl.where(real_positive, zero, pi)
    return result


def _angle_impl(input_tensor: torch.Tensor) -> torch.Tensor:
    if input_tensor.dtype == torch.complex32 or input_tensor.dtype == torch.complex64:
        real = input_tensor.real
        imag = input_tensor.imag
        return angle_func(real, imag)
    else:
        real = input_tensor
        return angle_float_and_int(real)


class AngleFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp):
        output = _angle_impl(inp)
        ctx.save_for_backward(inp)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        (inp,) = ctx.saved_tensors
        from flag_gems.ops.angle import angle_backward

        return angle_backward(grad_output, inp)


def angle(input_tensor: torch.Tensor) -> torch.Tensor:
    logger.debug("GEMS_ASCEND ANGLE")
    if torch.is_grad_enabled() and input_tensor.requires_grad:
        return AngleFunction.apply(input_tensor)
    return _angle_impl(input_tensor)
