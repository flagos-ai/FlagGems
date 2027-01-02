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

from flag_gems.ops.polar import _validate_polar_inputs, sum_to_shape
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.codegen_config_utils import CodeGenConfig
from flag_gems.utils.shape_utils import broadcast_shapes

logger = logging.getLogger(__name__)


config_ = CodeGenConfig(
    256,
    tuple([48, 1, 1]),
    32,
    False,
    prefer_1d_tile=int(triton.__version__[0]) < 3,
)


@pointwise_dynamic(
    promotion_methods=[
        ((0, 1), "DEFAULT"),
        ((0, 1), "DEFAULT"),
    ],
    num_outputs=2,
    config=config_,
)
@triton.jit
def polar_kernel(abs, angle):
    real = abs * tl.cos(angle)
    imag = abs * tl.sin(angle)
    return real, imag


@pointwise_dynamic(
    promotion_methods=[
        ((0, 1, 2, 3), "DEFAULT"),
        ((0, 1, 2, 3), "DEFAULT"),
    ],
    num_outputs=2,
    config=config_,
)
@triton.jit
def polar_backward_kernel(abs, angle, grad_real, grad_imag):
    cosine = tl.cos(angle)
    sine = tl.sin(angle)
    sign = tl.where(abs > 0, 1.0, tl.where(abs < 0, -1.0, 0.0))
    grad_abs = (grad_real * cosine + grad_imag * sine) * sign
    grad_angle = abs * (grad_imag * cosine - grad_real * sine)
    return grad_abs, grad_angle


def _polar_forward(abs, angle, shape):
    output = torch.empty((*shape, 2), dtype=abs.dtype, device=abs.device)
    # Materialize expanded inputs: Ascend ND pointwise tiles mis-read
    # non-contiguous stride-2 views.
    abs_b = abs.expand(shape).contiguous()
    angle_b = angle.expand(shape).contiguous()
    polar_kernel(abs_b, angle_b, out0=output[..., 0], out1=output[..., 1])
    return torch.view_as_complex(output)


def _polar_backward(abs, angle, grad):
    _validate_polar_inputs(abs, angle)
    shape = tuple(grad.shape)
    grad_abs = torch.empty(shape, dtype=abs.dtype, device=abs.device)
    grad_angle = torch.empty(shape, dtype=angle.dtype, device=angle.device)
    abs_b = abs.expand(shape).contiguous()
    angle_b = angle.expand(shape).contiguous()
    polar_backward_kernel(
        abs_b,
        angle_b,
        grad.real.contiguous(),
        grad.imag.contiguous(),
        out0=grad_abs,
        out1=grad_angle,
    )
    return (
        sum_to_shape(grad_abs, abs.shape),
        sum_to_shape(grad_angle, angle.shape),
    )


class PolarFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, radius, angle):
        ctx.save_for_backward(radius, angle)
        return _polar_forward(
            radius, angle, broadcast_shapes([radius.shape, angle.shape])
        )

    @staticmethod
    def backward(ctx, grad):
        radius, angle = ctx.saved_tensors
        return _polar_backward(radius, angle, grad)


def polar(abs, angle):
    logger.debug("GEMS_ASCEND POLAR")
    _validate_polar_inputs(abs, angle)
    if torch.is_grad_enabled() and (abs.requires_grad or angle.requires_grad):
        return PolarFunction.apply(abs, angle)
    return _polar_forward(abs, angle, broadcast_shapes([abs.shape, angle.shape]))
