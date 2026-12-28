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

from flag_gems.ops.silu import _check_overlap, _silu_value
from flag_gems.ops.silu import silu as _shared_silu
from flag_gems.ops.silu import silu_backward as _shared_backward
from flag_gems.ops.silu import silu_backward_out as _shared_backward_out
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import pointwise_dynamic, tl_extra_shim

logger = logging.getLogger(__name__)


@triton.jit
def _sigmoid_fp64(x):
    # The HCU div_rn builtin only accepts FP32 operands.
    return 1.0 / (1.0 + tl_extra_shim.exp(-x))


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def silu_forward(x):
    if x.dtype == tl.float64:
        return x * _sigmoid_fp64(x)
    else:
        x_fp32 = x.to(tl.float32)
        return tl.fdiv(x_fp32, 1.0 + tl.exp(-x_fp32))


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _silu_backward_fp64(grad, x):
    v = x.to(tl.float64)
    sig = _sigmoid_fp64(v)
    return grad.to(tl.float64) * sig * (1.0 + v * (1.0 - sig))


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _silu_bf16_out(grad, x):
    # Round both operands to the destination dtype. HCU needs an FP32
    # intermediate when converting FP64 inputs to BF16.
    g = grad.to(tl.float32).to(tl.bfloat16)
    v = x.to(tl.float32).to(tl.bfloat16)
    return _silu_value(g, v)


@pointwise_dynamic(
    num_outputs=2, promotion_methods=[(0, 1, 2, "DEFAULT"), (0, 1, 2, "DEFAULT")]
)
@triton.jit
def _silu_double_backward_fp64(dd, grad, x):
    sig = _sigmoid_fp64(x)
    dgrad = dd * sig * (1.0 + x * (1.0 - sig))
    dx = dd * grad * sig * (1.0 - sig) * (2.0 + x * (1.0 - 2.0 * sig))
    return dgrad, dx


class _SiluGradientFP64(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad, x):
        ctx.save_for_backward(grad, x)
        return _silu_backward_fp64(grad, x)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dd):
        grad, x = ctx.saved_tensors
        with torch_device_fn.device(x.device):
            return _silu_double_backward_fp64(dd, grad, x)


class _SiluFP64(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return silu_forward(x)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        with torch_device_fn.device(x.device):
            if torch.is_grad_enabled():
                return _SiluGradientFP64.apply(grad, x)
            return _silu_backward_fp64(grad, x)


def silu(self):
    logger.debug("GEMS_HYGON SILU")
    if torch.is_grad_enabled() and self.requires_grad:
        if self.dtype == torch.float64:
            return _SiluFP64.apply(self)
        return _shared_silu(self)
    return silu_forward(self)


def silu_(A):
    logger.debug("GEMS_HYGON SILU_")
    return silu_forward(A, out0=A)


def silu_backward(grad_output, self):
    logger.debug("GEMS_HYGON SILU_BACKWARD")
    if torch.float64 not in (grad_output.dtype, self.dtype):
        return _shared_backward(grad_output, self)
    if grad_output.is_complex() or self.is_complex():
        raise RuntimeError("backward requires real-valued inputs")
    if grad_output.device != self.device:
        raise RuntimeError("gradient and input must be on the same device")
    with torch_device_fn.device(self.device):
        return _silu_backward_fp64(grad_output, self)


def silu_backward_out(grad_output, self, *, grad_input):
    logger.debug("GEMS_HYGON SILU_BACKWARD_OUT")
    if isinstance(grad_input, torch.Tensor) and grad_input.dtype == torch.float64:
        kernel = _silu_backward_fp64
    elif (
        isinstance(grad_input, torch.Tensor)
        and grad_input.dtype == torch.bfloat16
        and torch.float64 in (grad_output.dtype, self.dtype)
    ):
        kernel = _silu_bf16_out
    else:
        return _shared_backward_out(grad_output, self, grad_input=grad_input)
    if grad_output.is_complex() or self.is_complex():
        raise RuntimeError("backward requires real-valued inputs")
    if grad_output.device != self.device or grad_input.device != self.device:
        raise RuntimeError("gradient, input and destination must be on the same device")
    _check_overlap(grad_input, grad_output)
    _check_overlap(grad_input, self)
    shape = torch.broadcast_shapes(grad_output.shape, self.shape)
    if grad_input.shape != shape:
        grad_input.resize_(shape)
    with torch_device_fn.device(self.device):
        return kernel(grad_output, self, out0=grad_input)
