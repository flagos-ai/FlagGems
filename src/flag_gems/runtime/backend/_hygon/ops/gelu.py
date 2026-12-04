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

import triton
import triton.language as tl

from flag_gems.utils import pointwise_dynamic, tl_extra_shim

logger = logging.getLogger(__name__)
erf = tl_extra_shim.erf
exp = tl_extra_shim.exp
tanh = tl_extra_shim.tanh

@triton.jit
def _gelu_none(x):
    x_fp32 = x.to(tl.float32)
    scale: tl.constexpr = 0.7071067811  # 1 / math.sqrt(2)
    return 0.5 * x_fp32 * (1 + erf(x_fp32 * scale))


@triton.jit
def _gelu_tanh(x):
    x_fp32 = x.to(tl.float32)
    x_sq = x_fp32 * x_fp32
    return 0.5 * x_fp32 * (1 + tanh(x_fp32 * 0.79788456 * (1 + 0.044715 * x_sq)))


@triton.jit
def _gelu_backward_none(x, dy):
    scale1: tl.constexpr = 0.7071067811  # 1 / math.sqrt(2)
    scale2: tl.constexpr = 0.3989422803  # 1 / math.sqrt(2 * math.pi)
    x_fp32 = x.to(tl.float32)
    scaled_x = scale1 * x_fp32
    dydx = scale2 * x_fp32 * exp(-(scaled_x * scaled_x)) + 0.5 * erf(scaled_x) + 0.5
    return dydx * dy


@triton.jit
def _gelu_backward_tanh(x, dy):
    x_fp32 = x.to(tl.float32)
    x_sq = x_fp32 * x_fp32
    tanh_out = tanh(0.79788456 * x_fp32 * (1 + 0.044715 * x_sq))
    dydx = 0.5 * x_fp32 * (
        (1 - tanh_out * tanh_out) * (0.79788456 + 0.1070322243 * x_sq)
    ) + 0.5 * (1 + tanh_out)
    return dydx * dy


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def gelu_none(x):
    return _gelu_none(x)


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def gelu_tanh(x):
    return _gelu_tanh(x)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def gelu_backward_none(x, dy):
    return _gelu_backward_none(x, dy)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def gelu_backward_tanh(x, dy):
    return _gelu_backward_tanh(x, dy)


def gelu(A, *, approximate="none"):
    logger.debug("GEMS_HYGON GELU")
    kernel = gelu_tanh if approximate == "tanh" else gelu_none
    return kernel(A)


def gelu_backward(grad_output, self, *, approximate="none"):
    kernel = gelu_backward_tanh if approximate == "tanh" else gelu_backward_none
    return kernel(self, grad_output)


def gelu_(A, *, approximate="none"):
    kernel = gelu_tanh if approximate == "tanh" else gelu_none
    return kernel(A, out0=A)
