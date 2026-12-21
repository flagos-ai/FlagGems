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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import tl_extra_shim

from .gelu import gelu_backward_none as _fallback_none
from .gelu import gelu_backward_tanh as _fallback_tanh

logger = logging.getLogger(__name__)
fast_tanh = tl_extra_shim.fast_tanh
fast_dividef = tl_extra_shim.fast_dividef

_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}
_BLOCK_SIZE = 1024
_NUM_WARPS = 4
# Keep the int32 offset computation in the fast kernel safe from overflow.
_INT32_LIMIT = (1 << 31) - 1 - _BLOCK_SIZE


@triton.jit
def _gelu_bwd_none(x_fp32, dy_fp32):
    # d/dx gelu(x) = 0.5 * (1 + erf(x / sqrt(2)))
    #                + x / sqrt(2 * pi) * exp(-x^2 / 2)
    #
    # Abramowitz-Stegun 7.1.26 rational approximation of erf (max error
    # ~1.5e-7), reusing exp(-x^2 / 2) for both terms. Replaces the slow
    # libdevice erf + pow pair with one exp, one reciprocal and a short
    # Horner polynomial.
    x_sq = x_fp32 * x_fp32
    # -log2(e) / 2 folds x / sqrt(2) and the exp2 conversion into one multiply.
    exp_neg = tl.exp2(x_sq * -0.7213475204444817)
    abs_x = tl.abs(x_fp32)
    # 0.3275911 / sqrt(2) = 0.2316418882663604
    t = fast_dividef(1.0, 1.0 + 0.2316418882663604 * abs_x)
    poly = (
        (((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
        + 0.254829592
    ) * t
    erf_abs = 1.0 - poly * exp_neg
    erf_val = tl.where(x_fp32 >= 0.0, erf_abs, -erf_abs)
    dydx = 0.5 * (1.0 + erf_val) + 0.3989422804014327 * x_fp32 * exp_neg
    return dydx * dy_fp32


@triton.jit
def _gelu_bwd_tanh(x_fp32, dy_fp32):
    x_sq = x_fp32 * x_fp32
    # 0.79788456 = math.sqrt(2 / math.pi)
    tanh_out = fast_tanh(0.7978845608028654 * x_fp32 * (1.0 + 0.044715 * x_sq))
    dydx = 0.5 * (
        (1.0 - tanh_out * tanh_out) * (0.7978845608028654 + 0.1070322243 * x_sq)
    ) * x_fp32 + 0.5 * (1.0 + tanh_out)
    return dydx * dy_fp32


@triton.jit
def _gelu_backward_kernel(
    grad_ptr,
    x_ptr,
    out_ptr,
    n_elements,
    USE_TANH: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        x = tl.load(x_ptr + offs)
        dy = tl.load(grad_ptr + offs)
    else:
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        dy = tl.load(grad_ptr + offs, mask=mask, other=0.0)
    x_fp32 = x.to(tl.float32)
    dy_fp32 = dy.to(tl.float32)
    if USE_TANH:
        out = _gelu_bwd_tanh(x_fp32, dy_fp32)
    else:
        out = _gelu_bwd_none(x_fp32, dy_fp32)
    if EVEN:
        tl.store(out_ptr + offs, out.to(x.dtype))
    else:
        tl.store(out_ptr + offs, out.to(x.dtype), mask=mask)


def _use_fast_backward(grad_output: torch.Tensor, self_input: torch.Tensor) -> bool:
    if not isinstance(grad_output, torch.Tensor) or not isinstance(
        self_input, torch.Tensor
    ):
        return False
    if grad_output.device.type != "musa" or self_input.device.type != "musa":
        return False
    if self_input.dtype not in _SUPPORTED_DTYPES:
        return False
    if grad_output.dtype != self_input.dtype:
        return False
    if grad_output.shape != self_input.shape:
        return False
    if not grad_output.is_contiguous() or not self_input.is_contiguous():
        return False
    return grad_output.numel() <= _INT32_LIMIT


def gelu_backward(grad_output, self, *, approximate="none"):
    logger.debug("GEMS_MTHREADS GELU_BACKWARD")
    if not _use_fast_backward(grad_output, self):
        if approximate == "tanh":
            return _fallback_tanh(self, grad_output)
        return _fallback_none(self, grad_output)

    n_elements = grad_output.numel()
    out = torch.empty_like(grad_output)
    if n_elements == 0:
        return out
    # Spread small tensors across more of the 60 MPCs instead of launching
    # only a handful of CTAs, and keep large tensors on the wide tile.
    if n_elements <= 2048:
        block, num_warps = 64, 1
    elif n_elements <= 8192:
        block, num_warps = 128, 2
    elif n_elements <= 32768:
        block, num_warps = 256, 2
    elif n_elements <= 131072:
        block, num_warps = 512, 4
    else:
        block, num_warps = _BLOCK_SIZE, _NUM_WARPS
    grid = (triton.cdiv(n_elements, block),)
    with torch_device_fn.device(grad_output.device):
        _gelu_backward_kernel[grid](
            grad_output,
            self,
            out,
            n_elements,
            USE_TANH=approximate == "tanh",
            BLOCK=block,
            EVEN=n_elements % block == 0,
            num_warps=num_warps,
        )
    return out
