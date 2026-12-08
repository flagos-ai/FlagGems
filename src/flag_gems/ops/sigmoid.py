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

from flag_gems.runtime import device as runtime_device
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import pointwise_dynamic, tl_extra_shim

logger = logging.getLogger(__name__)
exp = tl_extra_shim.exp
exp2 = tl_extra_shim.exp2
_MATCH_THEAD_FP32 = tl.constexpr(runtime_device.vendor_name == "thead")


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def sigmoid_forward(x):
    if tl.constexpr(x.dtype == tl.float64):
        result = 1 / (1.0 + exp(-x))
    elif _MATCH_THEAD_FP32 and x.dtype == tl.float32:
        # The T-Head ATen kernel uses expf and round-to-nearest division.
        result = tl.div_rn(1.0, 1.0 + exp(-x))
    else:
        # log2(e), written as a literal for older Triton versions.
        log2e: tl.constexpr = 1.4426950408889634
        result = 1 / (1 + exp2(-x.to(tl.float32) * log2e))
    return result


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def sigmoid_backward_kernel(dy, y):
    if dy.dtype == tl.float64 or y.dtype == tl.float64:
        compute_dtype = tl.float64
    else:
        compute_dtype = tl.float32
    y = y.to(compute_dtype)
    dy = dy.to(compute_dtype)
    return dy * (1.0 - y) * y


@triton.jit(do_not_specialize=["n_elements"])
def _thead_sigmoid_fp32_contiguous(src, dst, n_elements, BLOCK: tl.constexpr):
    ids = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = ids < n_elements
    x = tl.load(src + ids, mask=valid, other=0.0)
    out = tl.div_rn(1.0, 1.0 + exp(-x))
    tl.store(dst + ids, out, mask=valid)


def _use_thead_fp32_contiguous(x):
    return (
        runtime_device.vendor_name == "thead"
        and x.is_cuda
        and x.layout == torch.strided
        and x.dtype == torch.float32
        and x.is_contiguous()
        and not x.is_neg()
        and not x.is_conj()
        and 0 < x.numel() <= 2**31 - 512
    )


def _launch_thead_fp32_contiguous(x, out):
    n_elements = x.numel()
    args = (x, out, n_elements, 512)
    grid = (triton.cdiv(n_elements, 512),)
    if x.device.index is None or torch_device_fn.current_device() == x.device.index:
        _thead_sigmoid_fp32_contiguous[grid](*args)
    else:
        with torch_device_fn.device(x.device):
            _thead_sigmoid_fp32_contiguous[grid](*args)
    return out


def sigmoid(self):
    logger.debug("GEMS SIGMOID_FORWARD")
    if _use_thead_fp32_contiguous(self):
        return _launch_thead_fp32_contiguous(self, torch.empty_like(self))
    output = sigmoid_forward(self)
    return output


def sigmoid_backward(grad_output, output):
    logger.debug("GEMS SIGMOID_BACKWARD")
    grad_input = sigmoid_backward_kernel(grad_output, output)
    return grad_input


def sigmoid_(A):
    logger.debug("GEMS SIGMOID__FORWARD")
    if _use_thead_fp32_contiguous(A):
        return _launch_thead_fp32_contiguous(A, A)
    out = sigmoid_forward(A, out0=A)
    return out
