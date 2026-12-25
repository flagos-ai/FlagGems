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
from torch import is_inference_mode_enabled
from torch.autograd.forward_ad import unpack_dual

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping

from ._trunc_inplace import (
    _check_inplace,
    _device_limits,
    _zero_gradient,
    trunc_inplace,
)

logger = logging.getLogger(__name__)


@triton.jit(do_not_specialize=["numel", "sizes", "strides"])
def _fix_fp8_kernel(
    x, numel, sizes, strides, mantissa: tl.constexpr, block: tl.constexpr
):
    # Quantized bytes avoid unsupported device casts. E4M3FN and E5M2
    # encode the sign in bit 7 and use biases 7 and 15, respectively.
    bias: tl.constexpr = (1 << (6 - mantissa)) - 1
    start = tl.program_id(0) * block
    for base in range(start, numel, tl.num_programs(0) * block):
        idx = base + tl.arange(0, block)
        valid = idx < numel
        offset = idx
        if len(sizes) > 0:
            offset = tl.full((block,), 0, tl.int64)
            remaining = idx
            for axis in tl.static_range(len(sizes) - 1, -1, -1):
                size = (sizes[axis] - 3) // 2
                stride = (strides[axis] - 3) // 2
                offset += (remaining % size).to(tl.int64) * stride
                remaining = remaining // size
        bits = tl.load(x + offset, valid, other=0).to(tl.int32)
        exponent = ((bits & 127) >> mantissa) - bias
        result = tl.where(exponent < 0, bits & 128, bits)
        for power in tl.static_range(mantissa):
            mask = -(1 << (mantissa - power))
            result = tl.where(exponent == power, bits & mask, result)
        if mantissa == 2:
            # Match the FP32 golden's conversion of NaNs back to E5M2.
            result = tl.where((bits & 127) > 124, bits | 3, result)
        tl.store(x + offset, result.to(tl.uint8), valid)


def _raw_bytes(x):
    # Truncation is odd. Preserve the lazy negative bit on the original view.
    physical = x._neg_view() if x.is_neg() else x
    return physical.view(torch.uint8)


def _fix_fp8(x):
    n = x.numel()
    if not n:
        return x
    layout = has_internal_overlapping(x)
    if layout == MemOverlap.Yes:
        raise RuntimeError("fix_ cannot write to an internally overlapping tensor")
    sizes, strides = (), ()
    if layout != MemOverlap.No:
        # Odd values above one keep alignment and singleton values out of
        # the FlagTree specialization key.
        sizes = tuple(2 * s + 3 for s in x.shape)
        strides = tuple(2 * s + 3 for s in x.stride())
    mantissa = 3 if x.dtype == torch.float8_e4m3fn else 2
    cores, _ = _device_limits(x.device)
    block = 1024
    grid = (min(cores, triton.cdiv(n, block)),)
    with torch_device_fn.device(x.device):
        _fix_fp8_kernel[grid](_raw_bytes(x), n, sizes, strides, mantissa, block)
    return x


class _FixFP8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.mark_dirty(x)
        return _fix_fp8(x)

    @staticmethod
    def backward(ctx, grad):
        return _zero_gradient(_raw_bytes(grad)).view(grad.dtype)

    @staticmethod
    def jvp(ctx, tangent):
        from flag_gems.ops.fill import fill_scalar_

        # The tangent shares the primal's dirty contract, including its strides.
        fill_scalar_(_raw_bytes(tangent), 0)
        return tangent


def fix_(self):
    """Truncate toward zero in place, preserving the input's storage."""
    logger.debug("GEMS_ASCEND FIX_")
    if self.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
        return trunc_inplace(self)
    if self.is_inference() and not is_inference_mode_enabled():
        raise RuntimeError("Inplace update to inference tensor outside InferenceMode")
    # ATen redispatch already owns the in-place version increment.
    if torch._C._dispatch_tls_is_dispatch_key_excluded(
        torch._C.DispatchKey.ADInplaceOrView
    ):
        return _fix_fp8(self)
    if torch.is_grad_enabled() and self.requires_grad:
        _check_inplace(self)
        return _FixFP8.apply(self)
    if unpack_dual(self).tangent is not None:
        return _FixFP8.apply(self)
    result = _fix_fp8(self)
    torch.autograd.graph.increment_version(self)
    return result
