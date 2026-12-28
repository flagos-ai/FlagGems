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

from flag_gems.ops.softmax import softmax as _generic_softmax
from flag_gems.ops.softmax import softmax_backward
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _single_tail_softmax(X, Y, WIDTH: tl.constexpr):
    base = tl.program_id(0) * (WIDTH + 1)
    cols = tl.arange(0, WIDTH)
    vals = tl.load(X + base + cols)
    last = tl.load(X + base + WIDTH)
    top = tl.maximum(tl.max(vals, 0), last)
    y = tl.exp(vals - top)
    extra = tl.exp(last - top)
    total = tl.sum(y, 0) + extra
    tl.store(Y + base + cols, y / total)
    tl.store(Y + base + WIDTH, extra / total)


class _TailSoftmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        out = torch.empty_like(x)
        width = x.size(-1)
        if torch_device_fn.current_device() == x.device.index:
            _single_tail_softmax[(x.numel() // width,)](x, out, width - 1)
        else:
            with torch_device_fn.device(x.device):
                _single_tail_softmax[(x.numel() // width,)](x, out, width - 1)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        (out,) = ctx.saved_tensors
        return softmax_backward(grad, out, -1, out.dtype)


def try_softmax_single_tail(x, dim=-1):
    """Eager FP32 first-order path. Return None for caller dispatch outside scope."""
    if (
        type(x) is torch.Tensor
        and x.device.type in ("cuda", "flagos")
        and x.dtype == torch.float32
        and x.ndim >= 2
        and type(dim) is int
        and dim in (-1, x.ndim - 1)
        and x.size(-1) in (2049, 4097)
        and x.is_contiguous()
        and not x.is_neg()
        and x.size(-1) * 8192 <= x.numel() < 2**31
        and not torch.compiler.is_compiling()
        and torch_device_fn.get_device_properties(x.device).major == 9
    ):
        if not torch.is_grad_enabled() or not x.requires_grad:
            if torch_device_fn.current_device() == x.device.index:
                out = torch.empty_like(x)
                width = x.size(-1)
                _single_tail_softmax[(x.numel() // width,)](x, out, width - 1)
                return out
        return _TailSoftmax.apply(x)
    return None


def softmax(self, dim, half_to_float=False):
    logger.debug("GEMS_NVIDIA_HOPPER SOFTMAX")
    if not half_to_float and self.ndim >= 2 and self.size(-1) in (2049, 4097):
        result = try_softmax_single_tail(self, dim)
        if result is not None:
            return result
    return _generic_softmax(self, dim, half_to_float)
