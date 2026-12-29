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

from flag_gems import runtime
from flag_gems.ops import mul, mv
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _outer_dense(
    A,
    B,
    Out,
    COUNT,
    N: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    LARGE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if LARGE:
        pid = pid.to(tl.int64)
    pos = pid * BLOCK + tl.arange(0, BLOCK)
    mask = pos < COUNT
    a = tl.load(A + pos // N * SA, mask, 0)
    b = tl.load(B + pos % N * SB, mask, 0)
    if a.dtype == tl.float16 or a.dtype == tl.bfloat16:
        a, b = a.to(tl.float32), b.to(tl.float32)
    tl.store(Out + pos, a * b, mask)


def _outer_forward(inp, weight):
    assert inp.ndim == 1 and weight.ndim == 1, "Invalid input"
    if (
        runtime.device.vendor_name == "nvidia"
        and inp.device == weight.device
        and inp.dtype == weight.dtype
        and inp.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        and not (inp.is_neg() or weight.is_neg())
    ):
        m, n = inp.numel(), weight.numel()
        out = torch.empty((m, n), dtype=inp.dtype, device=inp.device)
        count = m * n
        if count:
            sa, sb = inp.stride(0), weight.stride(0)
            large = max(count, m * sa, n * sb) >= 2**31
            block = 256 if count < 65536 else 1024
            with torch_device_fn.device(inp.device):
                _outer_dense[(triton.cdiv(count, block),)](
                    inp, weight, out, count, n, sa, sb, large, block, num_warps=4
                )
        return out
    return mul(inp[:, None].contiguous(), weight[None, :].contiguous())


class Outer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, weight):
        logger.debug("GEMS OUTER")
        out = _outer_forward(inp, weight)
        ctx.save_for_backward(inp, weight)
        return out

    @staticmethod
    def backward(ctx, out_grad):
        logger.debug("GEMS OUTER_VJP")
        assert out_grad.ndim == 2, "invalide out_grad shape"

        inp, weight = ctx.saved_tensors

        inp_grad = mv(out_grad, weight)
        weight_grad = mv(out_grad.t(), inp)

        return inp_grad, weight_grad


def outer(inp, weight):
    if torch.is_grad_enabled() and (inp.requires_grad or weight.requires_grad):
        return Outer.apply(inp, weight)
    return _outer_forward(inp, weight)
