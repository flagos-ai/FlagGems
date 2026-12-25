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

from flag_gems.ops.avg_pool2d import _parse_pool_params
from flag_gems.ops.avg_pool2d import avg_pool2d_backward as _generic_backward
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _pool3x3_s2(
    DY,
    DX,
    ELEMENTS,
    H: tl.constexpr,
    W: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    DIVISOR,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = i < ELEMENTS
    plane = i // (H * W)
    row = (i // W) % H
    col = i % W
    r = row // 2
    c = col // 2
    base = (plane * OH + r) * OW + c
    # Even positions belong to one window on that axis; odd positions
    # may overlap two. Each input gradient is written exactly once.
    down = live & ((row & 1) != 0) & (r + 1 < OH)
    right = live & ((col & 1) != 0) & (c + 1 < OW)
    dy = tl.load(DY + base, live, other=0).to(tl.float32)
    dy += tl.load(DY + base + 1, right, other=0).to(tl.float32)
    dy += tl.load(DY + base + OW, down, other=0).to(tl.float32)
    dy += tl.load(DY + base + OW + 1, down & right, other=0).to(tl.float32)
    tl.store(DX + i, dy / DIVISOR, live)


def avg_pool2d_backward(
    grad_output,
    input,
    kernel_size,
    stride,
    padding,
    ceil_mode,
    count_include_pad,
    divisor_override,
):
    params = _parse_pool_params(kernel_size, stride, padding)
    if (
        params != (3, 3, 2, 2, 1, 1)
        or input.ndim != 4
        or ceil_mode
        or not count_include_pad
        or divisor_override == 0
        or not input.is_contiguous()
        or not grad_output.is_contiguous()
        or input.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or input.device != grad_output.device
        or input.dtype != grad_output.dtype
        or not 0 < input.numel() < 2**31
        or grad_output.shape
        != (*input.shape[:2], (input.shape[2] + 1) // 2, (input.shape[3] + 1) // 2)
    ):
        return _generic_backward(
            grad_output,
            input,
            kernel_size,
            stride,
            padding,
            ceil_mode,
            count_include_pad,
            divisor_override,
        )
    logger.debug("GEMS_HYGON AVG_POOL2D_BACKWARD")
    dx = torch.empty_like(input)
    block = 512
    with torch_device_fn.device(input.device):
        _pool3x3_s2[(triton.cdiv(input.numel(), block),)](
            grad_output,
            dx,
            input.numel(),
            *input.shape[-2:],
            *grad_output.shape[-2:],
            float(divisor_override or 9),
            block,
            num_warps=4,
        )
    return dx
