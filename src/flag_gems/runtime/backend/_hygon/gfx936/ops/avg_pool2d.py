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
from flag_gems.ops.avg_pool2d import avg_pool2d as _generic_pool
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _pool3x3(X, Y, N, H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    # Flatten the output across channels so small feature maps do not
    # require a mostly empty two-dimensional tile for each channel.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    oh: tl.constexpr = (H + 1) // 2
    ow: tl.constexpr = (W + 1) // 2
    plane = i // (oh * ow)
    h = (i // ow % oh) * 2 - 1
    w = (i % ow) * 2 - 1
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for r in tl.static_range(3):
        for c in tl.static_range(3):
            valid = (i < N) & (h + r >= 0) & (h + r < H) & (w + c >= 0) & (w + c < W)
            off = (plane * H + h + r) * W + w + c
            acc += tl.load(X + off, valid, other=0.0).to(tl.float32)
    tl.store(Y + i, acc / 9.0, i < N)


def avg_pool2d(
    input,
    kernel_size,
    stride=None,
    padding=0,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=None,
):
    logger.debug("GEMS_HYGON_GFX936 AVG_POOL2D")
    if (
        input.ndim == 4
        and input.is_contiguous()
        and input.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and not ceil_mode
        and count_include_pad
        and divisor_override is None
        and 0 < input.numel() < 2**31
        and _parse_pool_params(kernel_size, stride, padding) == (3, 3, 2, 2, 1, 1)
    ):
        n, c, h, w = input.shape
        out = torch.empty(
            (n, c, (h + 1) // 2, (w + 1) // 2), dtype=input.dtype, device=input.device
        )
        with torch_device_fn.device(input.device):
            _pool3x3[(triton.cdiv(out.numel(), 256),)](
                input, out, out.numel(), h, w, 256, num_warps=4
            )
        return out
    return _generic_pool(
        input,
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override,
    )
