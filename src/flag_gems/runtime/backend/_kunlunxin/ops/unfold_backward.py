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
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _unfold_grad(
    X,
    Y,
    N,
    LENGTH: tl.constexpr,
    INNER: tl.constexpr,
    WINDOWS: tl.constexpr,
    SIZE: tl.constexpr,
    STEP: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDE: tl.constexpr,
):
    pid = tl.program_id(0)
    if WIDE:
        pid = pid.to(tl.int64)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    if INNER == 1 and STEP == SIZE and LENGTH == WINDOWS * SIZE:
        # Non-overlapping windows covering the last dimension are contiguous.
        val = tl.load(X + i, mask=i < N, other=0.0)
        tl.store(Y + i, val, mask=i < N)
    else:
        row = i // (LENGTH * INNER)
        pos = (i // INNER) % LENGTH
        last = pos // STEP
        acc = tl.full((BLOCK,), 0.0, tl.float32)
        # Only windows ending at or after pos contribute. One owner per
        # output avoids global atomics even when windows overlap heavily.
        for j in tl.static_range(0, (SIZE + STEP - 1) // STEP):
            w = last - j
            offset = pos - w * STEP
            valid = (i < N) & (w >= 0) & (w < WINDOWS) & (offset < SIZE)
            src = ((row * WINDOWS + w) * INNER + i % INNER) * SIZE + offset
            value = tl.load(X + src, mask=valid, other=0.0)
            acc += tl.where(valid, value.to(tl.float32), 0.0)
        tl.store(Y + i, acc, mask=i < N)


def unfold_backward(grad_in, input_sizes, dim, size, step):
    logger.debug("GEMS_KUNLUNXIN UNFOLD_BACKWARD")
    if step <= 0:
        raise ValueError("step must be > 0")
    if size > 16 * step:
        from flag_gems.ops.unfold_backward import unfold_backward as generic

        return generic(grad_in.contiguous(), input_sizes, dim, size, step)
    shape = tuple(input_sizes)
    d = dim % max(1, len(shape))
    length = shape[d] if shape else 1
    inner = math.prod(shape[d + 1 :])
    windows = (length - size) // step + 1
    out = torch.empty(shape, device=grad_in.device, dtype=grad_in.dtype)
    n = out.numel()
    if not n:
        return out
    if not size:
        return out.zero_()
    block = min(256, triton.next_power_of_2(n))
    with torch_device_fn.device(grad_in.device):
        _unfold_grad[(triton.cdiv(n, block),)](
            grad_in.contiguous(),
            out,
            n,
            length,
            inner,
            windows,
            size,
            step,
            block,
            max(grad_in.numel(), n) >= 2**31,
            num_warps=4,
        )
    return out
