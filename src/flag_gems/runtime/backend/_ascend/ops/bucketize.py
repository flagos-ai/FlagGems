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
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _convert(x, DTYPE: tl.constexpr):
    # Round both operands to the ATen common dtype before widening.
    x = x.to(DTYPE)
    if DTYPE == tl.bfloat16 or DTYPE == tl.float16:
        return x.to(tl.float32)
    elif DTYPE == tl.int16 or DTYPE == tl.int8 or DTYPE == tl.uint8:
        return x.to(tl.int32)
    else:
        return x


@triton.jit
def _indices(
    x,
    boundaries,
    m,
    RIGHT: tl.constexpr,
    DTYPE: tl.constexpr,
    SHORT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    x = _convert(x, DTYPE)
    lo = tl.full((BLOCK,), 0, m.dtype)
    if SHORT:
        # A sorted table makes the last qualifying position the rank.
        # Test the stopping predicate so a NaN query advances to the end.
        for k in range(m):
            b = _convert(tl.load(boundaries + k), DTYPE)
            stop = x < b if RIGHT else x <= b
            lo = tl.where(stop, lo, k + 1)
    else:
        hi = tl.full((BLOCK,), m, m.dtype)
        count = m
        while count > 0:
            # Converged lanes can already be one past the last boundary.
            mid = tl.minimum(lo + ((hi - lo) >> 1), m - 1)
            b = _convert(tl.load(boundaries + mid), DTYPE)
            stop = x < b if RIGHT else x <= b
            lo = tl.where(stop, lo, mid + 1)
            hi = tl.where(stop, mid, hi)
            count = count >> 1
    return lo


@triton.jit(do_not_specialize=["n", "m"])
def _bucketize_kernel(
    inp,
    boundaries,
    output,
    n,
    m,
    RIGHT: tl.constexpr,
    DTYPE: tl.constexpr,
    SHORT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    for tile in range(pid, n // BLOCK, step):
        offsets = tile.to(tl.int64) * BLOCK + lane
        buf = tle.dsa.alloc([BLOCK], inp.dtype.element_ty, tle.dsa.ascend.UB)
        tle.dsa.copy(inp + offsets, buf, [BLOCK])
        x = tle.dsa.to_tensor(buf)
        idx = _indices(x, boundaries, m, RIGHT, DTYPE, SHORT, BLOCK)
        tl.store(output + offsets, idx)
    # TLE DMA has no mask. One program handles the remaining lanes.
    if pid == 0 and n % BLOCK != 0:
        tail = n - n % BLOCK
        offsets = tail.to(tl.int64) + lane
        valid = lane < n % BLOCK
        x = tl.load(inp + offsets, mask=valid, other=0)
        idx = _indices(x, boundaries, m, RIGHT, DTYPE, SHORT, BLOCK)
        tl.store(output + offsets, idx, mask=valid)


def bucketize(input, boundaries, *, out_int32=False, right=False):
    logger.debug("GEMS_ASCEND BUCKETIZE")
    if boundaries.ndim != 1:
        raise RuntimeError("boundaries tensor must be 1 dimension")
    if input.device != boundaries.device:
        raise RuntimeError("input and boundaries must be on the same device")
    n, m = input.numel(), boundaries.numel()
    output_dtype = torch.int32 if out_int32 else torch.int64
    if out_int32 and m >= 2**31 - 1:
        raise RuntimeError("too many boundaries for int32 output")
    if not m:
        return torch.zeros(input.shape, dtype=output_dtype, device=input.device)
    output = torch.empty(input.shape, dtype=output_dtype, device=input.device)
    if not n:
        return output
    common = torch.result_type(input, boundaries)
    dtype = getattr(tl, str(common).split(".")[-1])
    with torch_device_fn.device(input.device):
        cores = triton.runtime.driver.active.utils.get_device_properties(
            input.device.index
        )["num_vectorcore"]
        # A short scan broadcasts each threshold across the tile. Binary
        # search needs extra UB space for per-lane bounds and indirect loads.
        short = m <= 16
        capacity = 4096 if short else 1024
        block = capacity if n >= cores * capacity else 256
        grid = (min(cores, triton.cdiv(n, block)),)
        _bucketize_kernel[grid](
            input.contiguous(),
            boundaries.contiguous(),
            output,
            n,
            m,
            right,
            dtype,
            short,
            block,
        )
    return output
