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
import struct

import torch
import triton
import triton.language as tl

from flag_gems.ops.linspace import linspace as _generic_linspace
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _linspace(out, start, end, step, n, BLOCK: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    left = index < n // 2
    distance = tl.where(left, index, n - 1 - index)
    dtype: tl.constexpr = out.dtype.element_ty
    if dtype == tl.float64:
        # Python float launch arguments otherwise arrive as FP32.
        a = start.to(tl.int64).to(tl.float64, bitcast=True)
        b = end.to(tl.int64).to(tl.float64, bitcast=True)
        delta = step.to(tl.int64).to(tl.float64, bitcast=True)
        pos = distance.to(tl.float64)
    elif dtype == tl.float16 or dtype == tl.bfloat16:
        # Native linspace rounds both the interval and index in output dtype.
        a = start.to(dtype).to(tl.float32)
        b = end.to(dtype).to(tl.float32)
        span = (b - a).to(dtype).to(tl.float32)
        count = (n - 1).to(dtype).to(tl.float32)
        delta = (span / count).to(dtype).to(tl.float32)
        pos = distance.to(tl.float32).to(dtype).to(tl.float32)
    else:
        a = start.to(tl.float32)
        b = end.to(tl.float32)
        delta = step.to(tl.float32)
        pos = distance.to(tl.float32)
    origin = tl.where(left, a, b)
    signed = tl.where(left, pos, -pos)
    if dtype == tl.bfloat16:
        value = origin + (signed * delta).to(tl.bfloat16).to(tl.float32)
    else:
        value = tl.fma(signed, tl.full(signed.shape, delta, signed.dtype), origin)
    tl.store(out + index, value, index < n)


def _bits(value):
    return struct.unpack("=q", struct.pack("=d", value))[0]


def _fp32(value):
    return struct.unpack("=f", struct.pack("=f", value))[0]


def linspace(
    start, end, steps, *, dtype=None, layout=None, device=None, pin_memory=None
):
    logger.debug("GEMS_HYGON_GFX936 LINSPACE")
    if (
        type(steps) is not int
        or steps <= 1
        or type(start) not in (int, float)
        or type(end) not in (int, float)
        or device is None
        or torch.device(device).type != "cuda"
    ):
        return _generic_linspace(
            start,
            end,
            steps,
            dtype=dtype,
            layout=layout,
            device=device,
            pin_memory=pin_memory,
        )
    out = torch.empty(
        steps, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory
    )
    # Interpolate from the nearer endpoint on both small and large grids.
    block = 1024 if steps >= 262144 else 256
    if out.dtype == torch.float64:
        step = _bits((float(end) - float(start)) / (steps - 1))
        start, end = _bits(start), _bits(end)
    elif out.dtype in (torch.float16, torch.bfloat16):
        start, end, step = float(start), float(end), 0
    else:
        if not out.dtype.is_floating_point:
            start, end = int(start), int(end)
        start, end = _fp32(start), _fp32(end)
        step = _fp32(end - start) / _fp32(steps - 1)
    with torch_device_fn.device(out.device):
        _linspace[(triton.cdiv(steps, block),)](
            out, start, end, step, steps, BLOCK=block
        )
    return out
