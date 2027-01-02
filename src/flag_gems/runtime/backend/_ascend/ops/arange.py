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

"""Ascend arange / arange_start override with a wide-tile persistent kernel.

The previous Ascend implementation used a 128-element tile and int64 offset
arithmetic and, for sizes above ``65535 * 128``, launched a truncated grid
with no grid-stride loop, leaving the tail of the output unwritten.  The
kernel here uses int32 block offsets (promoted to int64 only when
``size >= 2**31``), int64 value arithmetic for ``torch.int64`` outputs, a
4096-element tile and a persistent grid capped at the vector-core count.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.arange import _prepare_arange_args
from flag_gems.runtime import torch_device_fn

from ..utils import get_vector_core_count

logger = logging.getLogger(__name__)

_BLOCK = 4096
_MIN_BLOCK = 128


@triton.jit
def _arange_kernel(
    y_ptr,
    start,
    step,
    size,
    BLOCK: tl.constexpr,
    F32: tl.constexpr,
    INT64_INDEX: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    lane = tl.arange(0, BLOCK)
    nblk = tl.cdiv(size, BLOCK)
    if INT64_INDEX:
        pid = pid.to(tl.int64)
        nprog = nprog.to(tl.int64)
        lane = lane.to(tl.int64)
        nblk = nblk.to(tl.int64)
    is_int64: tl.constexpr = y_ptr.dtype.element_ty == tl.int64
    for blk in range(pid, nblk, nprog):
        off = blk * BLOCK + lane
        m = off < size
        if F32:
            val = (start + step * off.to(tl.float32)).to(y_ptr.dtype.element_ty)
        elif is_int64:
            zero64 = tl.full([], 0, dtype=tl.int64)
            val = (start + zero64) + (step + zero64) * off.to(tl.int64)
        else:
            val = start + step * off
            val = val.to(y_ptr.dtype.element_ty)
        tl.store(y_ptr + off, val, mask=m)


def _launch(result, start, step, size, dtype):
    if size == 0:
        return
    if dtype.is_floating_point:
        f32 = True
        start = float(start)
        step = float(step)
    else:
        f32 = False
        start = int(start)
        step = int(step)
    if size <= _MIN_BLOCK:
        blk = _MIN_BLOCK
    elif size >= _BLOCK:
        blk = _BLOCK
    else:
        blk = 1 << (size - 1).bit_length()
        blk = max(_MIN_BLOCK, min(blk, _BLOCK))
    nblk = triton.cdiv(size, blk)
    if size <= blk:
        grid = (1,)
    else:
        cores = get_vector_core_count(result.device, default=0) or 48
        grid = (min(nblk, cores),)
    wide = size >= 2147483648
    with torch_device_fn.device(result.device):
        _arange_kernel[grid](
            result,
            start,
            step,
            size,
            BLOCK=blk,
            F32=f32,
            INT64_INDEX=wide,
        )


def arange_start(
    start, end, step=1, *, dtype=None, layout=None, device=None, pin_memory=None
):
    logger.debug("GEMS_ASCEND ARANGE_START")
    start, end, step, size, dtype = _prepare_arange_args(start, end, step, dtype)
    if pin_memory is None:
        pin_memory = False
    if device is None:
        device = runtime.device.name
    result = torch.empty((size,), device=device, dtype=dtype, pin_memory=pin_memory)
    _launch(result, start, step, size, dtype)
    return result


def arange(end, *, dtype=None, layout=None, device=None, pin_memory=None):
    logger.debug("GEMS_ASCEND ARANGE")
    return arange_start(
        0, end, 1, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory
    )
