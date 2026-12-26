# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.ops.argmax import argmax as _generic_argmax
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@lru_cache(maxsize=16)
def _is_c588(device):
    return "C588" in torch_device_fn.get_device_name(device)


@triton.jit
def _ordered_fp32_key(value):
    bits = value.to(tl.uint32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    # torch.argmax considers both zeros equal and returns the first NaN.
    bits = tl.where(magnitude == 0, 0, bits)
    ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
    return tl.where(magnitude > 0x7F800000, 0xFFFFFFFF, ordered).to(tl.uint32)


@libentry()
@triton.jit
def _wide_argmax_tiles(
    input_ptr,
    scratch_ptr,
    width,
    tiles,
    rows,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(input_ptr + row * width + col, col < width, other=0).to(tl.float32)
    key = tl.where(col < width, _ordered_fp32_key(value), 0)
    largest, first = tl.max(
        key, 0, return_indices=True, return_indices_tie_break_left=True
    )
    tl.store(scratch_ptr.to(tl.pointer_type(tl.uint32)) + row * tiles + tile, largest)
    tl.store(scratch_ptr + (row + rows) * tiles + tile, tile * BLOCK + first)


@libentry()
@triton.jit
def _wide_argmax_finish(
    scratch_ptr,
    output_ptr,
    tiles,
    rows,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.arange(0, BLOCK)
    key = tl.load(
        scratch_ptr.to(tl.pointer_type(tl.uint32)) + row * tiles + tile,
        tile < tiles,
        other=0,
    )
    winner = tl.argmax(key, 0, tie_break_left=True)
    index = tl.load(scratch_ptr + (row + rows) * tiles + winner)
    tl.store(output_ptr + row, index.to(tl.int64))


def _wide_argmax(inp, keepdim):
    block = 2048
    width = inp.shape[-1]
    rows = inp.numel() // width
    tiles = triton.cdiv(width, block)
    scratch = torch.empty((2 * rows, tiles), dtype=torch.int32, device=inp.device)
    shape = (*inp.shape[:-1], 1) if keepdim else inp.shape[:-1]
    out = torch.empty(shape, dtype=torch.int64, device=inp.device)
    with torch_device_fn.device(inp.device):
        _wide_argmax_tiles[(tiles, rows)](
            inp, scratch, width, tiles, rows, block, num_warps=4
        )
        _wide_argmax_finish[(rows,)](
            scratch, out, tiles, rows, triton.next_power_of_2(tiles), num_warps=4
        )
    return out


def argmax(inp, dim=None, keepdim=False, *, dtype=None):
    logger.debug("GEMS_METAX ARGMAX")
    if (
        dtype is None
        and inp.ndim >= 2
        and 128000 <= inp.shape[-1] <= 262144
        and 1 <= inp.numel() // inp.shape[-1] <= 32
        and dim in (-1, inp.ndim - 1)
        and inp.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and inp.is_contiguous()
        and inp.is_cuda
        and _is_c588(inp.device.index)
    ):
        return _wide_argmax(inp, keepdim)
    return _generic_argmax(inp, dim, keepdim, dtype=dtype)
