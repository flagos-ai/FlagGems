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
#
"""Pack row and column quads directly without permuting a distributed tile."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops._sparse_semi_structured_apply import _pack4
from flag_gems.ops._sparse_semi_structured_apply import (
    _sparse_semi_structured_apply as _generic_apply,
)
from flag_gems.ops._sparse_semi_structured_apply import _validate
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _read_entry(x, mask, row, col, k, sr, sc):
    # Native 8x8 mask: p = row % 8, q = col % 8.
    # lane = 4*(p//4) + 2*(q//4) + (p//2)%2, bitpos = 4*(p%2) + q%4.
    lane = 4 * ((row // 4) % 2) + 2 * ((col // 4) % 2) + ((row // 2) % 2)
    byte = tl.load(mask + (row // 8) * k + (col // 8) * 8 + lane)
    bit = (byte.to(tl.int32) >> ((row % 2) * 4 + col % 4)) & 1
    value = tl.load(x + row * sr + col * sc)
    return value, bit


@triton.jit
def _pack_quads(
    x, mask, out, m, k, sr, sc, TRANSPOSE: tl.constexpr, BLOCK: tl.constexpr
):
    # M and K are multiples of 32 and 64, so each result fills whole blocks.
    pos = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if TRANSPOSE:
        col = pos // (m // 2)
        row = (pos % (m // 2) // 2) * 4
        dr: tl.constexpr = 1
        dc: tl.constexpr = 0
    else:
        row = pos // (k // 2)
        col = (pos % (k // 2) // 2) * 4
        dr: tl.constexpr = 0
        dc: tl.constexpr = 1
    a, p = _read_entry(x, mask, row, col, k, sr, sc)
    b, q = _read_entry(x, mask, row + dr, col + dc, k, sr, sc)
    c, r = _read_entry(x, mask, row + 2 * dr, col + 2 * dc, k, sr, sc)
    d, s = _read_entry(x, mask, row + 3 * dr, col + 3 * dc, k, sr, sc)
    first, second = _pack4(a, b, c, d, p, q, r, s)
    val = tl.where(pos % 2 == 0, first, second)
    tl.store(out + pos, val)


def _sparse_semi_structured_apply(input, thread_masks):
    logger.debug("GEMS_KUNLUNXIN SPARSE_SEMI_STRUCTURED_APPLY")
    _validate(input, thread_masks)
    m, k = input.shape
    with torch_device_fn.device(input.device):
        if triton.runtime.driver.active.get_current_target().arch != 3:
            return _generic_apply(input, thread_masks)
        if input.device != thread_masks.device:
            raise RuntimeError("Expected input and mask on the same device")
        # The op consumes packed bytes from the storage offset regardless of
        # the leading stride. An overlapping view may lack the final records.
        available = (
            thread_masks.untyped_storage().nbytes() - thread_masks.storage_offset()
        )
        if available < m * k // 8:
            raise RuntimeError("Not enough packed mask bytes")
        rows = input.new_empty((m, k // 2))
        cols = input.new_empty((k, m // 2))
        # Pack raw 16-bit words so KL3 cannot promote BF16 loads before bitcast.
        words = input.view(torch.int16)
        grid = (m * k // 512,)
        for out, transpose in ((rows, False), (cols, True)):
            _pack_quads[grid](
                words,
                thread_masks,
                out.view(torch.int16),
                m,
                k,
                *words.stride(),
                transpose,
                256,
            )
        return rows, cols
