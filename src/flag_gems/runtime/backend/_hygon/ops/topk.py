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

logger = logging.getLogger(__name__)


@triton.jit
def _topk_tile(
    X,
    Src,
    Dst,
    Values,
    Ids,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    KEEP: tl.constexpr,
    MERGE: tl.constexpr,
    FINAL: tl.constexpr,
):
    row = tl.program_id(1).to(tl.int64)
    tile = tl.program_id(0)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    if MERGE:
        key = tl.load(Src + row * WIDTH + col, col < WIDTH, 0).to(
            tl.uint32, bitcast=True
        )
    else:
        x = tl.load(X + row * N + col, col < N, 0)
        bits = x.to(tl.uint16, bitcast=True).to(tl.uint32)
        magnitude = bits & 0x7FFF
        rank = tl.where(bits >= 0x8000, bits ^ 0xFFFF, bits ^ 0x8000)
        # Equal signed zeros and NaNs compete on their original column.
        rank = tl.where(magnitude == 0, 0x8000, rank)
        rank = tl.where(magnitude > 0x7F80, 0xFFFF, rank).to(tl.uint32)
        # Keep the BF16 score and inverted column in one 32-bit register.
        # N <= 65535 leaves zero reserved for padding, even below -inf.
        packed = (rank << 16) | (0xFFFF - col).to(tl.uint32)
        key = tl.where(col < N, packed, 0).to(tl.uint32)

    winners = tl.topk(key, KEEP)
    slot = tl.arange(0, KEEP)
    if FINAL:
        idx = (0xFFFF - (winners & 0xFFFF)).to(tl.int64)
        value = tl.load(X + row * N + idx)
        tl.store(Values + row * KEEP + slot, value)
        tl.store(Ids + row * KEEP + slot, idx)
    else:
        offset = (row * tl.num_programs(0) + tile) * KEEP + slot
        tl.store(Dst + offset, winners.to(tl.int32, bitcast=True))


def _packed_topk(x, k):
    rows, n = x.shape
    # Use more tiles for narrow batches. Larger batches amortize wider tiles.
    block = 512 if rows <= 8 else 2048
    final_warps = 2 if n > 256 and rows <= 8 else 4
    values = torch.empty((rows, k), dtype=x.dtype, device=x.device)
    ids = torch.empty_like(values, dtype=torch.int64)
    src = ids
    width = n
    while True:
        size = min(block, triton.next_power_of_2(width))
        tiles = triton.cdiv(width, size)
        final = tiles == 1
        dst = (
            ids
            if final
            else torch.empty((rows, tiles * k), dtype=torch.int32, device=x.device)
        )
        _topk_tile[(tiles, rows)](
            x,
            src,
            dst,
            values,
            ids,
            n,
            width,
            size,
            k,
            width != n,
            final,
            num_warps=final_warps if final else 4,
        )
        if final:
            return values, ids
        src, width = dst, tiles * k


def topk(x, k, dim=-1, largest=True, sorted=True):
    if (
        not torch.compiler.is_compiling()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and dim in (-1, 1)
        and k == 32
        and largest
        and sorted
        and 0 < x.shape[0] <= 64
        and 128 <= x.shape[1] <= 65535
        and x.is_contiguous()
        and not (x.requires_grad and torch.is_grad_enabled())
    ):
        props = torch.cuda.get_device_properties(x.device)
        if getattr(props, "gcnArchName", "").split(":")[0] == "gfx938":
            logger.debug("GEMS_HYGON TOPK")
            with torch.cuda.device(x.device):
                return _packed_topk(x, k)
    from flag_gems.ops.topk import topk as portable_topk

    return portable_topk(x, k, dim, largest, sorted)
