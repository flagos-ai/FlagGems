# Copyright 2026, The FlagOS Contributors.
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

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry


@libentry()
@triton.jit
def _cosine_partials(A, B, Partial, D, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    offset = row.to(tl.int64) * D + cols
    x = tl.load(A + offset, cols < D, 0.0).to(tl.float32)
    y = tl.load(B + offset, cols < D, 0.0).to(tl.float32)
    tiles = tl.num_programs(0)
    dest = Partial + row * 3 * tiles + tile
    tl.store(dest, tl.sum(x * y, axis=0))
    tl.store(dest + tiles, tl.sum(x * x, axis=0))
    tl.store(dest + 2 * tiles, tl.sum(y * y, axis=0))


@libentry()
@triton.jit
def _cosine_finish(Partial, Out, tiles, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    src = Partial + row * 3 * tiles + cols
    dot = tl.sum(tl.load(src, cols < tiles, 0.0), axis=0)
    xx = tl.sum(tl.load(src + tiles, cols < tiles, 0.0), axis=0)
    yy = tl.sum(tl.load(src + 2 * tiles, cols < tiles, 0.0), axis=0)
    left = tl.maximum(tl.sqrt(xx), eps)
    right = tl.maximum(tl.sqrt(yy), eps)
    tl.store(Out + row, dot / (left * right))


def cosine_similarity_wide(x1, x2, out, rows, width, eps):
    # Split long reductions across the grid, then combine the three sums per row.
    block = 2048
    tiles = triton.cdiv(width, block)
    partial = torch.empty((rows, 3, tiles), dtype=torch.float32, device=x1.device)
    _cosine_partials[(tiles, rows)](x1, x2, partial, width, block, num_warps=4)
    _cosine_finish[(rows,)](
        partial,
        out,
        tiles,
        eps,
        triton.next_power_of_2(tiles),
        num_warps=1 if tiles <= 128 else 4,
    )
