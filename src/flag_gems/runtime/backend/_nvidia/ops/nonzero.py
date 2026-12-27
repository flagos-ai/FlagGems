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

from flag_gems.ops.masked_scatter import _tile_prefix
from flag_gems.ops.nonzero import nonzero as generic_nonzero
from flag_gems.ops.nonzero_static import _load_nonzero_flags
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["n"])
def _count_tiles(x, counts, n, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    i = tile * BLOCK + tl.arange(0, BLOCK)
    flags = _load_nonzero_flags(x, i, i < n, False)
    tl.store(counts + tile, tl.sum(flags.to(tl.int32), 0))


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["n", "cols", "count"])
def _write_tiles(
    x, prefix, out, n, cols, count, MATRIX: tl.constexpr, BLOCK: tl.constexpr
):
    tile = tl.program_id(0)
    i = tile * BLOCK + tl.arange(0, BLOCK)
    flags = _load_nonzero_flags(x, i, i < n, False)
    before = tl.load(prefix + tl.maximum(0, tile - 1), tile > 0, 0)
    row = before + tl.cumsum(flags.to(tl.int32), 0) - 1
    dst = tl.where(flags, row, 0).to(tl.int64)
    if MATRIX:
        tl.store(out + dst, i // cols, flags)
        tl.store(out + dst + count, i % cols, flags)
    else:
        tl.store(out + dst, i, flags)


def nonzero(inp, *, as_tuple=False):
    logger.debug("GEMS_NVIDIA NONZERO")
    n = inp.numel()
    rank = inp.ndim
    if (
        rank not in (1, 2)
        or not 0 < n < 2**31
        or not inp.is_contiguous()
        or inp.is_complex()
        or inp.is_neg()
    ):
        return generic_nonzero(inp, as_tuple=as_tuple)

    # An int32 inclusive scan over tile counts suffices for these sizes.
    # Keep output addresses wide since the second column can exceed INT_MAX.
    block = 1024
    tiles = triton.cdiv(n, block)
    with torch_device_fn.device(inp.device):
        counts = torch.empty(tiles, dtype=torch.int32, device=inp.device)
        _count_tiles[(tiles,)](inp, counts, n, BLOCK=block)
        prefix = _tile_prefix(counts)
        count = int(prefix[-1].item())
        out = torch.empty_strided(
            (count, rank), (1, count), dtype=torch.int64, device=inp.device
        )
        if count:
            _write_tiles[(tiles,)](
                inp, prefix, out, n, inp.shape[-1], count, MATRIX=rank == 2, BLOCK=block
            )
    return out.unbind(1) if as_tuple else out


def nonzero_numpy(inp):
    logger.debug("GEMS_NVIDIA NONZERO_NUMPY")
    return list(nonzero(inp, as_tuple=True))
