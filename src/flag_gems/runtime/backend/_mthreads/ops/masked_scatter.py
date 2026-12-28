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

from flag_gems.ops.masked_scatter import (
    _masked_scatter,
    _masked_scatter_dense_out,
    _masked_scatter_impl,
    _masked_scatter_inplace_impl,
    _masked_scatter_tile_counts,
    _tile_prefix,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(debug=False, do_not_specialize=["n", "source_n"])
def _small_eager(
    inp,
    out,
    mask,
    source,
    count_out,
    n,
    source_n,
    BLOCK: tl.constexpr,
    CHECK_SOURCE: tl.constexpr,
    DENSE_OUTPUT: tl.constexpr,
):
    i = tl.arange(0, BLOCK).to(tl.int64)
    active = i < n
    selected = active & (tl.load(mask + i, active, 0) != 0)
    counts = tl.cumsum(selected.to(tl.int32), 0)
    enough = True
    if CHECK_SOURCE:
        total = tl.sum(selected.to(tl.int32), 0)
        enough = total <= source_n
        tl.store(count_out, total)
    source_index = counts.to(tl.int64) - 1
    write = selected & enough & (source_index >= 0) & (source_index < source_n)
    # Every legal selected lane has an in-range source coordinate. On an
    # insufficient source there are no writes, even to a functional result.
    value = tl.load(source + tl.where(write, source_index, 0), write, 0)
    if DENSE_OUTPUT:
        unchanged = tl.load(inp + i, active & enough & ~write, 0)
        tl.store(out + i, tl.where(write, value, unchanged), active & enough)
    else:
        tl.store(out + i, value, write)


def _eager_allowed():
    # The scalar host check synchronizes this eager call, so it is forbidden
    # during graph capture. If capture state is unavailable keep the existing
    # checked device path rather than assuming eager execution.
    is_capturing = getattr(torch_device_fn, "is_current_stream_capturing", None)
    return is_capturing is not None and is_capturing() is False


def _try_eager(inp, out, mask, source, dense_output):
    if not dense_output and (
        torch._C._is_alias_of(out, mask) or torch._C._is_alias_of(out, source)
    ):
        return None
    if not _eager_allowed():
        return None

    n, source_n = out.numel(), source.numel()
    check = source_n < n
    if n <= 4096:
        block = triton.next_power_of_2(n)
        count = torch.empty((), dtype=torch.int32, device=out.device) if check else mask
        num_warps = 16 if block >= 4096 else (8 if block >= 2048 else 4)
        _small_eager[(1,)](
            inp,
            out,
            mask,
            source,
            count,
            n,
            source_n,
            BLOCK=block,
            CHECK_SOURCE=check,
            DENSE_OUTPUT=dense_output,
            num_warps=num_warps,
        )
        if check and count.item() > source_n:
            raise RuntimeError("masked_scatter source has too few elements")
        return out

    block = 512 if dense_output else 1024
    tiles = triton.cdiv(n, block)
    count_dtype = torch.int32 if n < 2**31 else torch.int64
    counts = torch.empty(tiles, dtype=count_dtype, device=out.device)
    _masked_scatter_tile_counts[(tiles,)](mask, counts, n, BLOCK=block)
    prefix = _tile_prefix(counts)
    if check and prefix[-1].item() > source_n:
        raise RuntimeError("masked_scatter source has too few elements")
    # For a small source the complete prefix has already been checked. For
    # a full-capacity source, the count is bounded by n for all masks.
    if dense_output:
        _masked_scatter_dense_out[(tiles,)](
            inp,
            out,
            mask,
            source,
            prefix,
            n,
            source_n,
            BLOCK=block,
            HAS_PREFIX=True,
        )
    else:
        _masked_scatter[(tiles,)](
            out,
            mask,
            source,
            prefix,
            n,
            source_n,
            tiles,
            BLOCK=block,
            CHECK_SOURCE=False,
            debug=False,
        )
    return out


def masked_scatter(inp, mask, source):
    logger.debug("GEMS_MTHREADS MASKED_SCATTER")
    return _masked_scatter_impl(inp, mask, source, _try_eager)


def masked_scatter_(inp, mask, source):
    logger.debug("GEMS_MTHREADS MASKED_SCATTER_")
    return _masked_scatter_inplace_impl(inp, mask, source, _try_eager)
