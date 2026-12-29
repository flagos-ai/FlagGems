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

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops._nested_view_from_jagged import _nested_view_from_jagged
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


_LANE_BYTES = 8
_WARP = 64
_MAX_WARPS = 32


@triton.jit
def _copy_flat_kernel(src_ptr, dst_ptr, n, BLOCK: tl.constexpr, EXACT: tl.constexpr):
    """One BLOCK-wide tile per program: dst[i] = src[i]."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if EXACT:
        tl.store(dst_ptr + offs, tl.load(src_ptr + offs))
    else:
        mask = offs < n
        tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=mask), mask=mask)


def _launch_shape(n, elem_size):
    """Tile width and warp count for an element count and element size.

    The warp count is the free parameter: once a lane owns ``_LANE_BYTES``, the
    tile follows from it, which keeps the per-lane access width constant across
    dtypes instead of letting it drift with a hard-coded tile. The tile shrinks
    for launch-bound counts but never below one warp's worth of work, which
    would leave lanes idle.
    """
    lane_group = _WARP * max(1, _LANE_BYTES // elem_size)
    block = lane_group * _MAX_WARPS
    while block > n and block > lane_group:
        block //= 2
    return block, max(1, block // lane_group)


def _copy_values(values):
    """Allocate the owned destination and fill it with a Triton device copy."""
    n = values.numel()
    out = torch.empty_like(values)
    block, num_warps = _launch_shape(n, values.element_size())
    grid = triton.cdiv(n, block)
    exact = (n % block) == 0
    with torch_device_fn.device(values.device.index):
        _copy_flat_kernel[(grid,)](
            values,
            out,
            n,
            BLOCK=block,
            EXACT=exact,
            num_warps=num_warps,
            num_stages=1,
        )
    return out


def _nested_view_from_jagged_copy(
    self: torch.Tensor,
    offsets: torch.Tensor,
    dummy: torch.Tensor,
    lengths=None,
    ragged_idx=1,
    min_seqlen=None,
    max_seqlen=None,
):
    """Constructs a jagged-layout nested tensor from a flat buffer `self`,
    splitting the packed jagged dimension into batch elements according to
    `offsets` / `lengths`. The `_copy` variant owns a fresh copy of the buffer,
    which is produced here by a Triton kernel before building the nested view.

    The copy is one flat BLOCK-wide tile per program, with the tile sized on the
    host so that every lane moves a fixed number of bytes whatever the dtype;
    a launch costs a fixed term plus a per-program term on this backend, so the
    tile also shrinks until a small tensor fits in a single program. A mask-free
    store is used when the tile divides the count exactly. The payload bits are
    copied unchanged -- no cast, no arithmetic.
    """
    logger.debug("GEMS _NESTED_VIEW_FROM_JAGGED_COPY")

    src = self.contiguous() if not self.is_contiguous() else self
    values_copy = _copy_values(src) if src.numel() else torch.empty_like(src)

    return _nested_view_from_jagged(
        values_copy,
        offsets,
        dummy,
        lengths,
        ragged_idx,
        min_seqlen,
        max_seqlen,
    )
