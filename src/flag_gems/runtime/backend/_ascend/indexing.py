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

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn


@triton.jit(debug=True)
def _index_put_scalar_membership(
    dst,
    scalar,
    indices,
    SIZE: tl.constexpr,
    WIDTHS: tl.constexpr,
    STRIDES: tl.constexpr,
    COUNT: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    NEGATIVE: tl.constexpr,
    BLOCK: tl.constexpr,
    POINTS: tl.constexpr,
):
    # A lane owns a destination element. Match whole index tuples so that
    # separated axes and repeated tuples have the same semantics as adjacent axes.
    pos = tl.arange(0, BLOCK)
    point = tl.arange(0, POINTS)
    live = point < COUNT
    matches = (pos < SIZE)[:, None] & live[None, :]
    for axis in tl.static_range(len(WIDTHS)):
        idx = tl.load(indices + axis * COUNT + point, live, 0).to(tl.int64)
        if NEGATIVE:
            idx = tl.where(idx < 0, idx + WIDTHS[axis], idx)
        valid = (idx >= 0) & (idx < WIDTHS[axis])
        tl.device_assert((~live) | valid, "index out of bounds")
        coord = (pos // STRIDES[axis]) % WIDTHS[axis]
        matches &= valid[None, :] & (coord[:, None] == idx[None, :])

    hits = tl.sum(matches.to(tl.int32), axis=1)
    value = tl.load(scalar)
    old = tl.load(dst + pos, pos < SIZE, 0)
    if ACCUMULATE:
        # Preserve the rounding of each update, including duplicate indices.
        result = old
        for step in tl.static_range(COUNT):
            result = tl.where(hits > step, result + value, result)
    else:
        result = tl.where(hits > 0, value, old)
    tl.store(dst + pos, result, (pos < SIZE) & (hits > 0))


def _try_scalar_membership(base, axes, indices, scalar, mode, negative):
    # Bound the membership matrix to one 256 x 16 tile. Larger selections
    # and strided destinations keep the general checked scatter.
    if (
        not axes
        or len(axes) > 4
        or not base.is_contiguous()
        or not 0 < base.numel() <= 256
        or not 0 < indices[0].numel() <= 16
        or base.dtype not in (torch.float32, torch.int32)
    ):
        return False

    coords = indices[0].contiguous() if len(axes) == 1 else torch.stack(indices)
    with torch_device_fn.device(base.device):
        _index_put_scalar_membership[(1,)](
            base,
            scalar,
            coords,
            SIZE=base.numel(),
            WIDTHS=tuple(base.size(a) for a in axes),
            STRIDES=tuple(base.stride(a) if base.size(a) > 1 else 1 for a in axes),
            COUNT=indices[0].numel(),
            ACCUMULATE=mode == "add",
            NEGATIVE=negative,
            BLOCK=256,
            POINTS=16,
        )
    return True
