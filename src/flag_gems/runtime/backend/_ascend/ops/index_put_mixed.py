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

"""Ordered overwrite of logical slices with one writer per destination."""

import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.index_put import _normalized_rows, _prepare
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.indexing_kernels import launch_index, selection_layout

# Bound both comparison work and the temporary payloads. Large sparse writes
# stay on the strided path and never expand their entire destination plane.
_MAX_LOGICAL_VISITS = 4 * (1 << 20)


def mixed_overwrite_eligible(inp, indices, accumulate):
    if (
        accumulate
        or not 0 < inp.numel() <= _MAX_LOGICAL_VISITS
        or inp.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or len(indices) > inp.ndim
    ):
        return False
    axes = tuple(i for i, index in enumerate(indices) if index is not None)
    if not axes or axes == (0,) or len(axes) == inp.ndim:
        return False
    tensors = [indices[axis] for axis in axes]
    if any(
        not isinstance(t, torch.Tensor) or t.dtype not in (torch.int32, torch.int64)
        for t in tensors
    ):
        return False
    try:
        count = math.prod(torch.broadcast_shapes(*(t.shape for t in tensors)))
    except RuntimeError:
        return False  # The common normalizer reports the indexing error.
    rows = math.prod(inp.size(axis) for axis in axes)
    if count == 0 or count * max(rows, inp.numel() // rows) > _MAX_LOGICAL_VISITS:
        return False
    if inp.device.type == "npu":
        with torch_device_fn.device(inp.device):
            if torch_device_fn.is_current_stream_capturing():
                return False
    return True


@triton.jit
def _last_update_kernel(
    offsets, sources, touched, rows, count, BLOCK_R: tl.constexpr, BLOCK_K: tl.constexpr
):
    # Only the indexed dimensions participate in matching. No [rows, count]
    # buffer and no indirect destination stores, even for duplicate tuples.
    for block in range(tl.program_id(0), tl.cdiv(rows, BLOCK_R), tl.num_programs(0)):
        row = block * BLOCK_R + tl.arange(0, BLOCK_R)
        last = tl.full((BLOCK_R,), -1, tl.int32)
        for start in range(0, count, BLOCK_K):
            pos = start + tl.arange(0, BLOCK_K)
            dst = tl.load(offsets + pos, pos < count, -1)
            hit = row[:, None] == dst[None, :]
            last = tl.maximum(last, tl.max(tl.where(hit, pos[None, :], -1), 1))
        tl.store(sources + row, tl.maximum(last, 0), row < rows)
        tl.store(touched + row, last >= 0, row < rows)


def mixed_overwrite(inp, indices, values, *, inplace=False):
    from flag_gems import add, copy_, mul, where_self

    from .index_put import _check_index_put_bounds, _select_source

    _, axes, tensors, prepared = _prepare(inp, indices, values)
    basic = tuple(axis for axis in range(inp.ndim) if axis not in axes)
    order = axes + basic
    rows = math.prod(inp.size(axis) for axis in axes)
    count = tensors[0].numel()

    # Validate each component before flattening. An out-of-range column must
    # never carry into a valid row. The work bound then guarantees int32 keys.
    offsets = None
    for axis, index in zip(axes, tensors):
        size = inp.size(axis)
        coord = _normalized_rows(inp, index, axis)
        _check_index_put_bounds(coord, size)
        coord = coord.to(torch.int32)
        offsets = coord if offsets is None else add(mul(offsets, size), coord)

    sources = torch.empty(rows, dtype=torch.int64, device=inp.device)
    touched = torch.empty(rows, dtype=torch.bool, device=inp.device)
    with torch_device_fn.device(inp.device):
        block_r = 32
        grid = (min(triton.cdiv(rows, block_r), 1024),)
        _last_update_kernel[grid](offsets, sources, touched, rows, count, block_r, 64)

    # Put the broadcast index block first, preserving the relative order of
    # every basic dimension for adjacent and separated advanced axes alike.
    index_shape = tensors[0].shape
    _, _, before = selection_layout(inp.shape, axes, index_shape)
    advanced = tuple(range(before, before + len(index_shape)))
    payload = prepared.movedim(advanced, tuple(range(len(index_shape))))
    payload = payload.reshape(count, -1)
    selected = torch.empty((rows, payload.size(1)), dtype=inp.dtype, device=inp.device)
    launch_index(payload, (0,), [sources], selected, mode="gather", negative=False)
    original = inp.permute(order).reshape(rows, -1)
    # Permuting even a dense input can leave a transposed source here.
    result = where_self(touched[:, None], selected, _select_source(original))
    inverse = tuple(order.index(axis) for axis in range(inp.ndim))
    result = result.view(tuple(inp.size(axis) for axis in order)).permute(inverse)
    if inplace:
        return copy_(inp, result)
    if result.stride() == inp.stride():
        return result
    out = torch.empty_like(inp, memory_format=torch.preserve_format)
    return copy_(out, result)
