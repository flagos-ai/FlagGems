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
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime.backend._ascend import heuristics_config_utils as _hcu
from flag_gems.runtime.backend._ascend.tensorview import (
    HAS_TENSORVIEW,
    next_pow2,
    tensorview_call,
    tile_fits_ub,
    tile_rows_for_ub,
)
from flag_gems.runtime.backend._ascend.utils import CORE_NUM
from flag_gems.runtime.backend._ascend.utils.launch_cache import launch
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)

if HAS_TENSORVIEW:
    import triton.experimental.tle as tle_exp
    from triton.experimental.tle import tile_load, tile_store


@libentry()
@triton.heuristics(_hcu.HEURISTICS_CONFIGS["index_select"])
@triton.jit
def index_select_kernel(
    inp, out, M, N, index, index_len, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
):
    pid_x = ext.program_id(axis=0)
    pid_y = ext.program_id(axis=1)
    num_pid_x = ext.num_programs(axis=0)
    loop_count = tl.cdiv(M, num_pid_x)
    for loop in range(0, loop_count):
        rows_offsets = (pid_x * loop_count + loop) * BLOCK_M + tl.arange(0, BLOCK_M)[
            :, None
        ]
        rows_mask = rows_offsets < M
        cols_offsets = pid_y * BLOCK_N + tl.arange(0, BLOCK_N)

        out_mask = rows_mask and (cols_offsets < index_len)

        indices = tl.load(
            index + cols_offsets, mask=(cols_offsets < index_len), other=0
        )
        inp_off = rows_offsets * N + indices[None, :]
        out_off = rows_offsets * index_len + cols_offsets[None, :]

        selected = tl.load(inp + inp_off, mask=rows_mask, other=0.0)
        tl.store(out + out_off, selected, mask=out_mask)


try:
    from triton.language.extra.cann import extension as _al
except ImportError:
    _al = None


@triton.jit
def _select_rows_kernel(
    src, idx, dst, count, HEIGHT: tl.constexpr, WIDTH: tl.constexpr, TILE: tl.constexpr
):
    # DMA complete rows in batches. Never hand an out-of-range
    # row to index_select_simd, which does not check its argument.
    for pid in range(tl.program_id(0), tl.cdiv(count, TILE), tl.num_programs(0)):
        row = pid * TILE + tl.arange(0, TILE)
        ix = tl.load(idx + row, row < count, other=0)
        tl.device_assert((ix >= 0) & (ix < HEIGHT), "index_select index out of bounds")
        ix = ix.to(tl.int32)
        ix = tl.where((ix >= 0) & (ix < HEIGHT), ix, 0)
        data = _al.index_select_simd(
            src=src,
            dim=0,
            index=ix,
            src_shape=[HEIGHT, WIDTH],
            src_offset=[-1, 0],
            read_shape=[-1, WIDTH],
        )
        offset = row[:, None] * WIDTH + tl.arange(0, WIDTH)[None, :]
        tl.store(dst + offset, data, (row < count)[:, None])


@triton.jit
def _select_short_kernel(
    src, idx, dst, height, WIDTH: tl.constexpr, BLOCK: tl.constexpr
):
    # For a short list a single row per program exposes more parallelism
    # than one index_select_simd batch for the entire output.
    row = tl.program_id(0)
    ix = tl.load(idx + row)
    valid = (ix >= 0) & (ix < height)
    tl.device_assert(valid, "index_select index out of bounds")
    col = tl.arange(0, BLOCK)
    if valid:
        value = tl.load(src + ix.to(tl.int32) * WIDTH + col, col < WIDTH, other=0)
        tl.store(dst + row * WIDTH + col, value, col < WIDTH)


@triton.jit
def _select_vector_kernel(
    src, idx, dst, size, count, BLOCK: tl.constexpr, LOCAL: tl.constexpr
):
    for pid in range(tl.program_id(0), tl.cdiv(count, BLOCK), tl.num_programs(0)):
        pos = pid * BLOCK + tl.arange(0, BLOCK)
        ix = tl.load(idx + pos, pos < count, other=0)
        tl.device_assert((ix >= 0) & (ix < size), "index_select index out of bounds")
        ix = ix.to(tl.int32)
        valid = (ix >= 0) & (ix < size)
        if LOCAL:
            lane = tl.arange(0, LOCAL)
            data = tl.load(src + lane, lane < size, other=0)
            # Ascend 3.5 gather accepts float32 but rejects int32. Move the
            # original bits through the vector instruction without rounding.
            words = data.to(tl.float32, bitcast=True)
            value = tl.gather(words, tl.where(valid, ix, 0), axis=0).to(
                tl.int32, bitcast=True
            )
        else:
            value = tl.load(src + ix, valid, other=0)
        tl.store(dst + pos, value, pos < count)


def _index_select_generic(inp, dim, index):
    logger.debug("GEMS_ASCEND INDEX_SELECT")
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    assert index.ndim <= 1, "Index should have dimension 1 or 0"
    # NOTE: there used to be an
    #   assert ((i >= 0 and i < inp.size(dim)) for i in index)
    # here. The generator expression is always truthy, so it never validated
    # anything, but creating it still evaluates `iter(index)` eagerly, and
    # `Tensor.__iter__` unbinds the whole index on the host (~4096
    # `torch.as_strided` calls for a 4096-element index, ~11 ms per call).
    # Removed for #9127; range checking would need a device->host reduction.

    if index.ndim == 0:
        index = index.unsqueeze(0)
    index = index.contiguous()
    dim = dim % inp.ndim
    inp_shape = list(inp.shape)
    index_len = index.numel()

    if index_len == 0 or (inp.numel() == 0 and inp_shape[dim] > 0):
        out_shape = list(inp_shape)
        out_shape[dim] = index_len
        return torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    if (
        inp.numel() == inp_shape[dim]
        and inp.is_contiguous()
        and 0 < inp.numel() < 2**31
        and 0 < index_len <= 65535 * 16
        and inp.dtype in (torch.int32, torch.int64)
        and index.dtype in (torch.int32, torch.int64)
        and index.device == inp.device
    ):
        inp_shape[dim] = index_len
        out = inp.new_empty(inp_shape)
        local = 0
        if inp.numel() <= 2048 and inp.dtype == torch.int32:
            local = 1 << (inp.numel() - 1).bit_length()
        block = 256 if local else 16
        launch(
            _select_vector_kernel,
            min(CORE_NUM, (index_len + block - 1) // block),
            (inp, index, out),
            (inp.numel(), index_len, block, local),
        )
        return out

    # `index_select_kernel` tiles the *selected* axis (BLOCK_N spans `index`),
    # so with dim=0 on a wide contiguous tensor -- e.g. the (vocab, hidden)
    # embedding weight that vLLM looks up -- the lanes of a tile read one
    # element from a different row each and the loads are completely scattered.
    # Measured on Ascend 910C for a (32000, 4096) weight this costs ~37 ms,
    # against ~0.04 ms for the native row gather and ~0.3 ms for the adjacent
    # index kernel that copies contiguous row tiles (#9127). Delegate to it.
    if dim == 0 and inp.is_contiguous():
        width = math.prod(inp_shape[1:])
        if (
            0 < inp.numel() < 2**31
            and index_len <= 32
            and 1 <= width <= 4096
            and index.dtype in (torch.int32, torch.int64)
            and index.device == inp.device
            and inp.dtype
            in (torch.int32, torch.int64, torch.float16, torch.bfloat16, torch.float32)
        ):
            out = inp.new_empty((index_len, *inp_shape[1:]))
            launch(
                _select_short_kernel,
                index_len,
                (inp, index, out),
                (inp_shape[0], width, 1 << (width - 1).bit_length()),
            )
            return out
        tile = max(1, min(128, 16384 >> (width - 1).bit_length()))
        if (
            0 < inp.numel()
            and index_len <= 65535 * tile
            and hasattr(_al, "index_select_simd")
            and 32 <= width <= 8192
            and width % 32 == 0
            and max(inp.numel(), index_len * width) < 2**31
            and index.dtype in (torch.int32, torch.int64)
            and index.device == inp.device
            and inp.dtype in (torch.float16, torch.bfloat16, torch.float32)
        ):
            out = inp.new_empty((index_len, *inp_shape[1:]))
            launch(
                _select_rows_kernel,
                min(CORE_NUM, (index_len + tile - 1) // tile),
                (inp, index, out),
                (index_len, inp_shape[0], width, tile),
            )
            return out
        from .index import index as adjacent_index

        return adjacent_index(inp, [index])

    # with dim_compress
    inp = dim_compress(inp, dim)
    N = inp_shape[dim]
    M = inp.numel() // N
    out_shape = list(inp.shape)
    out_shape[inp.ndim - 1] = index_len
    out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    def grid(meta):
        dim0 = triton.cdiv(M, meta["BLOCK_M"])
        dim1 = triton.cdiv(index_len, meta["BLOCK_N"]) if index_len > 0 else 1
        while dim0 * dim1 >= 65536:
            dim0 = triton.cdiv(dim0, 2)
        return (
            dim0,
            dim1,
        )

    index_select_kernel[grid](inp, out, M, N, index, index_len)
    if dim != out.ndim - 1:
        order = [i for i in range(out.ndim - 1)]
        order.insert(dim, out.ndim - 1)
        return out.permute(order).contiguous()
    else:
        return out


# ---------------------------------------------------------------------------
# TensorView fast path
#
# Selecting along dim 0 keeps every selected row contiguous, so an index names a
# whole row. That is exactly the shape a GatherScatterView handles: the sparse
# dimension takes the index tensor and the payload (the row) transfers as one
# block DMA, instead of the generic kernel's masked element-wise gather. The
# output rows are consecutive, so they go out through a PartitionView.
#
# Only dim 0 qualifies. Any other dim would need the input transposed first,
# which costs more than the DMA saves.
# ---------------------------------------------------------------------------
BLOCK_M = 32

if HAS_TENSORVIEW:

    @triton.jit
    def index_select_tv_kernel(
        out,
        inp,
        index,
        num_indices,
        num_rows,
        WIDTH: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_WIDTH: tl.constexpr,
    ):
        tile = tl.program_id(0)
        offsets = tile * BLOCK_M + tl.arange(0, BLOCK_M)
        # The tail tile reads -1 for the slots past the index. Bounds checking
        # makes the gather read those rows as padding rather than from outside
        # the input, and the output PartitionView clips them on store because
        # they lie past num_indices, so neither side needs a mask.
        rows = tl.load(index + offsets, mask=offsets < num_indices, other=-1).to(
            tl.int32
        )

        inp_view = tle_exp.make_gather_scatter_view(
            inp,
            shape=[num_rows, WIDTH],
            strides=[WIDTH, 1],
            tile=[BLOCK_M, BLOCK_WIDTH],
            sparse_dim=[0],
            bounds_check=True,
        )
        # Reference UB through the module rather than capturing it as a global:
        # the address-space singleton is rebuilt on reimport, and Triton rejects
        # a cached kernel whose captured globals changed identity.
        selected = tile_load(
            inp_view, index=(rows, 0), dst_space=tle_exp.language.dsa.ascend.UB
        )

        out_view = tle_exp.make_partition_view(
            out,
            shape=[num_indices, WIDTH],
            strides=[WIDTH, 1],
            tile=[BLOCK_M, BLOCK_WIDTH],
        )
        tile_store(
            out_view,
            value=selected,
            index=(tile, 0),
            src_space=tle_exp.language.dsa.ascend.UB,
        )

    def _index_select_tensorview(inp, dim, index, block_m=None):
        logger.debug("GEMS_ASCEND INDEX_SELECT(TENSORVIEW)")
        if index.ndim == 0:
            index = index.unsqueeze(0)
        index = index.contiguous()
        inp = inp.contiguous()
        num_rows = inp.shape[0]
        # Trailing dimensions collapse into one contiguous row.
        width = math.prod(inp.shape[1:]) if inp.dim() > 1 else 1
        if block_m is None:
            # One gathered tile is live.
            block_m = tile_rows_for_ub(
                next_pow2(width) * inp.element_size(), 1, BLOCK_M
            )
        num_indices = index.numel()
        out = torch.empty(
            (num_indices, *inp.shape[1:]), dtype=inp.dtype, device=inp.device
        )
        grid = (-(-num_indices // block_m),)
        index_select_tv_kernel[grid](
            out,
            inp,
            index,
            num_indices,
            num_rows,
            WIDTH=width,
            BLOCK_M=block_m,
            BLOCK_WIDTH=next_pow2(width),
        )
        return out

    def _tensorview_eligible(inp, dim, index):
        if not inp.is_contiguous() and inp.dim() > 1:
            # The fast path calls .contiguous(), but for a non-contiguous input
            # that copy can cost more than the DMA saves.
            return False
        if not (
            dim % max(inp.ndim, 1) == 0
            and index.ndim <= 1
            and index.numel() > 0
            and inp.numel() > 0
        ):
            return False
        # The trailing dimensions collapse into one row, so they can make a row
        # too wide to stage: (200, 40999, 3) is a 122997-element row, which
        # rounds up to a 131072-wide tile and overflows UB. Mirror the launch's
        # budget here, or that shape reaches the kernel and fails to compile.
        width = math.prod(inp.shape[1:]) if inp.dim() > 1 else 1
        return tile_fits_ub(next_pow2(width) * inp.element_size(), 1)

    def index_select(inp, dim, index):
        assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
        assert index.ndim <= 1, "Index should have dimension 1 or 0"
        if not _tensorview_eligible(inp, dim, index):
            return _index_select_generic(inp, dim, index)
        return tensorview_call(
            "INDEX_SELECT",
            _index_select_tensorview,
            _index_select_generic,
            inp,
            dim,
            index,
        )

else:
    index_select = _index_select_generic
