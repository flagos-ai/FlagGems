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

from flag_gems import runtime
from flag_gems.utils import dim_compress, libentry

from ..utils.config_utils import MAX_GRID_DIM

logger = logging.getLogger(__name__)

# GCU400 hard limit: grid.y <= 255 (same GCU_MAX_GRID_Y as addmm/_addmm_activation).
# When index_len / inner exceeds 255*BLOCK, the cdiv'd y dimension raises OutOfResources,
# so both kernels use a grid-stride loop over all y blocks (precedent: cummin dual-axis striding).
GCU_MAX_GRID_Y = 63


@libentry()
@triton.heuristics(runtime.get_heuristic_config("index_select"))
@triton.jit
def index_select_kernel(
    inp, out, M, N, index, index_len, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
):
    pid_x = tl.program_id(axis=0)
    pid_y = tl.program_id(axis=1)
    num_prog_x = tl.num_programs(axis=0)
    num_prog_y = tl.num_programs(axis=1)

    # y-block grid-stride is the outer loop: cols is computed once, and the k loop body is
    # instruction-for-instruction identical to the unclamped version (common case has 1 y block per program, zero extra
    # cost).
    for y_block in range(pid_y, tl.cdiv(index_len, BLOCK_N), num_prog_y):
        cols_offsets = y_block * BLOCK_N + tl.arange(0, BLOCK_N)
        cols_mask = cols_offsets < index_len

        for k in range(0, tl.cdiv(M, num_prog_x * BLOCK_M)):
            row_block_id = k * num_prog_x + pid_x

            rows_offsets = row_block_id * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
            rows_mask = rows_offsets < M

            out_mask = rows_mask & cols_mask

            indices = tl.load(index + cols_offsets, mask=cols_mask, other=0)
            inp_off = rows_offsets * N + indices[None, :]
            out_off = rows_offsets * index_len + cols_offsets[None, :]

            selected = tl.load(inp + inp_off, mask=rows_mask, other=0.0)
            tl.store(out + out_off, selected, mask=out_mask)


@libentry()
@triton.jit
def index_select_contiguous_kernel(
    inp,  # contiguous, logical shape (outer, N, inner)
    out,  # contiguous, logical shape (outer, index_len, inner)
    index,
    N,
    inner,
    index_len,
    total_p,
    index_shift,
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
    GRID_X: tl.constexpr,
    OUTER_ONE: tl.constexpr,
    FAST: tl.constexpr,
    INDEX_POW2: tl.constexpr,
):
    # Do contiguous access directly in the input's original layout, replacing dim_compress's whole-tensor move:
    # for a fixed (o, j), the inner dimension is one contiguous segment, handled by a single contiguous load/store.
    # grid.x is fixed at GRID_X with a stride loop covering all (o, j) pairs; full expansion
    # (grid.x=total_p) measured 0.66~0.92x worse (too many CTAs, scheduling overhead),
    # so a fixed grid better matches the GCU compute unit count.
    #
    # One program handles BLOCK_J gathered rows at once when the row is short: a single-row program moves
    # only `inner` elements (512 B for inner == 256), so the gather was latency-bound on short transfers
    # and paid one index load per row. Grouping rows into a [BLOCK_J, BLOCK_I] tile multiplies the transfer
    # size per program and amortizes the index load. For a long row the tile only adds mask arithmetic on top
    # of an already DMA-sized transfer, so BLOCK_J == 1 keeps the original 1-D body verbatim (measured
    # 2026-11-22, end-to-end benchmark): grouping a 65536-element row cost 0.0166 -> 0.0621 ms, while
    #   (10000, 256) idx 1000 fp16: 0.0137 ms -> 0.0119 ms with BLOCK_J=8.
    pid_x = tl.program_id(0)
    pid_i = tl.program_id(1)
    num_prog_i = tl.num_programs(1)
    inner_blocks = tl.cdiv(inner, BLOCK_I)
    # i-block grid-stride is the outer loop: i_offs/i_mask are computed once per block, and the p loop body is
    # instruction-for-instruction identical to the unclamped version (common case has 1 i block per program, zero extra
    # cost).
    for bi in range(pid_i, inner_blocks, num_prog_i):
        i_offs = bi * BLOCK_I + tl.arange(0, BLOCK_I)
        i_mask = i_offs < inner
        if BLOCK_J == 1:
            if OUTER_ONE and BLOCK_I >= 1024 and BLOCK_I <= 4096:
                # Four rows in flight hide the per-row index-load + DMA start latency; kept to a
                # medium tile so the per-program working set stays register-resident.
                for p0 in range(pid_x * 4, total_p, GRID_X * 4):
                    p1 = p0 + 1
                    p2 = p0 + 2
                    p3 = p0 + 3
                    m1 = p1 < total_p
                    m2 = p2 < total_p
                    m3 = p3 < total_p
                    idx0 = tl.load(index + p0).to(tl.int32)
                    idx1 = tl.load(index + p1, mask=m1, other=0).to(tl.int32)
                    idx2 = tl.load(index + p2, mask=m2, other=0).to(tl.int32)
                    idx3 = tl.load(index + p3, mask=m3, other=0).to(tl.int32)
                    v0 = tl.load(inp + idx0 * inner + i_offs, mask=i_mask, other=0)
                    v1 = tl.load(inp + idx1 * inner + i_offs, mask=i_mask & m1, other=0)
                    v2 = tl.load(inp + idx2 * inner + i_offs, mask=i_mask & m2, other=0)
                    v3 = tl.load(inp + idx3 * inner + i_offs, mask=i_mask & m3, other=0)
                    tl.store(out + p0 * inner + i_offs, v0, mask=i_mask)
                    tl.store(out + p1 * inner + i_offs, v1, mask=i_mask & m1)
                    tl.store(out + p2 * inner + i_offs, v2, mask=i_mask & m2)
                    tl.store(out + p3 * inner + i_offs, v3, mask=i_mask & m3)
            else:
                for p in range(pid_x, total_p, GRID_X):
                    if OUTER_ONE:
                        # With dim == 0, outer is always 1 and p is j, so integer division / modulo is avoided
                        o = 0
                        j = p
                    else:
                        if INDEX_POW2:
                            o = p >> index_shift
                            j = p & (index_len - 1)
                        else:
                            o = p // index_len
                            j = p % index_len
                    idx = tl.load(index + j).to(tl.int32)
                    in_off = (o * N + idx) * inner + i_offs
                    out_off = p * inner + i_offs
                    val = tl.load(inp + in_off, mask=i_mask, other=0)
                    tl.store(out + out_off, val, mask=i_mask)
        else:
            if FAST:
                # Exact-divisible tile: the predicate masks only add a per-lane check on every load/store.
                for base_p in range(pid_x, total_p // BLOCK_J, GRID_X):
                    p = base_p * BLOCK_J + tl.arange(0, BLOCK_J)
                    if OUTER_ONE:
                        idx = tl.load(index + p).to(tl.int32)
                        in_off = idx[:, None] * inner + i_offs[None, :]
                    else:
                        if INDEX_POW2:
                            o = p >> index_shift
                            j = p & (index_len - 1)
                        else:
                            o = p // index_len
                            j = p % index_len
                        idx = tl.load(index + j).to(tl.int32)
                        in_off = (o * N + idx)[:, None] * inner + i_offs[None, :]
                    out_off = p[:, None] * inner + i_offs[None, :]
                    val = tl.load(inp + in_off)
                    tl.store(out + out_off, val)
            else:
                for base_p in range(pid_x, tl.cdiv(total_p, BLOCK_J), GRID_X):
                    p = base_p * BLOCK_J + tl.arange(0, BLOCK_J)
                    p_mask = p < total_p
                    if OUTER_ONE:
                        o = p * 0
                        j = p
                    else:
                        if INDEX_POW2:
                            o = p >> index_shift
                            j = p & (index_len - 1)
                        else:
                            o = p // index_len
                            j = p % index_len
                    idx = tl.load(index + j, mask=p_mask, other=0).to(tl.int32)
                    in_off = (o * N + idx)[:, None] * inner + i_offs[None, :]
                    out_off = p[:, None] * inner + i_offs[None, :]
                    tile_mask = p_mask[:, None] & i_mask[None, :]
                    val = tl.load(inp + in_off, mask=tile_mask, other=0)
                    tl.store(out + out_off, val, mask=tile_mask)


def make_contiguous_with_correct_stride(tensor):
    """Ensure the tensor has the correct stride after calling contiguous."""
    if tensor.numel() == 0:
        # For empty tensors, manually build a version with the correct stride
        new_tensor = tensor.flatten().view(tensor.shape)
        return new_tensor.contiguous()
    return tensor.contiguous()


def index_select(inp, dim, index):
    logger.debug("GEMS_ENFLAME_GCU400 INDEX_SELECT")
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    assert index.ndim <= 1, "Index should have dimension 1 or 0"
    # Do not write `assert (... for i in index)`: creating the generator already iterates index,
    # triggering Tensor.unbind, measured at 0.31ms per call (90%+ of end-to-end), and a generator is always
    # truthy, so the check is invalid anyway. The common implementation src/flag_gems/ops/index_select.py has
    # no such check either; index range is guaranteed by the caller.

    if index.ndim == 0:
        index = index.unsqueeze(0)
    # The kernels read the index with unit-stride offsets; materialise a strided view first.
    index = index.contiguous()
    dim = dim % inp.ndim
    inp_shape = list(inp.shape)
    index_len = index.numel()

    if index_len == 0 or (inp.numel() == 0 and inp_shape[dim] > 0):
        out_shape = list(inp_shape)
        out_shape[dim] = index_len
        return torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    N = inp_shape[dim]

    inner = 1
    for s in inp_shape[dim + 1 :]:
        inner *= s
    outer = inp.numel() // (N * inner)
    total_p = outer * index_len

    # When dim is not the last dimension and the contiguous block after dim is large enough, access the original layout
    # contiguously, avoiding dim_compress's permute().contiguous() whole-tensor copy and the output-side
    # permute().contiguous() copy (two O(numel) moves are the main bottleneck).
    if dim != inp.ndim - 1 and inner > 1 and index_len > 0:
        out_shape = list(inp_shape)
        out_shape[dim] = index_len
        out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
        if not inp.is_contiguous():
            inp = inp.contiguous()
        # One launch rule for the whole contiguous-gather family: BLOCK spans the largest contiguous run of a row
        # (capped at 65536 elements), grid.x is pinned at 48 and a stride loop covers the p axis. That keeps the CTA
        # count near the GCU400 compute-unit count while giving every CTA a DMA-sized contiguous chunk; the earlier
        # "small BLOCK + more CTAs" shape paid a per-CTA gather-index load and short
        # transfers on exactly the large-inner
        # cases (measured 2026-11-21, do_bench median, core shapes):
        #   (1024x65536, idx 102) fp16: B2048/gx96 181us -> B65536/nw8/gx48 15.5us (native 15.7us, 1.01x)
        #   (4096x4096,  idx 409) fp32: B1024        35.2us -> B4096/nw2/gx48  10.9us (native 10.2us, 0.93x)
        #   (4096x4096,  idx 409) fp16: B1024        34.3us -> B4096/nw2/gx48   8.9us (native  7.8us, 0.88x)
        # Small/medium inner keeps the previous shape (block == whole row, gx=48, 2 warps) and measures unchanged.
        block_i = min(triton.next_power_of_2(inner), 65536)
        # Group short rows: cap the [BLOCK_J, BLOCK_I] tile at 8192 elements and 1024 rows.
        if block_i <= 256 and total_p >= 32:
            cap_j = max(16, min(1024, 8192 // block_i))
            block_j = min(cap_j, max(16, triton.next_power_of_2(total_p // 16)))
        else:
            block_j = 1
        grid_x = min(triton.cdiv(total_p, block_j), MAX_GRID_DIM)
        grid_y = min(triton.cdiv(inner, block_i), GCU_MAX_GRID_Y)
        if block_j > 1:
            warps = 1
        elif block_i <= 4096:
            warps = 2
        elif block_i <= 32768:
            warps = 4
        else:
            warps = 2
        fast = block_j > 1 and inner == block_i and total_p % block_j == 0
        index_shift = index_len.bit_length() - 1
        index_pow2 = (index_len & (index_len - 1)) == 0
        index_select_contiguous_kernel[(grid_x, grid_y)](
            inp,
            out,
            index,
            N,
            inner,
            index_len,
            total_p,
            index_shift,
            block_i,
            block_j,
            grid_x,
            outer == 1,
            fast,
            index_pow2,
            num_warps=warps,
        )
        return out

    # with dim_compress (when dim == last this is an identity permute, no copy)
    inp = dim_compress(inp, dim)
    M = inp.numel() // N
    out_shape = list(inp.shape)
    out_shape[inp.ndim - 1] = index_len
    out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    grid = lambda meta: (
        min(triton.cdiv(M, meta["BLOCK_M"]), MAX_GRID_DIM),
        min(triton.cdiv(index_len, meta["BLOCK_N"]), GCU_MAX_GRID_Y),
    )
    index_select_kernel[grid](inp, out, M, N, index, index_len)
    if dim != out.ndim - 1:
        order = [i for i in range(out.ndim - 1)]
        order.insert(dim, out.ndim - 1)
        res = make_contiguous_with_correct_stride(out.permute(order))
        return res.reshape(res.shape)
    else:
        return out
