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

from flag_gems import runtime
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@libentry()
@triton.heuristics(runtime.get_heuristic_config("index_select"))
@triton.jit
def index_select_kernel(
    inp,
    out,
    M: tl.constexpr,
    N: tl.constexpr,
    index,
    index_len: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_x = ext.program_id(axis=0)
    pid_y = ext.program_id(axis=1)
    rows_offsets = pid_x * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    rows_mask = rows_offsets < M
    cols_offsets = pid_y * BLOCK_N + tl.arange(0, BLOCK_N)

    out_mask = rows_mask and (cols_offsets < index_len)

    indices = tl.load(index + cols_offsets, mask=(cols_offsets < index_len), other=0)
    inp_off = rows_offsets * N + indices[None, :]
    out_off = rows_offsets * index_len + cols_offsets[None, :]

    selected = tl.load(inp + inp_off, mask=rows_mask, other=0.0)
    tl.store(out + out_off, selected, mask=out_mask)


# The copied slice is a contiguous `INNER`-element run with a scalar base. On
# this backend the SDNN pipeline (is_sdnn=True, num_stages=2..4) lowers that run
# to a pipelined block copy; without it the same copy is ~4x slower and every
# scalar index load adds a long stall. One program owns KR consecutive output
# slices (and one BLOCK-wide chunk of them when `inner` exceeds the max block);
# the KR loop is fully unrolled so the SDNN pipeline can overlap the per-slice
# copies.
@triton.jit
def index_select_slice_1d_kernel(
    inp,
    out,
    index,
    NSL,
    INNER: tl.constexpr,
    KR: tl.constexpr,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    cid = tl.program_id(axis=1)
    cols = cid * BLOCK + tl.arange(0, BLOCK)
    for k in tl.static_range(0, KR):
        row = pid * KR + k
        if row < NSL:
            idx = tl.load(index + row).to(tl.int32)
            src = inp + idx * INNER
            dst = out + row * INNER
            if NEED_MASK:
                mask = cols < INNER
                vals = tl.load(src + cols, mask=mask, other=0)
                tl.store(dst + cols, vals, mask=mask)
            else:
                vals = tl.load(src + cols)
                tl.store(dst + cols, vals)


@triton.jit
def index_select_slice_nd_kernel(
    inp,
    out,
    index,
    NSL,
    D,
    INNER: tl.constexpr,
    IDXL,
    KR: tl.constexpr,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    cid = tl.program_id(axis=1)
    cols = cid * BLOCK + tl.arange(0, BLOCK)
    for k in tl.static_range(0, KR):
        row = pid * KR + k
        if row < NSL:
            outer = row // IDXL
            j = row % IDXL
            idx = tl.load(index + j).to(tl.int32)
            src = inp + (outer * D + idx) * INNER
            dst = out + row * INNER
            if NEED_MASK:
                mask = cols < INNER
                vals = tl.load(src + cols, mask=mask, other=0)
                tl.store(dst + cols, vals, mask=mask)
            else:
                vals = tl.load(src + cols)
                tl.store(dst + cols, vals)


@libentry()
@triton.jit
def index_select_slice_kernel(
    inp,
    out,
    index,
    D,
    INNER,
    IDXL,
    BLOCK_I: tl.constexpr,
):
    # Shared fallback for slice layouts the SDNN fast path does not cover
    # (non-float dtypes or very large slice counts).
    pid = ext.program_id(axis=0)
    o = pid // IDXL
    j = pid % IDXL
    idx = tl.load(index + j)
    inp += o * D * INNER + idx * INNER
    out += pid * INNER
    for c in range(0, INNER, BLOCK_I):
        cols = c + tl.arange(0, BLOCK_I)
        mask = cols < INNER
        vals = tl.load(inp + cols, mask=mask, other=0)
        tl.store(out + cols, vals, mask=mask)


_SDNN_DTYPES = (torch.float16, torch.float32, torch.bfloat16)
_MAX_SLICE_BLOCK = 65536
_MAX_SLICE_PROGRAMS = 1 << 20


def _slice_launch_config(inner):
    # (slices per program, num_stages, num_warps), tuned on P800.
    if inner >= 16384:
        return 1, 4, 8
    if inner >= 8192:
        return 2, 2, 8
    if inner >= 2048:
        return 4, 2, 8
    if inner >= 128:
        return 2, 2, 8
    return 1, 3, 8


def index_select(inp, dim, index):
    logger.debug("GEMS_KUNLUNXIN INDEX_SELECT")
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    assert index.ndim <= 1, "Index should have dimension 1 or 0"

    if index.ndim == 0:
        index = index.unsqueeze(0)
    dim = dim % inp.ndim
    index_len = index.numel()
    inp_shape = list(inp.shape)

    # No kernel launch for empty output / zero-sized input slices.
    if index_len == 0 or (inp.numel() == 0 and inp_shape[dim] > 0):
        out_shape = inp_shape[:dim] + [index_len] + inp_shape[dim + 1 :]
        return torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    inp = inp.contiguous()
    index = index.contiguous()
    shape = list(inp.shape)
    inner = math.prod(shape[dim + 1 :])
    out_shape = shape[:dim] + [index_len] + shape[dim + 1 :]
    out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)

    if inner > 1:
        # Indexed dim is not the innermost -> every output slice is one
        # contiguous `inner`-element run copied from a selected input slice.
        outer = math.prod(shape[:dim])
        dim_size = shape[dim]
        n_slices = outer * index_len
        # The pipelined kernels use signed 32-bit element offsets.
        if (
            n_slices <= _MAX_SLICE_PROGRAMS
            and 0 < inp.numel() < (1 << 31)
            and out.numel() < (1 << 31)
            and inp.dtype in _SDNN_DTYPES
        ):
            block = min(triton.next_power_of_2(inner), _MAX_SLICE_BLOCK)
            need_mask = (inner % block) != 0
            kr, num_stages, num_warps = _slice_launch_config(inner)
            grid = (triton.cdiv(n_slices, kr), triton.cdiv(inner, block))
            if outer == 1:
                index_select_slice_1d_kernel[grid](
                    inp,
                    out,
                    index,
                    n_slices,
                    INNER=inner,
                    KR=kr,
                    BLOCK=block,
                    NEED_MASK=need_mask,
                    is_sdnn=True,
                    num_stages=num_stages,
                    num_warps=num_warps,
                )
            else:
                index_select_slice_nd_kernel[grid](
                    inp,
                    out,
                    index,
                    n_slices,
                    dim_size,
                    INNER=inner,
                    IDXL=index_len,
                    KR=kr,
                    BLOCK=block,
                    NEED_MASK=need_mask,
                    is_sdnn=True,
                    num_stages=num_stages,
                    num_warps=num_warps,
                )
            return out

        block_i = min(triton.next_power_of_2(inner), 8192)
        grid = (n_slices,)
        index_select_slice_kernel[grid](
            inp,
            out,
            index,
            dim_size,
            inner,
            index_len,
            BLOCK_I=block_i,
            num_warps=8,
            buffer_size_limit=4096,
        )
        return out

    # Fallback: indexed dim is the innermost (inner == 1) -> genuine gather.
    inp = dim_compress(inp, dim)
    N = shape[dim]
    M = inp.numel() // N
    grid = lambda meta: (
        triton.cdiv(M, meta["BLOCK_M"]),
        triton.cdiv(index_len, meta["BLOCK_N"]),
    )
    index_select_kernel[grid](inp, out, M, N, index, index_len)
    return out
