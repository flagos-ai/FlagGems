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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)

# XPU codegen hints / caps (harness docs: tl.sum is exact for tiles <= 8192 and
# for 32768 lanes with buffer_size_limit=2048; 16384/65536 miscompile).
# Masked lanes use clamped offsets plus an ok-multiplier because masked `other`
# values are not trusted on this backend.
TILE_CAP = 8192
BIG_TILE = 32768
BIG_TILE_BSL = 2048
ROWS_BSL = 2048
MAX_GRID = 32768
REDUCE_BLOCK_CAP = 2048

# Nonzero modes shared by the flat and row kernels.
#   0: element, plain `!= 0`
#   1: element viewed as int16, float sign bit masked
#   2: element viewed as int32, float sign bit masked
#   3: element viewed as int64, float sign bit masked
#   4: int32 word, plain `!= 0`
#   5: int32 word, float32 sign bit masked
#   6: int16 pair packed in an int32 word, plain
#   7: int16 pair packed in an int32 word, float16/bfloat16 sign bit masked
#   8: four 8-bit elements packed in an int32 word
MODE_ELEM = 0
MODE_ELEM_I16F = 1
MODE_ELEM_I32F = 2
MODE_ELEM_I64F = 3
MODE_WORD_I32 = 4
MODE_WORD_F32 = 5
MODE_PAIR_I16 = 6
MODE_PAIR_F16 = 7
MODE_WORD_4B = 8


@triton.jit
def _count_logical(w, MODE: tl.constexpr):
    if MODE == 0:
        return (w != 0).to(tl.int32)
    elif MODE == 1:
        return ((w & 0x7FFF) != 0).to(tl.int32)
    elif MODE == 2:
        return ((w << 1) != 0).to(tl.int32)
    elif MODE == 3:
        return ((w << 1) != 0).to(tl.int32)
    elif MODE == 4:
        return (w != 0).to(tl.int32)
    elif MODE == 5:
        return ((w << 1) != 0).to(tl.int32)
    elif MODE == 6:
        lo = w & 0xFFFF
        hi = (w >> 16) & 0xFFFF
        return (lo != 0).to(tl.int32) + (hi != 0).to(tl.int32)
    elif MODE == 7:
        lo = w & 0x7FFF
        hi = (w >> 16) & 0x7FFF
        return (lo != 0).to(tl.int32) + (hi != 0).to(tl.int32)
    else:  # MODE_WORD_4B
        b0 = w & 0xFF
        b1 = (w >> 8) & 0xFF
        b2 = (w >> 16) & 0xFF
        b3 = (w >> 24) & 0xFF
        return (
            (b0 != 0).to(tl.int32)
            + (b1 != 0).to(tl.int32)
            + (b2 != 0).to(tl.int32)
            + (b3 != 0).to(tl.int32)
        )


@libentry()
@triton.jit
def count_nonzero_kernel_flat(
    inp,
    partial,
    N,
    OFF,
    TILE: tl.constexpr,
    MODE: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    # One TILE-chunk per program. TILE == BIG_TILE requires
    # buffer_size_limit=2048 (the caller passes it); TILE <= TILE_CAP does not.
    pid = ext.program_id(0)
    cols = OFF + pid * TILE + tl.arange(0, TILE)
    if NEED_MASK:
        cclamp = tl.minimum(cols, OFF + N - 1)
        ok = (cols < OFF + N).to(tl.int32)
        w = tl.load(inp + cclamp)
    else:
        w = tl.load(inp + cols)
        ok = 1
    cnt = _count_logical(w, MODE)
    s = tl.sum(cnt * ok, axis=0).to(tl.int64)
    tl.store(partial + pid, s)


@libentry()
@triton.jit
def count_nonzero_reduce_partial(partial, out, N, BLOCK: tl.constexpr):
    # BLOCK <= REDUCE_BLOCK_CAP; loops over any partial length with clamped
    # offsets and an ok-multiplier (no masked load, no tl.where in reduction).
    idx = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.int64)
    for off in range(0, N, BLOCK):
        i = off + idx
        c = tl.minimum(i, N - 1)
        v = tl.load(partial + c)
        ok = (i < N).to(tl.int64)
        acc += v * ok
    tl.store(out, tl.sum(acc, axis=0))


@libentry()
@triton.jit
def count_nonzero_kernel_rows(
    inp,
    out,
    M,
    N,
    BM: tl.constexpr,
    BN: tl.constexpr,
    MODE: tl.constexpr,
    NEED_MASK_M: tl.constexpr,
    NEED_MASK_N: tl.constexpr,
):
    pid = ext.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    if NEED_MASK_M:
        rclamp = tl.minimum(rows, M - 1)
    else:
        rclamp = rows
    acc = tl.zeros([BM, BN], dtype=tl.int32)
    for off in range(0, N, BN):
        cols = off + tl.arange(0, BN)
        if NEED_MASK_N:
            cclamp = tl.minimum(cols, N - 1)
            ok = (cols < N).to(tl.int32)[None, :]
            w = tl.load(inp + rclamp[:, None] * N + cclamp[None, :])
        else:
            w = tl.load(inp + rclamp[:, None] * N + cols[None, :])
            ok = 1
        acc += _count_logical(w, MODE) * ok
    s = tl.sum(acc, axis=1).to(tl.int64)
    if NEED_MASK_M:
        tl.store(out + rows, s, mask=rows < M)
    else:
        tl.store(out + rows, s)


def _word_parts(x):
    """Return (elements_per_word, is_float) for an int32-word view, or (0, 0)."""
    es = x.element_size()
    if es not in (1, 2, 4) or (x.numel() * es) % 4 != 0 or x.data_ptr() % 4:
        return 0, 0
    return 4 // es, int(x.dtype.is_floating_point)


def _element_view(x):
    """Return (data, mode) for element-wise counting on a contiguous tensor."""
    if x.is_floating_point():
        es = x.element_size()
        if es == 2:
            return x.view(torch.int16), MODE_ELEM_I16F
        if es == 4:
            return x.view(torch.int32), MODE_ELEM_I32F
        if es == 8:
            return x.view(torch.int64), MODE_ELEM_I64F
        return x, MODE_ELEM
    if x.dtype == torch.bool:
        return x.view(torch.uint8), MODE_ELEM
    return x, MODE_ELEM


def _flat_plan(n):
    """Return (tile, n_main, rem, tail_tile, tail_grid) for the flat path."""
    if n <= TILE_CAP:
        tile = triton.next_power_of_2(n)
        return tile, n, 0, 1, 0
    tile = BIG_TILE if n >= 8 * BIG_TILE else TILE_CAP
    main_tiles = n // tile
    n_main = main_tiles * tile
    rem = n - n_main
    if rem == 0:
        return tile, n_main, 0, 1, 0
    if rem <= TILE_CAP:
        return tile, n_main, rem, triton.next_power_of_2(rem), 1
    return tile, n_main, rem, TILE_CAP, triton.cdiv(rem, TILE_CAP)


def _count_flat(data, n, mode):
    """dim=None: one TILE-chunk per program + a reduce over the partials."""
    tile, n_main, rem, tail_tile, tail_grid = _flat_plan(n)
    need_mask_main = n <= TILE_CAP and n != tile
    grid_main = 1 if n <= TILE_CAP else n_main // tile
    partial = torch.empty(grid_main + tail_grid, dtype=torch.int64, device=data.device)
    out = torch.empty((), dtype=torch.int64, device=data.device)
    bsl = {"buffer_size_limit": BIG_TILE_BSL} if tile >= BIG_TILE else {}
    with torch_device_fn.device(data.device):
        if n <= TILE_CAP:
            count_nonzero_kernel_flat[(1,)](
                data,
                partial,
                n,
                0,
                TILE=tile,
                MODE=mode,
                NEED_MASK=need_mask_main,
                **bsl,
            )
        else:
            for start in range(0, grid_main, MAX_GRID):
                cnt = min(MAX_GRID, grid_main - start)
                count_nonzero_kernel_flat[(cnt,)](
                    data,
                    partial[start : start + cnt],
                    cnt * tile,
                    start * tile,
                    TILE=tile,
                    MODE=mode,
                    NEED_MASK=False,
                    **bsl,
                )
        if tail_grid:
            count_nonzero_kernel_flat[(tail_grid,)](
                data,
                partial[grid_main:],
                rem,
                n_main,
                TILE=tail_tile,
                MODE=mode,
                NEED_MASK=True,
            )
        total = partial.numel()
        block = min(REDUCE_BLOCK_CAP, triton.next_power_of_2(total))
        count_nonzero_reduce_partial[(1,)](partial, out, total, BLOCK=block)
    return out


def _row_plan(M, N):
    """Pick (BM, BN) for the per-row kernel (power-of-two tiles)."""
    if N <= 256:
        BN = min(triton.next_power_of_2(N), 256)
        BM = TILE_CAP // BN
    else:
        if N <= 1024:
            BN = 256 if N <= 512 else 512
        elif N < 8192:
            BN = 512
        else:
            BN = 1024
        BM = 64 if BN <= 512 else 32
    BM = min(BM, triton.next_power_of_2(M))
    if BM > M:
        BM = 1 << (int(M).bit_length() - 1)
    return max(1, BM), BN


def _count_rows(data, out, M, N, mode):
    BM, BN = _row_plan(M, N)
    grid = (triton.cdiv(M, BM),)
    with torch_device_fn.device(data.device):
        count_nonzero_kernel_rows[grid](
            data,
            out,
            M,
            N,
            BM=BM,
            BN=BN,
            MODE=mode,
            NEED_MASK_M=M % BM != 0,
            NEED_MASK_N=N % BN != 0,
            buffer_size_limit=ROWS_BSL,
        )
    return out


def count_nonzero(x, dim=None):
    logger.debug("GEMS_KUNLUNXIN COUNT_NONZERO")

    if x.is_sparse:
        x = x.to_dense()

    if dim is not None and x.ndim == 0:
        assert dim in (-1, 0), "Invalid dim"
        dim = None

    if dim is not None:
        shape = x.shape
        assert dim >= -x.ndim and dim < x.ndim, "Invalid dim"
        if dim < 0:
            dim += x.ndim
        out_shape = list(shape)
        del out_shape[dim]
        N = shape[dim]
        if x.numel() == 0:
            return torch.zeros(out_shape, dtype=torch.int64, device=x.device)
        out = torch.empty(out_shape, dtype=torch.int64, device=x.device)
        if dim == x.ndim - 1:
            xf = x if x.is_contiguous() else x.contiguous()
        elif x.ndim == 2 and dim == 0:
            # transpose (view) + native strided copy, then count rows.
            xt = x.transpose(0, 1)
            xf = torch.empty((x.shape[1], x.shape[0]), dtype=x.dtype, device=x.device)
            torch.ops.aten._copy_from(xt, xf, False)
            N = x.shape[0]
        else:
            xf = dim_compress(x, dim).reshape(-1, N)
        M = xf.numel() // N
        if M == 0 or N == 0:
            return torch.empty(out_shape, dtype=torch.int64, device=x.device)
        epw, efz = _word_parts(xf)
        if epw and N % epw == 0:
            data = xf.reshape(-1).view(torch.uint8).view(torch.int32)
            n = N // epw
            if epw == 1:
                mode = MODE_WORD_F32 if efz else MODE_WORD_I32
            elif epw == 2:
                mode = MODE_PAIR_F16 if efz else MODE_PAIR_I16
            else:
                mode = MODE_WORD_4B
        else:
            data, mode = _element_view(xf)
            n = N
        return _count_rows(data, out, M, n, mode)
    else:
        xc = x.contiguous().reshape(-1)
        numel = xc.numel()
        if numel == 0:
            return torch.zeros((), dtype=torch.int64, device=x.device)
        epw, efz = _word_parts(xc)
        if epw:
            data = xc.reshape(-1).view(torch.uint8).view(torch.int32)
            n = numel // epw
            if epw == 1:
                mode = MODE_WORD_F32 if efz else MODE_WORD_I32
            elif epw == 2:
                mode = MODE_PAIR_F16 if efz else MODE_PAIR_I16
            else:
                mode = MODE_WORD_4B
        else:
            data, mode = _element_view(xc)
            n = numel
        return _count_flat(data, n, mode)
