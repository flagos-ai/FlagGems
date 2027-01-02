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
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

try:
    import triton.experimental.tle as tle
except ImportError:
    tle = None


logger = logging.getLogger(__name__)


# NOTE: kunlunxin's original triu used the fixed-cluster `M//12` heuristic with
# an in-kernel N loop (slow on large shapes + per-shape first-compile spikes),
# and did NOT override triu_ at all (it fell to the generic slow path).
#
# On this XPU/triton, 2D tiled kernels (`offs_m * N + offs_n` indexing) are not
# proven contiguous by OffsetAnalysis and degrade to discrete access (~1-3 GB/s,
# e.g. a plain [1024,1024] tile copy took ~3ms). The winning primitive is the
# 1D-flat kernel: contiguous load/store with row/col recovered via div/mod. Both
# triu (out-of-place) and triu_ (in-place, in_ptr == out_ptr) are built on it.
# triu keeps col >= row + diag; the complement (col < row + diag) is zeroed.
#
# A pure masked scalar store (`tl.store(ptr, 0.0, mask=...)`) is MISCOMPILED here
# (it ignores the per-lane predicate and zeros the whole block), so we always use
# the load + `tl.where` + store form, which is verified correct.
#
# The flat kernel's cost is dominated by the per-element integer div/mod used to
# recover (row, col) from the flat offset (~112 GB/s, ~4x below pure bandwidth).
# For large N we instead launch one program PER ROW (grid = batch*M): `row` is
# recovered once per program via `pid % M` (one mod per program, not per element)
# and each row streams its N columns as contiguous blocks. Isolation on this XPU:
# [4096,4096] 0.72ms -> 0.52ms, [10000,65536] 27.8ms -> 15.2ms. But for small N
# the row grid is launch-bound (e.g. [100,65536,100] N=100 blows up to 391ms), so
# we gate on N and keep the flat kernel for small last dims.


@triton.jit
def _triu_flat_kernel(
    in_ptr,
    out_ptr,
    total,
    diag,
    MN,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    # Batched single-pass triu: keep where col >= row + diag, else write 0.
    # `% MN` folds the flat index into one matrix, so this works for any batch.
    # NEED_MASK is False only when total % BLOCK_SIZE == 0 (every block full),
    # which lets the load/store drop the always-true mask (slow masked-memory
    # path on this XPU).
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    matrix_offsets = offsets % MN
    rows = matrix_offsets // N
    cols = matrix_offsets - rows * N
    keep = cols >= rows + diag

    if NEED_MASK:
        mask = offsets < total
        x = tl.load(in_ptr + offsets, mask=mask, other=0.0)
        y = tl.where(keep, x, 0.0)
        tl.store(out_ptr + offsets, y, mask=mask)
    else:
        x = tl.load(in_ptr + offsets)
        y = tl.where(keep, x, 0.0)
        tl.store(out_ptr + offsets, y)


@triton.jit
def _triu_flat_2d_kernel(
    in_ptr,
    out_ptr,
    total,
    diag,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    # Single-matrix fast path: no `% MN`. Works out-of-place (in != out),
    # in-place (in == out), and over a contiguous top-row prefix of one matrix
    # (offsets stay within [0, M*N) so row = offset // N is exact).
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    rows = offsets // N
    cols = offsets - rows * N
    keep = cols >= rows + diag

    if NEED_MASK:
        mask = offsets < total
        x = tl.load(in_ptr + offsets, mask=mask, other=0.0)
        y = tl.where(keep, x, 0.0)
        tl.store(out_ptr + offsets, y, mask=mask)
    else:
        x = tl.load(in_ptr + offsets)
        y = tl.where(keep, x, 0.0)
        tl.store(out_ptr + offsets, y)


@triton.jit
def _triu_flat_bitshift_kernel(
    in_ptr,
    out_ptr,
    total,
    diag,
    N_LOG2: tl.constexpr,
    N_MASK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    # Single-matrix power-of-2-N fast path. N is a compile-time power of two, so
    # row/col recovery is a shift/mask instead of the integer div/mod that the
    # compiler lowers to a slow sequence here (measured: [4096,4096] fp32
    # 0.316ms div/mod -> 0.228ms shift/mask). Same semantics as
    # _triu_flat_2d_kernel: contiguous flat offsets, keep where col >= row+diag.
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    rows = offsets >> N_LOG2
    cols = offsets & N_MASK
    keep = cols >= rows + diag

    if NEED_MASK:
        mask = offsets < total
        x = tl.load(in_ptr + offsets, mask=mask, other=0.0)
        y = tl.where(keep, x, 0.0)
        tl.store(out_ptr + offsets, y, mask=mask)
    else:
        x = tl.load(in_ptr + offsets)
        y = tl.where(keep, x, 0.0)
        tl.store(out_ptr + offsets, y)


def _check_input(A):
    assert A.dim() >= 2, "Input tensor must have at least 2 dimensions"


@triton.jit
def _triu_flat_batched_kernel(
    in_ptr,
    out_ptr,
    diag,
    MN,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    CHUNK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    # 2D grid (batch, chunks-per-matrix) batch-wrapped variant. `local` always
    # stays inside one matrix, so row/col recovery is just the constexpr
    # divide/multiply; the runtime `% MN` of the 1D batched kernel is gone.
    # Used both for the full batched matrix and for the top band prefix.
    b = tl.program_id(0)
    c = tl.program_id(1)
    local = c * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    rows = local // N
    cols = local - rows * N
    keep = cols >= rows + diag
    base = b * MN
    if NEED_MASK:
        m = local < CHUNK
        x = tl.load(in_ptr + base + local, mask=m, other=0.0)
        tl.store(out_ptr + base + local, tl.where(keep, x, 0.0), mask=m)
    else:
        x = tl.load(in_ptr + base + local)
        tl.store(out_ptr + base + local, tl.where(keep, x, 0.0))


@triton.jit
def _triu_zero_batched_kernel(
    out_ptr,
    MN,
    band_off,
    BLOCK_SIZE: tl.constexpr,
    CHUNK: tl.constexpr,
):
    # Store-only zeroing of the entirely-below-diagonal region
    # [band_off, band_off + CHUNK) of every matrix (2D grid over batch x
    # chunks). No load, no select. NOTE: an UNMASKED 16-lane-wide (512-bit)
    # store-only kernel faults this XPU (KL3 status 718), so the masked form is
    # always used; the mask is a pure column-tail comparison (`local < CHUNK`),
    # which is the one mask shape this backend compiles correctly.
    b = tl.program_id(0)
    c = tl.program_id(1)
    local = c * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    base = b * MN + band_off
    m = local < CHUNK
    tl.store(out_ptr + base + local, 0.0, mask=m)


@triton.jit
def _triu_row_kernel(
    in_ptr,
    out_ptr,
    M,
    N,
    diag,
    BLOCK_N: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    # One program per row (grid = batch*M). `row = pid % M` is a single mod PER
    # PROGRAM, replacing the flat kernel's per-element div/mod. Each row streams
    # its N columns as contiguous BLOCK_N chunks (block DMA), keeping the entries
    # with col >= row + diag and zeroing the rest.
    # NEED_MASK is False only when N % BLOCK_N == 0 (every chunk full), dropping
    # the always-true mask from the load/store.
    pid = tl.program_id(0)
    row = pid % M
    base = pid * N
    for c0 in range(0, N, BLOCK_N):
        cols = c0 + tl.arange(0, BLOCK_N)
        keep = cols >= row + diag
        if NEED_MASK:
            m = cols < N
            x = tl.load(in_ptr + base + cols, mask=m, other=0.0)
            tl.store(out_ptr + base + cols, tl.where(keep, x, 0.0), mask=m)
        else:
            x = tl.load(in_ptr + base + cols)
            tl.store(out_ptr + base + cols, tl.where(keep, x, 0.0))


# Large flat tiles hide the div/where compute better than small ones on this XPU
# (measured: BLOCK 1024 -> 8192 roughly halves latency on [4096,4096]).
_BLOCK_SIZE = 8192

# Shift/mask kernels (power-of-2 N) peak at a larger tile: [4096,4096] fp32
# 0.2388ms (8192) -> 0.2278ms (16384) -> 0.2263ms (32768); 16384 is the sweet
# spot that stays clear of the 32768 buffer ceiling.
_BITSHIFT_BLOCK_SIZE = 16384

# Route to the per-row kernel when the last dim is at least this wide. Below it
# the flat kernel wins (row grid becomes launch-bound); at/above it the per-row
# kernel wins by dropping the per-element div/mod. [1024,1024] flat wins,
# [4096,4096] row wins, so the crossover sits between them.
_ROW_N_THRESHOLD = 2048


@triton.jit
def _triu_flat_batched_bitshift_kernel(
    in_ptr,
    out_ptr,
    diag,
    MN,
    N_LOG2: tl.constexpr,
    N_MASK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    CHUNK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    # Batched power-of-2-N variant of _triu_flat_bitshift_kernel: 2D grid over
    # (batch, chunks-per-matrix), `local` stays inside one matrix so row/col are
    # recovered with shift/mask only (no runtime `% MN`, no div/mod).
    b = tl.program_id(0)
    c = tl.program_id(1)
    local = c * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    rows = local >> N_LOG2
    cols = local & N_MASK
    keep = cols >= rows + diag
    base = b * MN
    if NEED_MASK:
        m = local < CHUNK
        x = tl.load(in_ptr + base + local, mask=m, other=0.0)
        tl.store(out_ptr + base + local, tl.where(keep, x, 0.0), mask=m)
    else:
        x = tl.load(in_ptr + base + local)
        tl.store(out_ptr + base + local, tl.where(keep, x, 0.0))


def _launch_flat_batched(inp, out, diagonal, batch, chunk_len, M, N):
    # 2D-grid batch-wrapped pass over `chunk_len` flat elements of every matrix
    # (full matrix or top band prefix). Needs batch >= 1; batch == 1 is the
    # single-matrix case. Power-of-2 N uses the shift/mask kernel (avoids the
    # slow div/mod lowering, ~40% faster on [64,512,512]).
    MN = M * N
    if N & (N - 1) == 0:  # N is a power of two
        n_log2 = N.bit_length() - 1
        n_mask = N - 1
        grid = (batch, triton.cdiv(chunk_len, _BITSHIFT_BLOCK_SIZE))
        need_mask = chunk_len % _BITSHIFT_BLOCK_SIZE != 0
        with torch_device_fn.device(inp.device):
            _triu_flat_batched_bitshift_kernel[grid](
                inp,
                out,
                diagonal,
                MN,
                n_log2,
                n_mask,
                _BITSHIFT_BLOCK_SIZE,
                chunk_len,
                need_mask,
                num_warps=8,
            )
        return
    grid = (batch, triton.cdiv(chunk_len, _BLOCK_SIZE))
    need_mask = chunk_len % _BLOCK_SIZE != 0
    with torch_device_fn.device(inp.device):
        _triu_flat_batched_kernel[grid](
            inp,
            out,
            diagonal,
            MN,
            N,
            _BLOCK_SIZE,
            chunk_len,
            need_mask,
            num_warps=8,
        )


def _launch_zero_batched(out, batch, band_off, chunk_len, M, N):
    # Store-only zeroing of region [band_off, band_off + chunk_len) of every
    # matrix (the entirely-below-diagonal part). Always-masked: an unmasked
    # 16-lane-wide store-only store faults this XPU (verified, status 718).
    MN = M * N
    grid = (batch, triton.cdiv(chunk_len, _BLOCK_SIZE))
    with torch_device_fn.device(out.device):
        _triu_zero_batched_kernel[grid](
            out, MN, band_off, _BLOCK_SIZE, chunk_len, num_warps=8
        )


def _launch_flat(input_c, out, diagonal, total=None):
    M, N = input_c.shape[-2:]
    MN = M * N
    if total is None:
        total = input_c.numel()
    if N >= _ROW_N_THRESHOLD and N & (N - 1) != 0:
        # Large non-power-of-2 N: one program per row (avoids the per-element
        # div/mod). Power-of-2 N is faster through the shift/mask flat kernel
        # below, so the per-row kernel is only kept for NPOT last dims.
        # `total` may be a top-row prefix (band_hi * N) -> that many rows;
        # row = pid % M.
        num_rows = total // N
        block_n = min(triton.next_power_of_2(N), _BLOCK_SIZE)
        need_mask = N % block_n != 0
        with torch_device_fn.device(input_c.device):
            _triu_row_kernel[(num_rows,)](
                input_c, out, M, N, diagonal, block_n, need_mask, num_warps=8
            )
        return
    if total > MN:
        # Batched: 2D grid over (batch, chunks-per-matrix) drops the runtime
        # `% MN` of the 1D batched path; power-of-2 N further uses shift/mask.
        batch = total // MN
        _launch_flat_batched(input_c, out, diagonal, batch, MN, M, N)
        return
    if N & (N - 1) == 0:
        # Single matrix (or a top-row prefix of one), power-of-2 N: row/col via
        # shift/mask avoids the slow div/mod lowering.
        n_log2 = N.bit_length() - 1
        n_mask = N - 1
        grid = (triton.cdiv(total, _BITSHIFT_BLOCK_SIZE),)
        need_mask = total % _BITSHIFT_BLOCK_SIZE != 0
        with torch_device_fn.device(input_c.device):
            _triu_flat_bitshift_kernel[grid](
                input_c,
                out,
                total,
                diagonal,
                n_log2,
                n_mask,
                _BITSHIFT_BLOCK_SIZE,
                need_mask,
                num_warps=8,
            )
        return
    grid = (triton.cdiv(total, _BLOCK_SIZE),)
    need_mask = total % _BLOCK_SIZE != 0
    with torch_device_fn.device(input_c.device):
        _triu_flat_2d_kernel[grid](
            input_c,
            out,
            total,
            diagonal,
            N,
            _BLOCK_SIZE,
            need_mask,
            num_warps=8,
        )


def _band_bounds(M, N, diagonal):
    # Number of top rows that still contain kept elements for the given
    # diagonal. Rows [band_hi, M) are entirely below the diagonal (all zeros).
    return min(M, max(0, N - diagonal))


@triton.jit
def _triu_zero_prefix(
    Out,
    batch,
    ncols,
    stride,
    diag,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    DTYPE: tl.constexpr,
):
    # A row has the same discarded prefix in every matrix. Group batches
    # into one strided DMA without reading any input or touching kept values.
    row = tl.program_id(0)
    b0 = tl.program_id(1) * ROWS
    width = tl.minimum(row + diag, ncols)
    if width > 0:
        b = b0 + tl.arange(0, ROWS)
        c = tl.arange(0, COLS)
        dst = Out + b[:, None] * stride + row * ncols + c[None, :]
        values = tl.zeros([ROWS, COLS], DTYPE)
        tle.dsa.copy(values, dst, sizes=[tl.minimum(batch - b0, ROWS), width])


def _zero_prefix_dma(A, diagonal, M, N):
    batch = A.numel() // (M * N)
    dtype = tl.float32 if A.element_size() == 4 else tl.float16
    # Reinterpret BF16 without converting it. All-zero bits represent +0.
    out = A.view(torch.float16) if A.dtype == torch.bfloat16 else A
    cols = triton.next_power_of_2(N)
    rows = min(32, triton.next_power_of_2(batch), 32768 // (cols * A.element_size()))
    with torch_device_fn.device(A.device):
        _triu_zero_prefix[(M, triton.cdiv(batch, rows))](
            out,
            batch,
            N,
            M * N,
            diagonal,
            rows,
            cols,
            dtype,
            is_sdnn=True,
            num_stages=2,
        )


def _launch_triu_inplace_contiguous(A, diagonal):
    M, N = A.shape[-2:]
    if diagonal >= N:  # zero everything
        A.zero_()
        return
    # For a small single matrix there is too little work per DMA row.
    if (
        A.numel() == M * N
        and A.numel() <= (1 << 21)
        and _can_use_triu_mask(A, M, N)
    ):
        _triu_masked(A, A, diagonal, M, N)
        return
    if (
        tle is not None
        and hasattr(tle, "dsa")
        and 0 < A.numel() < 2**31
        and 32 <= N <= 8192
        and A.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        _zero_prefix_dma(A, diagonal, M, N)
        return
    # Rows [band_hi, M) are entirely below the diagonal. When that slice is
    # contiguous (2D / batch == 1) we memset it in bulk (vendor bandwidth) and
    # run the flat kernel only over the contiguous band prefix [0, band_hi*N).
    # For batched inputs the slice is strided; a strided zero_()/fill_() is
    # correct on this XPU (verified), so the same band split applies via the
    # 2D-grid zero + band kernels, provided both regions are wide enough to
    # fill whole blocks (otherwise a single flat pass wins).
    band_hi = _band_bounds(M, N, diagonal)
    if band_hi < M:
        below = A[..., band_hi:, :]
        if below.is_contiguous():
            below.zero_()
            if band_hi > 0:
                _launch_flat(A, A, diagonal, total=band_hi * N)
            return
        if band_hi * N >= _BLOCK_SIZE and (M - band_hi) * N >= _BLOCK_SIZE:
            batch = A.numel() // (M * N)
            _launch_zero_batched(A, batch, band_hi * N, (M - band_hi) * N, M, N)
            if band_hi > 0:
                _launch_flat_batched(A, A, diagonal, batch, band_hi * N, M, N)
            return
    _launch_flat(A, A, diagonal)


@triton.jit
def _triu_make_mask(Mask, diag, N: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = idx // N
    col = idx - row * N
    tl.store(Mask + idx, tl.where(col >= row + diag, -1, 0))


@lru_cache(maxsize=1)
def _triu_mask(m, n, diagonal, dtype, device, stream):
    # Only the triangular geometry is cached, never input-dependent data.
    # Include the stream to keep mask construction ordered before use.
    mask = torch.empty(m * n, dtype=dtype, device=device)
    block = min(m * n, 16384)
    _triu_make_mask[(m * n // block,)](mask, diagonal, n, block)
    return mask


@triton.jit
def _triu_apply_mask(X, Out, Mask, stride, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offsets = tl.program_id(1) * stride + idx
    x = tl.load(X + offsets)
    bits = tl.load(Mask + idx)
    tl.store(Out + offsets, x & bits)


def _can_use_triu_mask(A, M, N):
    # Whole power-of-two matrices permit unmasked aligned accesses.
    # Limit the cached geometry to 64 MiB, independent of batch size.
    size = M * N
    return (
        0 < A.numel() < 2**31
        and 1024 <= size <= (1 << 24)
        and size & (size - 1) == 0
        and N % 2 == 0
        and A.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and A.storage_offset() % 2 == 0
        and A.numel() // size <= 65535
    )


def _triu_masked(A, out, diagonal, M, N):
    # Bitwise selection preserves NaN/inf and signed zeros in the upper
    # triangle, and writes literal +0 in the discarded region. For 16-bit
    # inputs each int32 holds two adjacent values and their independent masks.
    dtype = torch.int16 if A.element_size() == 2 else torch.int32
    stride = M * N * A.element_size() // 4
    batch = A.numel() // (M * N)
    block = min(stride, 65536)
    with torch_device_fn.device(A.device):
        stream = torch_device_fn.current_stream().cuda_stream
        mask = _triu_mask(M, N, diagonal, dtype, A.device, stream)
        _triu_apply_mask[(stride // block, batch)](
            A.reshape(-1).view(torch.int32),
            out.reshape(-1).view(torch.int32),
            mask.view(torch.int32),
            stride,
            block,
            num_warps=16,
            buffer_size_limit=4096,
        )


def triu(A, diagonal=0):
    logger.debug("GEMS_KUNLUNXIN TRIU")
    _check_input(A)
    A = A.contiguous()
    out = torch.empty_like(A)
    M, N = A.shape[-2:]
    if not A.numel() or diagonal <= 1 - M:  # keep everything
        out.copy_(A)
        return out
    if diagonal >= N:  # zero everything
        out.zero_()
        return out
    if _can_use_triu_mask(A, M, N):
        _triu_masked(A, out, diagonal, M, N)
        return out
    # Symmetric band trick to triu_: rows [band_hi, M) are entirely below the
    # diagonal (all-zero output). When that output slice is contiguous
    # (2D / batch == 1) bulk-memset it and run the flat kernel only over the
    # top band prefix [0, band_hi*N) instead of the whole matrix. For batched
    # inputs the slice is strided; a strided zero_()/fill_() is correct on this
    # XPU (verified), so the same split is applied with the 2D-grid zero/band
    # kernels, provided both regions fill whole blocks (otherwise the single
    # flat pass wins). Only worth it for large matrices: on tiny inputs the
    # extra zero_ launch outweighs the saved band work.
    band_hi = _band_bounds(M, N, diagonal)
    if band_hi < M and A.numel() >= (1 << 20):
        below = out[..., band_hi:, :]
        if below.is_contiguous():
            below.zero_()
            if band_hi > 0:
                _launch_flat(A, out, diagonal, total=band_hi * N)
            return out
        if band_hi * N >= _BLOCK_SIZE and (M - band_hi) * N >= _BLOCK_SIZE:
            batch = A.numel() // (M * N)
            _launch_zero_batched(out, batch, band_hi * N, (M - band_hi) * N, M, N)
            if band_hi > 0:
                _launch_flat_batched(A, out, diagonal, batch, band_hi * N, M, N)
            return out
    _launch_flat(A, out, diagonal)
    return out


def triu_(A, diagonal=0):
    logger.debug("GEMS_KUNLUNXIN TRIU_")
    _check_input(A)
    M, N = A.shape[-2:]
    if not A.numel() or diagonal <= 1 - M:  # keep everything, nothing to zero
        return A
    if A.is_contiguous():
        _launch_triu_inplace_contiguous(A, diagonal)
        return A
    # Non-contiguous: operate on a contiguous copy, then write back with copy_
    # to preserve the original data_ptr and stride (true in-place semantics).
    A_c = A.contiguous()
    _launch_triu_inplace_contiguous(A_c, diagonal)
    A.copy_(A_c)
    return A
