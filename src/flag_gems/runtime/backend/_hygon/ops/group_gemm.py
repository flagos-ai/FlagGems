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

from flag_gems.ops.group_gemm import group_mm as _generic_group_mm
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ._mm_epilogue import transpose_batch

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _group_tile_ends(
    OFFSETS, ENDS, GROUPS: tl.constexpr, PAD: tl.constexpr, BLOCK_M: tl.constexpr
):
    group = tl.arange(0, PAD)
    begin = tl.load(OFFSETS + group - 1, (group > 0) & (group < GROUPS), other=0)
    end = tl.load(OFFSETS + group, group < GROUPS, other=0)
    tiles = tl.where(group < GROUPS, tl.cdiv(tl.maximum(end - begin, 0), BLOCK_M), 0)
    tl.store(ENDS + group, tl.cumsum(tiles, axis=0), group < GROUPS)


@libentry()
@triton.jit
def _grouped_mm_tiles(
    A,
    B,
    C,
    OFFSETS,
    ENDS,
    RM_TILES,
    N: tl.constexpr,
    K: tl.constexpr,
    AM,
    AK,
    BG,
    BK,
    BN,
    GROUPS: tl.constexpr,
    PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    linear = tl.program_id(0)
    ntiles: tl.constexpr = (N + BLOCK_N - 1) // BLOCK_N
    # Arrange adjacent workgroups over a short strip of rows so they can
    # reuse the same tile of the group's weights in L2.
    strip = linear // (4 * ntiles)
    height = tl.minimum(RM_TILES - 4 * strip, 4)
    within = linear % (4 * ntiles)
    mtile = strip * 4 + within % height
    ntile = within // height
    g = tl.arange(0, PAD)
    ends = tl.load(ENDS + g, g < GROUPS, other=2147483647)
    group = tl.sum((mtile >= ends).to(tl.int32), 0)
    if group < GROUPS:
        r0 = tl.load(OFFSETS + group - 1, group != 0, other=0)
        r1 = tl.load(OFFSETS + group)
        t0 = tl.load(ENDS + group - 1, group != 0, other=0)
        rows = (r0 + (mtile - t0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        cols = ntile * BLOCK_N + tl.arange(0, BLOCK_N)
        kk = tl.arange(0, BLOCK_K)
        pa = A + rows[:, None] * AM + kk[None, :] * AK
        pb = B + group.to(tl.int64) * BG + kk[:, None] * BK + cols[None, :] * BN
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(tl.cdiv(K, BLOCK_K)):
            k_valid = k0 * BLOCK_K + kk < K
            a = tl.load(pa, (rows[:, None] < r1) & k_valid[None, :], other=0)
            b = tl.load(pb, k_valid[:, None] & (cols[None, :] < N), other=0)
            acc = tl.dot(a, b, acc=acc)
            pa += BLOCK_K * AK
            pb += BLOCK_K * BK
        tl.store(
            C + rows[:, None] * N + cols[None, :],
            acc,
            (rows[:, None] < r1) & (cols[None, :] < N),
        )


def _launch_grouped_mm(A, B, offs, schedule):
    m, k = A.shape
    groups, _, n = B.shape
    bm, bn, bk, warps, stages = schedule
    out = torch.empty((m, n), dtype=A.dtype, device=A.device)
    if out.numel() == 0:
        return out
    ends = torch.empty((groups,), dtype=torch.int32, device=A.device)
    pad = triton.next_power_of_2(groups)
    tiles_m = triton.cdiv(m, bm) + groups - 1
    with torch_device_fn.device(A.device):
        _group_tile_ends[(1,)](offs, ends, groups, pad, bm, num_warps=1)
        _grouped_mm_tiles[(tiles_m * triton.cdiv(n, bn),)](
            A,
            B,
            out,
            offs,
            ends,
            tiles_m,
            n,
            k,
            *A.stride(),
            *B.stride(),
            GROUPS=groups,
            PAD=pad,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            num_warps=warps,
            num_stages=stages,
        )
    return out


@libentry()
@triton.jit
def _group_tile_map(
    OFFSETS,
    TABLE,
    G: tl.constexpr,
    PAD: tl.constexpr,
    BM: tl.constexpr,
    COUNT,
    SIZE: tl.constexpr,
):
    # Build one (group, local tile) entry per block of M. All N tiles
    # can reuse it instead of repeatedly searching the offset array.
    g = tl.arange(0, PAD)
    begin = tl.load(OFFSETS + g - 1, (g > 0) & (g < G), other=0)
    end = tl.load(OFFSETS + g, g < G, other=0)
    n = tl.where(g < G, tl.cdiv(tl.maximum(end - begin, 0), BM), 0)
    prefix = tl.cumsum(n, 0)
    row = tl.program_id(0) * SIZE + tl.arange(0, SIZE)
    group = tl.sum(
        ((row[:, None] >= prefix[None, :]) & (g[None, :] < G)).to(tl.int32), 1
    )
    loc = tl.sum(tl.where(g[None, :] == group[:, None], (prefix - n)[None, :], 0), 1)
    tl.store(TABLE + row * 2, group, row < COUNT)
    tl.store(TABLE + row * 2 + 1, row - loc, row < COUNT)


@libentry()
@triton.jit
def _grouped_aligned(
    A,
    B,
    C,
    OFFSETS,
    TABLE,
    COUNT,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    STRIP: tl.constexpr,
    TRANSPOSED: tl.constexpr,
):
    pid = tl.program_id(0)
    nt: tl.constexpr = N // BN
    tile = pid // (STRIP * nt) * STRIP + pid % STRIP
    if tile >= COUNT:
        return
    group = tl.load(TABLE + 2 * tile)
    if group >= GROUPS:
        return
    local = tl.load(TABLE + 2 * tile + 1)
    begin = tl.load(OFFSETS + group - 1, group > 0, other=0)
    end = tl.load(OFFSETS + group)
    rows = begin + local * BM + tl.arange(0, BM)
    # A partial tile belongs to a nonempty group. Reuse its last row
    # for inactive lanes and mask only the final write.
    safe = tl.minimum(rows, end - 1)
    col = (pid // STRIP % nt) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    pa = A + safe[:, None] * K + kk[None, :]
    if TRANSPOSED:
        pb = B + (group * N + col[None, :]) * K + kk[:, None]
    else:
        pb = B + (group * K + kk[:, None]) * N + col[None, :]
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in tl.range(0, K, BK):
        x = tl.load(pa)
        y = tl.load(pb)
        acc = tl.dot(x, y, acc)
        pa += BK
        pb += BK * (1 if TRANSPOSED else N)
    tl.store(C + rows[:, None] * N + col[None, :], acc, rows[:, None] < end)


def _aligned_grouped_mm(a, b, offs, transpose):
    m, k = a.shape
    groups, _, n = b.shape
    # Transposing once makes K contiguous for the right-hand operand
    # of every row tile in this group.
    if transpose:
        b = transpose_batch(b)
        if k <= 256:
            bm, bn, bk, strip, warps, stages = 64, 128, 64, 2, 4, 1
        elif n >= 2048:
            bm, bn, bk, strip, warps, stages = 256, 256, 32, 2, 8, 2
        else:
            bm, bn, bk, strip, warps, stages = 128, 256, 32, 8, 4, 2
    else:
        bm, bn, bk, strip, warps, stages = 64, 128, 32, 16, 4, 2
    # Splitting M at each group boundary adds at most one tile per split.
    count = triton.cdiv(m, bm) + groups - 1
    table = offs.new_empty(2 * count)
    out = a.new_empty((m, n))
    _group_tile_map[(triton.cdiv(count, 64),)](
        offs, table, groups, triton.next_power_of_2(groups), bm, count, 64, num_warps=2
    )
    grid = (triton.cdiv(count, strip) * strip * (n // bn),)
    _grouped_aligned[grid](
        a,
        b,
        out,
        offs,
        table,
        count,
        n,
        k,
        groups,
        bm,
        bn,
        bk,
        strip,
        transpose,
        num_warps=warps,
        num_stages=stages,
    )
    return out


def group_mm(A, B, offs):
    if (
        A.ndim != 2
        or B.ndim != 3
        or B.shape[1] != A.shape[1]
        or offs is None
        or offs.ndim != 1
        or offs.numel() != B.shape[0]
        or offs.dtype != torch.int32
        or not offs.is_contiguous()
        or A.dtype not in (torch.float16, torch.bfloat16)
        or B.dtype != A.dtype
        or not A.is_cuda
        or A.device != B.device
        or A.device != offs.device
        or not 0 < B.shape[0] <= 256
        or A.shape[1] == 0
    ):
        return _generic_group_mm(A, B, offs)
    logger.debug("GEMS_HYGON GROUP_MM")
    m, k = A.shape
    groups, _, n = B.shape
    if m and n and groups <= 64 and A.is_contiguous() and B.is_contiguous():
        # Only stage the weights when reuse amortizes a complete transpose.
        # Bound the temporary buffer to 256 MiB and all tile offsets to int32.
        transpose = (
            m >= groups * 512
            and k % 64 == 0
            and n % 256 == 0
            and n >= 512
            and (k <= 256 or k >= 1024)
            and B.numel() * B.element_size() <= 256 * 1024**2
        )
        short = k <= 256 and k % 32 == 0 and n % 128 == 0
        if (transpose or short) and max(A.numel(), B.numel(), (m + 255) * n) < 2**31:
            with torch_device_fn.device(A.device):
                return _aligned_grouped_mm(A, B, offs, transpose)
    if A.shape[1] <= 256:
        schedule = (64, 128, 32, 4, 2)
    else:
        schedule = (128, 128, 64, 4, 2)
    return _launch_grouped_mm(A, B, offs, schedule)
