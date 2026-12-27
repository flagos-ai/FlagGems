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
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner

from ..utils.config_utils import MAX_GRID_DIM

logger = logging.getLogger(__name__)


def prepare_tensor_for_kron(tensor_a, tensor_b):
    a_shape = list(tensor_a.shape)
    b_shape = list(tensor_b.shape)

    if tensor_a.numel() == 0 or tensor_b.numel() == 0:
        if not a_shape:
            a_shape = [0]
        if not b_shape:
            b_shape = [0]

        if len(a_shape) > len(b_shape):
            b_shape = [1] * (len(a_shape) - len(b_shape)) + b_shape
        elif len(b_shape) > len(a_shape):
            a_shape = [1] * (len(b_shape) - len(a_shape)) + a_shape

        out_shape = tuple(a * b for a, b in zip(a_shape, b_shape))
        return tensor_a.reshape(*a_shape), tensor_b.reshape(*b_shape), out_shape

    if len(a_shape) < 2:
        a_shape = [1] * (2 - len(a_shape)) + a_shape
    if len(b_shape) < 2:
        b_shape = [1] * (2 - len(b_shape)) + b_shape

    if len(a_shape) > len(b_shape):
        b_shape = [1] * (len(a_shape) - len(b_shape)) + b_shape
    elif len(b_shape) > len(a_shape):
        a_shape = [1] * (len(b_shape) - len(a_shape)) + a_shape

    out_shape = tuple(a * b for a, b in zip(a_shape, b_shape))
    return tensor_a.reshape(*a_shape), tensor_b.reshape(*b_shape), out_shape


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("kron"),
    key=["M", "N"],
)
@triton.jit
def kron_stride_constant_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    map_ptr,
    batch_size: tl.int64,
    M: tl.int64,
    N: tl.int64,
    M1: tl.int64,
    M2: tl.int64,
    N1: tl.int64,
    N2: tl.int64,
    a_stride_0: tl.constexpr,
    a_stride_1: tl.constexpr,
    b_stride_0: tl.constexpr,
    b_stride_1: tl.constexpr,
    c_stride_0: tl.constexpr,
    c_stride_1: tl.constexpr,
    a_batch_stride: tl.constexpr,
    b_batch_stride: tl.constexpr,
    c_batch_stride: tl.int64,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ENABLE_I64: tl.constexpr,
):
    pid_base = tl.program_id(0)
    num_programs = tl.num_programs(0)

    # block counts derived from the autotuned BLOCK_* (constexprs) — no need
    # to know the chosen config on the host.
    num_tiles_m = tl.cdiv(M, BLOCK_M)
    num_tiles_n = tl.cdiv(N, BLOCK_N)
    num_blocks_per_batch = num_tiles_m * num_tiles_n
    total_tiles = batch_size * num_blocks_per_batch

    # grid-stride-loop over the flattened (batch, tile_m, tile_n) space so the
    # launch grid.x can be capped well below gcu400's hardware limit regardless
    # of how large batch_size * cdiv(M,BM) * cdiv(N,BN) grows.
    for pid in range(pid_base, total_tiles, num_programs):
        batch_id = pid // num_blocks_per_batch
        local_pid = pid % num_blocks_per_batch
        block_m = local_pid // num_tiles_n
        block_n = local_pid % num_tiles_n

        offs_m = block_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = block_n * BLOCK_N + tl.arange(0, BLOCK_N)

        # batch_id < batch_size always holds inside the grid-stride loop.  Do not
        # AND a scalar predicate into the mask: with wide BLOCK_N it breaks GCU
        # mask lowering (only the first lane stays True).
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

        offset = batch_id * 2
        a_batch_idx = tl.load(map_ptr + offset)
        b_batch_idx = tl.load(map_ptr + offset + 1)

        a_row = offs_m[:, None] // M2
        a_col = offs_n[None, :] // N2
        b_row = offs_m[:, None] % M2
        b_col = offs_n[None, :] % N2

        a_idx = a_batch_idx * a_batch_stride + a_row * a_stride_0 + a_col * a_stride_1
        b_idx = b_batch_idx * b_batch_stride + b_row * b_stride_0 + b_col * b_stride_1

        # GCU400: masked gather faults / corrupts when the pointer offset is
        # out-of-bounds even where mask=False. Clamp indices to a legal address.
        a_idx = tl.where(mask, a_idx, 0)
        b_idx = tl.where(mask, b_idx, 0)

        a = tl.load(a_ptr + a_idx, mask=mask)
        b = tl.load(b_ptr + b_idx, mask=mask)
        c = a * b

        c_idx = (
            batch_id * c_batch_stride
            + offs_m[:, None] * c_stride_0
            + offs_n[None, :] * c_stride_1
        )
        c_idx = tl.where(mask, c_idx, 0)
        tl.store(c_ptr + c_idx, c, mask=mask)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("kron"),
    key=["M", "N"],
)
@triton.jit
def kron_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    map_ptr,
    batch_size: tl.int32,
    M: tl.int32,
    N: tl.int32,
    M1: tl.int32,
    M2: tl.int32,
    N1: tl.int32,
    N2: tl.int32,
    a_stride_0: tl.int32,
    a_stride_1: tl.int32,
    b_stride_0: tl.int32,
    b_stride_1: tl.int32,
    c_stride_0: tl.int32,
    c_stride_1: tl.int32,
    a_batch_stride: tl.int32,
    b_batch_stride: tl.int32,
    c_batch_stride: tl.int64,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ENABLE_I64: tl.constexpr,
):
    pid_base = tl.program_id(0)
    num_programs = tl.num_programs(0)

    # block counts derived from the autotuned BLOCK_* (constexprs) — no need
    # to know the chosen config on the host.
    num_tiles_m = tl.cdiv(M, BLOCK_M)
    num_tiles_n = tl.cdiv(N, BLOCK_N)
    num_blocks_per_batch = num_tiles_m * num_tiles_n
    total_tiles = batch_size * num_blocks_per_batch

    # grid-stride-loop over the flattened (batch, tile_m, tile_n) space so the
    # launch grid.x can be capped well below gcu400's hardware limit regardless
    # of how large batch_size * cdiv(M,BM) * cdiv(N,BN) grows.
    for pid in range(pid_base, total_tiles, num_programs):
        batch_id = pid // num_blocks_per_batch
        local_pid = pid % num_blocks_per_batch
        block_m = local_pid // num_tiles_n
        block_n = local_pid % num_tiles_n

        offs_m = block_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = block_n * BLOCK_N + tl.arange(0, BLOCK_N)

        # batch_id < batch_size always holds inside the grid-stride loop.  Do not
        # AND a scalar predicate into the mask: with wide BLOCK_N it breaks GCU
        # mask lowering (only the first lane stays True).
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

        offset = batch_id * 2
        a_batch_idx = tl.load(map_ptr + offset)
        b_batch_idx = tl.load(map_ptr + offset + 1)

        a_row = offs_m[:, None] // M2
        a_col = offs_n[None, :] // N2
        b_row = offs_m[:, None] % M2
        b_col = offs_n[None, :] % N2

        a_idx = a_batch_idx * a_batch_stride + a_row * a_stride_0 + a_col * a_stride_1
        b_idx = b_batch_idx * b_batch_stride + b_row * b_stride_0 + b_col * b_stride_1

        # GCU400: masked gather faults / corrupts when the pointer offset is
        # out-of-bounds even where mask=False. Clamp indices to a legal address.
        a_idx = tl.where(mask, a_idx, 0)
        b_idx = tl.where(mask, b_idx, 0)

        a = tl.load(a_ptr + a_idx, mask=mask)
        b = tl.load(b_ptr + b_idx, mask=mask)
        c = a * b

        c_idx = (
            batch_id * c_batch_stride
            + offs_m[:, None] * c_stride_0
            + offs_n[None, :] * c_stride_1
        )
        c_idx = tl.where(mask, c_idx, 0)
        tl.store(c_ptr + c_idx, c, mask=mask)


@libentry()
@triton.jit
def kron_v3_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    map_ptr,
    batch_size: tl.int32,
    M: tl.int32,
    N: tl.int32,
    M1: tl.int32,
    N1: tl.int32,
    M2: tl.int32,
    N2: tl.int32,
    a_batch_stride: tl.int32,
    b_batch_stride: tl.int32,
    c_batch_stride: tl.int64,
    a_stride_0: tl.int32,
    a_stride_1: tl.int32,
    c_stride_0: tl.int32,
    c_stride_1: tl.int32,
    BLOCK_A: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SINGLE_BATCH: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    # Fixed-grid fast path for kron: one CTA walks (a-tile, b-tile) pairs in a
    # grid-stride loop.  The host picks BLOCK_M/BLOCK_N/BLOCK_A so that the
    # working tile never exceeds the DSM budget, and B is always loaded as a
    # contiguous block (tile aligned on M2 x N2) instead of a per-element gather
    # (which is ~2 orders of magnitude slower on GCU400).
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)

    num_b_m = tl.cdiv(M2, BLOCK_M)
    num_b_n = tl.cdiv(N2, BLOCK_N)
    num_b_tiles = num_b_m * num_b_n
    num_a_tiles = tl.cdiv(batch_size * M1 * N1, BLOCK_A)
    total = num_a_tiles * num_b_tiles

    offs_a = tl.arange(0, BLOCK_A)
    offs_bm = tl.arange(0, BLOCK_M)
    offs_bn = tl.arange(0, BLOCK_N)

    for p in range(pid, total, num_programs):
        b_blk = p % num_b_tiles
        a_tile = p // num_b_tiles
        bm0 = (b_blk // num_b_n) * BLOCK_M
        bn0 = (b_blk % num_b_n) * BLOCK_N
        g_offs_bm = bm0 + offs_bm
        g_offs_bn = bn0 + offs_bn

        # NOTE: the mask must use the ABSOLUTE tile offsets (g_offs_*) -- using
        # the relative (offs_*) offsets faults/corrupts when B needs multiple
        # tiles and its dims are not powers of two.
        if NEED_MASK:
            b_mask = (g_offs_bm[:, None] < M2) & (g_offs_bn[None, :] < N2)
        else:
            b_mask = tl.full((BLOCK_M, BLOCK_N), 1, tl.int1)

        if SINGLE_BATCH:
            # ---- B block is shared by every A lane (batch size == 1) ----
            b_idx = g_offs_bm[:, None] * N2 + g_offs_bn[None, :]
            if NEED_MASK:
                b_idx = tl.where(b_mask, b_idx, 0)
                b_val = tl.load(b_ptr + b_idx, mask=b_mask, other=0.0)
            else:
                b_val = tl.load(b_ptr + b_idx)

            if BLOCK_A == 1:
                # pure 2D: scalar A element x B tile
                a_lin = a_tile
                a_row = a_lin // N1
                a_col = a_lin % N1
                a_idx = a_row * a_stride_0 + a_col * a_stride_1
                a_val = tl.load(a_ptr + a_idx)

                c = a_val * b_val
                c_off = a_row * (M2 * N) + a_col * N2
                c_idx = (
                    c_off
                    + g_offs_bm[:, None] * c_stride_0
                    + g_offs_bn[None, :] * c_stride_1
                )
                if NEED_MASK:
                    c_idx = tl.where(b_mask, c_idx, 0)
                    tl.store(c_ptr + c_idx, c, mask=b_mask)
                else:
                    tl.store(c_ptr + c_idx, c)
            else:
                # 3D expansion: BLOCK_A A-elements x B tile (only for tiny B)
                a_lin = a_tile * BLOCK_A + offs_a
                a_ok = a_lin < batch_size * M1 * N1
                m1n1 = a_lin % (M1 * N1)
                a_row = m1n1 // N1
                a_col = m1n1 % N1
                a_idx = a_row * a_stride_0 + a_col * a_stride_1
                a_idx = tl.where(a_ok, a_idx, 0)
                a_val = tl.load(a_ptr + a_idx, mask=a_ok, other=0.0)

                c = a_val[:, None, None] * b_val[None, :, :]

                c_off = a_row[:, None, None] * (M2 * N) + a_col[:, None, None] * N2
                c_idx = (
                    c_off
                    + g_offs_bm[None, :, None] * c_stride_0
                    + g_offs_bn[None, None, :] * c_stride_1
                )
                c_idx = tl.where(b_mask[None, :, :], c_idx, 0)
                c_ok = a_ok[:, None, None] & b_mask[None, :, :]
                tl.store(c_ptr + c_idx, c, mask=c_ok)
        else:
            # ---- one A element per iteration; B depends on the batch ----
            a_lin = a_tile * BLOCK_A  # BLOCK_A == 1 here
            batch_id = a_lin // (M1 * N1)
            m1n1 = a_lin % (M1 * N1)
            a_row = m1n1 // N1
            a_col = m1n1 % N1

            off = batch_id * 2
            a_batch_idx = tl.load(map_ptr + off)
            b_batch_idx = tl.load(map_ptr + off + 1)

            a_idx = (
                a_batch_idx * a_batch_stride + a_row * a_stride_0 + a_col * a_stride_1
            )
            a_val = tl.load(a_ptr + a_idx)

            b_idx = (
                b_batch_idx * b_batch_stride
                + g_offs_bm[:, None] * N2
                + g_offs_bn[None, :]
            )
            if NEED_MASK:
                b_idx = tl.where(b_mask, b_idx, 0)
                b_val = tl.load(b_ptr + b_idx, mask=b_mask, other=0.0)
            else:
                b_val = tl.load(b_ptr + b_idx)

            c = a_val * b_val

            c_off = batch_id * c_batch_stride + a_row * (M2 * N) + a_col * N2
            c_idx = (
                c_off
                + g_offs_bm[:, None] * c_stride_0
                + g_offs_bn[None, :] * c_stride_1
            )
            if NEED_MASK:
                c_idx = tl.where(b_mask, c_idx, 0)
                tl.store(c_ptr + c_idx, c, mask=b_mask)
            else:
                tl.store(c_ptr + c_idx, c)


@triton.jit
def kron_row_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    M1,
    N1,
    M2,
    N2,
    N,
    N1P: tl.constexpr,
    N2P: tl.constexpr,
):
    """Single-batch kron that writes one *contiguous* C row per step.

    C row ``m = m1 * M2 + m2`` holds ``[a[m1, n1] * b[m2, n2]]`` flattened, i.e.
    exactly the run ``C[m * N : (m + 1) * N]``. Building the row as one 2D outer
    product therefore turns the store into a single contiguous span instead of
    the strided ``(M2, N2)`` tiles the B-tile kernels emit. Measured on GCU400:
    2.6-3.9x faster than ``kron_v3_kernel`` and at/above parity with aten for
    32x32 ... 128x128 operands (the A/B rows stay in cache across the walk).
    """
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    offs_n1 = tl.arange(0, N1P)
    offs_n2 = tl.arange(0, N2P)
    offs_f = tl.arange(0, N1P * N2P)
    for row in tl.range(pid, M, num_programs):
        m1 = row // M2
        m2 = row - m1 * M2
        a_val = tl.load(a_ptr + m1 * N1 + offs_n1)
        b_val = tl.load(b_ptr + m2 * N2 + offs_n2)
        c = a_val[:, None] * b_val[None, :]
        tl.store(c_ptr + row * N + offs_f, tl.reshape(c, (N1P * N2P,)))


@libentry()
@triton.jit
def kron_v4_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    map_ptr,
    batch_size: tl.int32,
    M: tl.int32,
    N: tl.int32,
    M1: tl.int32,
    N1: tl.int32,
    M2: tl.int32,
    N2: tl.int32,
    a_batch_stride: tl.int32,
    b_batch_stride: tl.int32,
    c_batch_stride: tl.int64,
    a_stride_0: tl.int32,
    a_stride_1: tl.int32,
    BLOCK_N: tl.constexpr,
    SINGLE_BATCH: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    # C-contiguous-row kernel: every iteration covers BLOCK_N elements of one C
    # row p (= a_row*M2 + b_row).  C[p, o] = A[a_row, o//N2] * B[b_row, o%N2],
    # so A/B are gathered with a repeating pattern (L1 friendly) and C is
    # written fully contiguously -- the dominant traffic is coalesced writes.
    # Used for small B (M2*N2 < threshold) where v3's B-tile reuse is not
    # worth its scattered C stores.
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)

    num_n_tiles = tl.cdiv(N, BLOCK_N)
    total = batch_size * M * num_n_tiles

    offs = tl.arange(0, BLOCK_N)

    for p in range(pid, total, num_programs):
        row = p // num_n_tiles
        ntile = p % num_n_tiles
        batch_id = row // M
        local_row = row % M
        a_row = local_row // M2
        b_row = local_row % M2

        o = ntile * BLOCK_N + offs

        a_col = o // N2
        b_col = o % N2

        if SINGLE_BATCH:
            a_idx = a_row * a_stride_0 + a_col * a_stride_1
            b_idx = b_row * N2 + b_col
        else:
            off = batch_id * 2
            a_batch_idx = tl.load(map_ptr + off)
            b_batch_idx = tl.load(map_ptr + off + 1)
            a_idx = (
                a_batch_idx * a_batch_stride + a_row * a_stride_0 + a_col * a_stride_1
            )
            b_idx = b_batch_idx * b_batch_stride + b_row * N2 + b_col

        if NEED_MASK:
            mask = o < N
            a_idx = tl.where(mask, a_idx, 0)
            b_idx = tl.where(mask, b_idx, 0)
            a_val = tl.load(a_ptr + a_idx, mask=mask, other=0.0)
            b_val = tl.load(b_ptr + b_idx, mask=mask, other=0.0)
            c_val = a_val * b_val
            c_idx = batch_id * c_batch_stride + local_row * N + o
            c_idx = tl.where(mask, c_idx, 0)
            tl.store(c_ptr + c_idx, c_val, mask=mask)
        else:
            a_val = tl.load(a_ptr + a_idx)
            b_val = tl.load(b_ptr + b_idx)
            c_val = a_val * b_val
            c_idx = batch_id * c_batch_stride + local_row * N + o
            tl.store(c_ptr + c_idx, c_val)


# Host-side tile selection for kron_v3_kernel.
# - kron_v3_kernel is launched ONLY with NEED_MASK=False.  The caller routes
#   any shape whose B tile would need a 2D mask (M2/N2 not a tile multiple)
#   to kron_v4 instead: on GCU400 a masked 2D tile lowers ~120-270x slower
#   than the unmasked tile (measured), while v4's 1D mask is free.  BLOCK_M /
#   BLOCK_N therefore just cap B-tile size at 256x256 (2D DSM ~256 KB, safe).
# - 3D expansion (BLOCK_A > 1) is only worthwhile for tiny B tiles (<= 64
#   elements): it amortizes the grid-stride loop overhead when A is huge,
#   while staying within the 3D DSM budget (GCU pads 3D tiles to ~28 B/elem).
#   NOTE: the 3D BLOCK_A expansion measured SLOWER than BLOCK_A=1 on every
#   probe shape (GCU 3D-pad penalty), so BLOCK_A is always 1 now.
_KRON_MAX_BLOCK_2D = 256
# B element count below which kron_v4 (contiguous C rows) beats kron_v3
# (contiguous B tile).  Sweeps: v3 wins at 64x64 / 128x128 / 4x1024x1024
# (>= 4096), v4 wins at 16x16 / 24x36 / 4x4 (<= 864).
_KRON_V3_MIN_B = 2048
# v4 row-block: BLOCK_N = clamp(next_pow2(N), 256, this).  The 256 floor is
# important for small N: tiny BLOCK_N makes per-iteration overhead dominate
# (e.g. batched N=24 with BLOCK_N=32 is ~50x slower than BLOCK_N=256/1024).
_KRON_V4_MAX_BN = 1024
_KRON_V4_MIN_BN = 256
# Byte budget for the (N1 x N2) row tile of kron_row_kernel.  GCU400 needs about
# 4x the tile bytes of DSM, and the hardware limit is 917504 B, so 128 KB keeps
# a 4x margin.
_KRON_ROW_TILE_BYTES = 131072
# Programs for kron_row_kernel: 48 CTAs is one full GCU400 wave and measured
# best up to ~8K rows; wider krons (e.g. 128x128 operands, 16K rows) want 2-4
# waves so the grid-stride tail does not serialize.
_KRON_ROW_SMALL_GRID = 48
_KRON_ROW_LARGE_GRID = 192
_KRON_ROW_LARGE_ROWS = 8192


def _pick_kron_tiles(M2, N2, single_batch):
    # Only used when B's dims are exact tile multiples (NEED_MASK=False).
    BM = min(triton.next_power_of_2(M2), _KRON_MAX_BLOCK_2D)
    BN = min(triton.next_power_of_2(N2), _KRON_MAX_BLOCK_2D)
    return BM, BN, 1


@libentry()
@triton.jit
def kron_repeat_element_kernel(
    src_a_ptr,
    dst_a_ptr,
    src_b_ptr,
    dst_b_ptr,
    M1,
    M2,
    KA: tl.constexpr,
    K2A: tl.constexpr,
    KPA: tl.constexpr,
    KP2A: tl.constexpr,
    BKA: tl.constexpr,
    KB: tl.constexpr,
    K2B: tl.constexpr,
    KPB: tl.constexpr,
    BKB: tl.constexpr,
    MODE: tl.constexpr,
    UNMASKED_B: tl.constexpr,
    DTYPE: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    NGA: tl.constexpr = KA // BKA
    NGB: tl.constexpr = K2B // BKB
    rep_total = M1 * NGA
    total = rep_total + M2 * NGB
    lanes_b = tl.arange(0, KPB)
    if MODE == 0:
        u0 = tl.arange(0, BKA)
        l0 = tl.arange(0, BKA * K2A)
    elif MODE == 1:
        lanes_a = tl.arange(0, KP2A)
        lma = lanes_a < K2A
        za = tl.zeros((KP2A,), tl.float32).to(dst_a_ptr.dtype.element_ty)
    else:
        lanes_a = tl.arange(0, KP2A)
        lma = lanes_a < K2A
        za = tl.zeros((KP2A,), tl.float32).to(dst_a_ptr.dtype.element_ty)
    for p in tl.range(pid, total, nprog):
        if p < rep_total:
            m_a = p // NGA
            g_a = p % NGA
            if MODE == 0:
                k0_a = g_a * BKA
                sv0 = tl.load(src_a_ptr + m_a * KA + k0_a + u0)
                tile0 = tl.broadcast_to(sv0[:, None], (BKA, K2A))
                flat0 = tl.reshape(tile0, (BKA * K2A,))
                tl.store(dst_a_ptr + m_a * (KA * K2A) + k0_a * K2A + l0, flat0)
            elif MODE == 1:
                base_a = m_a * (KA * K2A) + g_a * 32 * K2A
                x0 = tl.load(src_a_ptr + m_a * KPA + g_a * 16 + 0)
                x1 = tl.load(src_a_ptr + m_a * KPA + g_a * 16 + 1)
                x2 = tl.load(src_a_ptr + m_a * KPA + g_a * 16 + 2)
                x3 = tl.load(src_a_ptr + m_a * KPA + g_a * 16 + 3)
                x4 = tl.load(src_a_ptr + m_a * KPA + g_a * 16 + 4)
                x5 = tl.load(src_a_ptr + m_a * KPA + g_a * 16 + 5)
                x6 = tl.load(src_a_ptr + m_a * KPA + g_a * 16 + 6)
                x7 = tl.load(src_a_ptr + m_a * KPA + g_a * 16 + 7)
                x8 = tl.load(src_a_ptr + m_a * KPA + g_a * 16 + 8)
                x9 = tl.load(src_a_ptr + m_a * KPA + g_a * 16 + 9)
                x10 = tl.load(src_a_ptr + m_a * KPA + g_a * 16 + 10)
                x11 = tl.load(src_a_ptr + m_a * KPA + g_a * 16 + 11)
                x12 = tl.load(src_a_ptr + m_a * KPA + g_a * 16 + 12)
                x13 = tl.load(src_a_ptr + m_a * KPA + g_a * 16 + 13)
                x14 = tl.load(src_a_ptr + m_a * KPA + g_a * 16 + 14)
                x15 = tl.load(src_a_ptr + m_a * KPA + g_a * 16 + 15)
                s0 = (x0 & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s1 = ((x0 >> 16) & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s2 = (x1 & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s3 = ((x1 >> 16) & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s4 = (x2 & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s5 = ((x2 >> 16) & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s6 = (x3 & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s7 = ((x3 >> 16) & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s8 = (x4 & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s9 = ((x4 >> 16) & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s10 = (x5 & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s11 = ((x5 >> 16) & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s12 = (x6 & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s13 = ((x6 >> 16) & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s14 = (x7 & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s15 = ((x7 >> 16) & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s16 = (x8 & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s17 = ((x8 >> 16) & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s18 = (x9 & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s19 = ((x9 >> 16) & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s20 = (x10 & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s21 = ((x10 >> 16) & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s22 = (x11 & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s23 = ((x11 >> 16) & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s24 = (x12 & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s25 = ((x12 >> 16) & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s26 = (x13 & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s27 = ((x13 >> 16) & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s28 = (x14 & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s29 = ((x14 >> 16) & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s30 = (x15 & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                s31 = ((x15 >> 16) & 0xFFFF).to(tl.uint16).to(DTYPE, bitcast=True)
                tl.store(dst_a_ptr + base_a + 0 * K2A + lanes_a, za + s0, mask=lma)
                tl.store(dst_a_ptr + base_a + 1 * K2A + lanes_a, za + s1, mask=lma)
                tl.store(dst_a_ptr + base_a + 2 * K2A + lanes_a, za + s2, mask=lma)
                tl.store(dst_a_ptr + base_a + 3 * K2A + lanes_a, za + s3, mask=lma)
                tl.store(dst_a_ptr + base_a + 4 * K2A + lanes_a, za + s4, mask=lma)
                tl.store(dst_a_ptr + base_a + 5 * K2A + lanes_a, za + s5, mask=lma)
                tl.store(dst_a_ptr + base_a + 6 * K2A + lanes_a, za + s6, mask=lma)
                tl.store(dst_a_ptr + base_a + 7 * K2A + lanes_a, za + s7, mask=lma)
                tl.store(dst_a_ptr + base_a + 8 * K2A + lanes_a, za + s8, mask=lma)
                tl.store(dst_a_ptr + base_a + 9 * K2A + lanes_a, za + s9, mask=lma)
                tl.store(dst_a_ptr + base_a + 10 * K2A + lanes_a, za + s10, mask=lma)
                tl.store(dst_a_ptr + base_a + 11 * K2A + lanes_a, za + s11, mask=lma)
                tl.store(dst_a_ptr + base_a + 12 * K2A + lanes_a, za + s12, mask=lma)
                tl.store(dst_a_ptr + base_a + 13 * K2A + lanes_a, za + s13, mask=lma)
                tl.store(dst_a_ptr + base_a + 14 * K2A + lanes_a, za + s14, mask=lma)
                tl.store(dst_a_ptr + base_a + 15 * K2A + lanes_a, za + s15, mask=lma)
                tl.store(dst_a_ptr + base_a + 16 * K2A + lanes_a, za + s16, mask=lma)
                tl.store(dst_a_ptr + base_a + 17 * K2A + lanes_a, za + s17, mask=lma)
                tl.store(dst_a_ptr + base_a + 18 * K2A + lanes_a, za + s18, mask=lma)
                tl.store(dst_a_ptr + base_a + 19 * K2A + lanes_a, za + s19, mask=lma)
                tl.store(dst_a_ptr + base_a + 20 * K2A + lanes_a, za + s20, mask=lma)
                tl.store(dst_a_ptr + base_a + 21 * K2A + lanes_a, za + s21, mask=lma)
                tl.store(dst_a_ptr + base_a + 22 * K2A + lanes_a, za + s22, mask=lma)
                tl.store(dst_a_ptr + base_a + 23 * K2A + lanes_a, za + s23, mask=lma)
                tl.store(dst_a_ptr + base_a + 24 * K2A + lanes_a, za + s24, mask=lma)
                tl.store(dst_a_ptr + base_a + 25 * K2A + lanes_a, za + s25, mask=lma)
                tl.store(dst_a_ptr + base_a + 26 * K2A + lanes_a, za + s26, mask=lma)
                tl.store(dst_a_ptr + base_a + 27 * K2A + lanes_a, za + s27, mask=lma)
                tl.store(dst_a_ptr + base_a + 28 * K2A + lanes_a, za + s28, mask=lma)
                tl.store(dst_a_ptr + base_a + 29 * K2A + lanes_a, za + s29, mask=lma)
                tl.store(dst_a_ptr + base_a + 30 * K2A + lanes_a, za + s30, mask=lma)
                tl.store(dst_a_ptr + base_a + 31 * K2A + lanes_a, za + s31, mask=lma)
            else:
                k0_a = g_a * 32
                base_a = m_a * (KA * K2A) + g_a * 32 * K2A
                s0 = tl.load(src_a_ptr + m_a * KA + k0_a + 0)
                s1 = tl.load(src_a_ptr + m_a * KA + k0_a + 1)
                s2 = tl.load(src_a_ptr + m_a * KA + k0_a + 2)
                s3 = tl.load(src_a_ptr + m_a * KA + k0_a + 3)
                s4 = tl.load(src_a_ptr + m_a * KA + k0_a + 4)
                s5 = tl.load(src_a_ptr + m_a * KA + k0_a + 5)
                s6 = tl.load(src_a_ptr + m_a * KA + k0_a + 6)
                s7 = tl.load(src_a_ptr + m_a * KA + k0_a + 7)
                s8 = tl.load(src_a_ptr + m_a * KA + k0_a + 8)
                s9 = tl.load(src_a_ptr + m_a * KA + k0_a + 9)
                s10 = tl.load(src_a_ptr + m_a * KA + k0_a + 10)
                s11 = tl.load(src_a_ptr + m_a * KA + k0_a + 11)
                s12 = tl.load(src_a_ptr + m_a * KA + k0_a + 12)
                s13 = tl.load(src_a_ptr + m_a * KA + k0_a + 13)
                s14 = tl.load(src_a_ptr + m_a * KA + k0_a + 14)
                s15 = tl.load(src_a_ptr + m_a * KA + k0_a + 15)
                s16 = tl.load(src_a_ptr + m_a * KA + k0_a + 16)
                s17 = tl.load(src_a_ptr + m_a * KA + k0_a + 17)
                s18 = tl.load(src_a_ptr + m_a * KA + k0_a + 18)
                s19 = tl.load(src_a_ptr + m_a * KA + k0_a + 19)
                s20 = tl.load(src_a_ptr + m_a * KA + k0_a + 20)
                s21 = tl.load(src_a_ptr + m_a * KA + k0_a + 21)
                s22 = tl.load(src_a_ptr + m_a * KA + k0_a + 22)
                s23 = tl.load(src_a_ptr + m_a * KA + k0_a + 23)
                s24 = tl.load(src_a_ptr + m_a * KA + k0_a + 24)
                s25 = tl.load(src_a_ptr + m_a * KA + k0_a + 25)
                s26 = tl.load(src_a_ptr + m_a * KA + k0_a + 26)
                s27 = tl.load(src_a_ptr + m_a * KA + k0_a + 27)
                s28 = tl.load(src_a_ptr + m_a * KA + k0_a + 28)
                s29 = tl.load(src_a_ptr + m_a * KA + k0_a + 29)
                s30 = tl.load(src_a_ptr + m_a * KA + k0_a + 30)
                s31 = tl.load(src_a_ptr + m_a * KA + k0_a + 31)
                tl.store(dst_a_ptr + base_a + 0 * K2A + lanes_a, za + s0, mask=lma)
                tl.store(dst_a_ptr + base_a + 1 * K2A + lanes_a, za + s1, mask=lma)
                tl.store(dst_a_ptr + base_a + 2 * K2A + lanes_a, za + s2, mask=lma)
                tl.store(dst_a_ptr + base_a + 3 * K2A + lanes_a, za + s3, mask=lma)
                tl.store(dst_a_ptr + base_a + 4 * K2A + lanes_a, za + s4, mask=lma)
                tl.store(dst_a_ptr + base_a + 5 * K2A + lanes_a, za + s5, mask=lma)
                tl.store(dst_a_ptr + base_a + 6 * K2A + lanes_a, za + s6, mask=lma)
                tl.store(dst_a_ptr + base_a + 7 * K2A + lanes_a, za + s7, mask=lma)
                tl.store(dst_a_ptr + base_a + 8 * K2A + lanes_a, za + s8, mask=lma)
                tl.store(dst_a_ptr + base_a + 9 * K2A + lanes_a, za + s9, mask=lma)
                tl.store(dst_a_ptr + base_a + 10 * K2A + lanes_a, za + s10, mask=lma)
                tl.store(dst_a_ptr + base_a + 11 * K2A + lanes_a, za + s11, mask=lma)
                tl.store(dst_a_ptr + base_a + 12 * K2A + lanes_a, za + s12, mask=lma)
                tl.store(dst_a_ptr + base_a + 13 * K2A + lanes_a, za + s13, mask=lma)
                tl.store(dst_a_ptr + base_a + 14 * K2A + lanes_a, za + s14, mask=lma)
                tl.store(dst_a_ptr + base_a + 15 * K2A + lanes_a, za + s15, mask=lma)
                tl.store(dst_a_ptr + base_a + 16 * K2A + lanes_a, za + s16, mask=lma)
                tl.store(dst_a_ptr + base_a + 17 * K2A + lanes_a, za + s17, mask=lma)
                tl.store(dst_a_ptr + base_a + 18 * K2A + lanes_a, za + s18, mask=lma)
                tl.store(dst_a_ptr + base_a + 19 * K2A + lanes_a, za + s19, mask=lma)
                tl.store(dst_a_ptr + base_a + 20 * K2A + lanes_a, za + s20, mask=lma)
                tl.store(dst_a_ptr + base_a + 21 * K2A + lanes_a, za + s21, mask=lma)
                tl.store(dst_a_ptr + base_a + 22 * K2A + lanes_a, za + s22, mask=lma)
                tl.store(dst_a_ptr + base_a + 23 * K2A + lanes_a, za + s23, mask=lma)
                tl.store(dst_a_ptr + base_a + 24 * K2A + lanes_a, za + s24, mask=lma)
                tl.store(dst_a_ptr + base_a + 25 * K2A + lanes_a, za + s25, mask=lma)
                tl.store(dst_a_ptr + base_a + 26 * K2A + lanes_a, za + s26, mask=lma)
                tl.store(dst_a_ptr + base_a + 27 * K2A + lanes_a, za + s27, mask=lma)
                tl.store(dst_a_ptr + base_a + 28 * K2A + lanes_a, za + s28, mask=lma)
                tl.store(dst_a_ptr + base_a + 29 * K2A + lanes_a, za + s29, mask=lma)
                tl.store(dst_a_ptr + base_a + 30 * K2A + lanes_a, za + s30, mask=lma)
                tl.store(dst_a_ptr + base_a + 31 * K2A + lanes_a, za + s31, mask=lma)
        else:
            q = p - rep_total
            m_b = q // NGB
            t0_b = (q % NGB) * BKB
            base_b = m_b * (KB * K2B) + t0_b * KB
            if UNMASKED_B:
                svb = tl.load(src_b_ptr + m_b * KB + lanes_b)
                for u2 in tl.static_range(0, BKB):
                    tl.store(dst_b_ptr + base_b + u2 * KB + lanes_b, svb)
            else:
                mb = lanes_b < KB
                svb = tl.load(src_b_ptr + m_b * KB + lanes_b, mask=mb, other=0.0)
                for u2 in tl.static_range(0, BKB):
                    tl.store(dst_b_ptr + base_b + u2 * KB + lanes_b, svb, mask=mb)


@libentry()
@triton.jit
def kron_repeat_tile_kernel(
    src_ptr,
    dst_ptr,
    M,
    K: tl.constexpr,
    K2: tl.constexpr,
    KP: tl.constexpr,
    BK: tl.constexpr,
    UNMASKED: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    NG: tl.constexpr = K2 // BK
    total = M * NG
    lanes = tl.arange(0, KP)
    if UNMASKED:
        for p in tl.range(pid, total, nprog):
            m = p // NG
            t0 = (p % NG) * BK
            sv = tl.load(src_ptr + m * K + lanes)
            base = m * (K * K2) + t0 * K
            for u in tl.static_range(0, BK):
                tl.store(dst_ptr + base + u * K + lanes, sv)
    else:
        lm = lanes < K
        for p in tl.range(pid, total, nprog):
            m = p // NG
            t0 = (p % NG) * BK
            sv = tl.load(src_ptr + m * K + lanes, mask=lm, other=0.0)
            base = m * (K * K2) + t0 * K
            for u in tl.static_range(0, BK):
                tl.store(dst_ptr + base + u * K + lanes, sv, mask=lm)


@libentry()
@triton.jit
def kron_outer_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M1: tl.constexpr,
    M2: tl.constexpr,
    N: tl.constexpr,
    RA: tl.constexpr,
    NRB: tl.constexpr,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    NRA: tl.constexpr = M1 // RA
    NCT: tl.constexpr = (N + BLOCK - 1) // BLOCK
    RB: tl.constexpr = (M2 + NRB - 1) // NRB
    total = NRA * NCT * NRB
    lanes = tl.arange(0, BLOCK)
    for p in tl.range(pid, total, nprog):
        ct = p % NCT
        rest = p // NCT
        gb = rest % NRB
        ga = rest // NRB
        ra0 = ga * RA
        rb0 = gb * RB
        rb1 = min(rb0 + RB, M2)
        cols = ct * BLOCK + lanes
        if NEED_MASK:
            m = cols < N
        else:
            m = None
        if RA == 4:
            a0 = tl.load(a_ptr + (ra0 + 0) * N + cols, mask=m)
            a1 = tl.load(a_ptr + (ra0 + 1) * N + cols, mask=m)
            a2 = tl.load(a_ptr + (ra0 + 2) * N + cols, mask=m)
            a3 = tl.load(a_ptr + (ra0 + 3) * N + cols, mask=m)
            for rb in tl.range(rb0, rb1):
                bv = tl.load(b_ptr + rb * N + cols, mask=m)
                tl.store(c_ptr + ((ra0 + 0) * M2 + rb) * N + cols, a0 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 1) * M2 + rb) * N + cols, a1 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 2) * M2 + rb) * N + cols, a2 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 3) * M2 + rb) * N + cols, a3 * bv, mask=m)
        elif RA == 6:
            a0 = tl.load(a_ptr + (ra0 + 0) * N + cols, mask=m)
            a1 = tl.load(a_ptr + (ra0 + 1) * N + cols, mask=m)
            a2 = tl.load(a_ptr + (ra0 + 2) * N + cols, mask=m)
            a3 = tl.load(a_ptr + (ra0 + 3) * N + cols, mask=m)
            a4 = tl.load(a_ptr + (ra0 + 4) * N + cols, mask=m)
            a5 = tl.load(a_ptr + (ra0 + 5) * N + cols, mask=m)
            for rb in tl.range(rb0, rb1):
                bv = tl.load(b_ptr + rb * N + cols, mask=m)
                tl.store(c_ptr + ((ra0 + 0) * M2 + rb) * N + cols, a0 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 1) * M2 + rb) * N + cols, a1 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 2) * M2 + rb) * N + cols, a2 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 3) * M2 + rb) * N + cols, a3 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 4) * M2 + rb) * N + cols, a4 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 5) * M2 + rb) * N + cols, a5 * bv, mask=m)
        elif RA == 8:
            a0 = tl.load(a_ptr + (ra0 + 0) * N + cols, mask=m)
            a1 = tl.load(a_ptr + (ra0 + 1) * N + cols, mask=m)
            a2 = tl.load(a_ptr + (ra0 + 2) * N + cols, mask=m)
            a3 = tl.load(a_ptr + (ra0 + 3) * N + cols, mask=m)
            a4 = tl.load(a_ptr + (ra0 + 4) * N + cols, mask=m)
            a5 = tl.load(a_ptr + (ra0 + 5) * N + cols, mask=m)
            a6 = tl.load(a_ptr + (ra0 + 6) * N + cols, mask=m)
            a7 = tl.load(a_ptr + (ra0 + 7) * N + cols, mask=m)
            for rb in tl.range(rb0, rb1):
                bv = tl.load(b_ptr + rb * N + cols, mask=m)
                tl.store(c_ptr + ((ra0 + 0) * M2 + rb) * N + cols, a0 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 1) * M2 + rb) * N + cols, a1 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 2) * M2 + rb) * N + cols, a2 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 3) * M2 + rb) * N + cols, a3 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 4) * M2 + rb) * N + cols, a4 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 5) * M2 + rb) * N + cols, a5 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 6) * M2 + rb) * N + cols, a6 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 7) * M2 + rb) * N + cols, a7 * bv, mask=m)
        elif RA == 10:
            a0 = tl.load(a_ptr + (ra0 + 0) * N + cols, mask=m)
            a1 = tl.load(a_ptr + (ra0 + 1) * N + cols, mask=m)
            a2 = tl.load(a_ptr + (ra0 + 2) * N + cols, mask=m)
            a3 = tl.load(a_ptr + (ra0 + 3) * N + cols, mask=m)
            a4 = tl.load(a_ptr + (ra0 + 4) * N + cols, mask=m)
            a5 = tl.load(a_ptr + (ra0 + 5) * N + cols, mask=m)
            a6 = tl.load(a_ptr + (ra0 + 6) * N + cols, mask=m)
            a7 = tl.load(a_ptr + (ra0 + 7) * N + cols, mask=m)
            a8 = tl.load(a_ptr + (ra0 + 8) * N + cols, mask=m)
            a9 = tl.load(a_ptr + (ra0 + 9) * N + cols, mask=m)
            for rb in tl.range(rb0, rb1):
                bv = tl.load(b_ptr + rb * N + cols, mask=m)
                tl.store(c_ptr + ((ra0 + 0) * M2 + rb) * N + cols, a0 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 1) * M2 + rb) * N + cols, a1 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 2) * M2 + rb) * N + cols, a2 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 3) * M2 + rb) * N + cols, a3 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 4) * M2 + rb) * N + cols, a4 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 5) * M2 + rb) * N + cols, a5 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 6) * M2 + rb) * N + cols, a6 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 7) * M2 + rb) * N + cols, a7 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 8) * M2 + rb) * N + cols, a8 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 9) * M2 + rb) * N + cols, a9 * bv, mask=m)
        elif RA == 12:
            a0 = tl.load(a_ptr + (ra0 + 0) * N + cols, mask=m)
            a1 = tl.load(a_ptr + (ra0 + 1) * N + cols, mask=m)
            a2 = tl.load(a_ptr + (ra0 + 2) * N + cols, mask=m)
            a3 = tl.load(a_ptr + (ra0 + 3) * N + cols, mask=m)
            a4 = tl.load(a_ptr + (ra0 + 4) * N + cols, mask=m)
            a5 = tl.load(a_ptr + (ra0 + 5) * N + cols, mask=m)
            a6 = tl.load(a_ptr + (ra0 + 6) * N + cols, mask=m)
            a7 = tl.load(a_ptr + (ra0 + 7) * N + cols, mask=m)
            a8 = tl.load(a_ptr + (ra0 + 8) * N + cols, mask=m)
            a9 = tl.load(a_ptr + (ra0 + 9) * N + cols, mask=m)
            a10 = tl.load(a_ptr + (ra0 + 10) * N + cols, mask=m)
            a11 = tl.load(a_ptr + (ra0 + 11) * N + cols, mask=m)
            for rb in tl.range(rb0, rb1):
                bv = tl.load(b_ptr + rb * N + cols, mask=m)
                tl.store(c_ptr + ((ra0 + 0) * M2 + rb) * N + cols, a0 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 1) * M2 + rb) * N + cols, a1 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 2) * M2 + rb) * N + cols, a2 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 3) * M2 + rb) * N + cols, a3 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 4) * M2 + rb) * N + cols, a4 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 5) * M2 + rb) * N + cols, a5 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 6) * M2 + rb) * N + cols, a6 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 7) * M2 + rb) * N + cols, a7 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 8) * M2 + rb) * N + cols, a8 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 9) * M2 + rb) * N + cols, a9 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 10) * M2 + rb) * N + cols, a10 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 11) * M2 + rb) * N + cols, a11 * bv, mask=m)
        elif RA == 16:
            a0 = tl.load(a_ptr + (ra0 + 0) * N + cols, mask=m)
            a1 = tl.load(a_ptr + (ra0 + 1) * N + cols, mask=m)
            a2 = tl.load(a_ptr + (ra0 + 2) * N + cols, mask=m)
            a3 = tl.load(a_ptr + (ra0 + 3) * N + cols, mask=m)
            a4 = tl.load(a_ptr + (ra0 + 4) * N + cols, mask=m)
            a5 = tl.load(a_ptr + (ra0 + 5) * N + cols, mask=m)
            a6 = tl.load(a_ptr + (ra0 + 6) * N + cols, mask=m)
            a7 = tl.load(a_ptr + (ra0 + 7) * N + cols, mask=m)
            a8 = tl.load(a_ptr + (ra0 + 8) * N + cols, mask=m)
            a9 = tl.load(a_ptr + (ra0 + 9) * N + cols, mask=m)
            a10 = tl.load(a_ptr + (ra0 + 10) * N + cols, mask=m)
            a11 = tl.load(a_ptr + (ra0 + 11) * N + cols, mask=m)
            a12 = tl.load(a_ptr + (ra0 + 12) * N + cols, mask=m)
            a13 = tl.load(a_ptr + (ra0 + 13) * N + cols, mask=m)
            a14 = tl.load(a_ptr + (ra0 + 14) * N + cols, mask=m)
            a15 = tl.load(a_ptr + (ra0 + 15) * N + cols, mask=m)
            for rb in tl.range(rb0, rb1):
                bv = tl.load(b_ptr + rb * N + cols, mask=m)
                tl.store(c_ptr + ((ra0 + 0) * M2 + rb) * N + cols, a0 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 1) * M2 + rb) * N + cols, a1 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 2) * M2 + rb) * N + cols, a2 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 3) * M2 + rb) * N + cols, a3 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 4) * M2 + rb) * N + cols, a4 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 5) * M2 + rb) * N + cols, a5 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 6) * M2 + rb) * N + cols, a6 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 7) * M2 + rb) * N + cols, a7 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 8) * M2 + rb) * N + cols, a8 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 9) * M2 + rb) * N + cols, a9 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 10) * M2 + rb) * N + cols, a10 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 11) * M2 + rb) * N + cols, a11 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 12) * M2 + rb) * N + cols, a12 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 13) * M2 + rb) * N + cols, a13 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 14) * M2 + rb) * N + cols, a14 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 15) * M2 + rb) * N + cols, a15 * bv, mask=m)
        elif RA == 20:
            a0 = tl.load(a_ptr + (ra0 + 0) * N + cols, mask=m)
            a1 = tl.load(a_ptr + (ra0 + 1) * N + cols, mask=m)
            a2 = tl.load(a_ptr + (ra0 + 2) * N + cols, mask=m)
            a3 = tl.load(a_ptr + (ra0 + 3) * N + cols, mask=m)
            a4 = tl.load(a_ptr + (ra0 + 4) * N + cols, mask=m)
            a5 = tl.load(a_ptr + (ra0 + 5) * N + cols, mask=m)
            a6 = tl.load(a_ptr + (ra0 + 6) * N + cols, mask=m)
            a7 = tl.load(a_ptr + (ra0 + 7) * N + cols, mask=m)
            a8 = tl.load(a_ptr + (ra0 + 8) * N + cols, mask=m)
            a9 = tl.load(a_ptr + (ra0 + 9) * N + cols, mask=m)
            a10 = tl.load(a_ptr + (ra0 + 10) * N + cols, mask=m)
            a11 = tl.load(a_ptr + (ra0 + 11) * N + cols, mask=m)
            a12 = tl.load(a_ptr + (ra0 + 12) * N + cols, mask=m)
            a13 = tl.load(a_ptr + (ra0 + 13) * N + cols, mask=m)
            a14 = tl.load(a_ptr + (ra0 + 14) * N + cols, mask=m)
            a15 = tl.load(a_ptr + (ra0 + 15) * N + cols, mask=m)
            a16 = tl.load(a_ptr + (ra0 + 16) * N + cols, mask=m)
            a17 = tl.load(a_ptr + (ra0 + 17) * N + cols, mask=m)
            a18 = tl.load(a_ptr + (ra0 + 18) * N + cols, mask=m)
            a19 = tl.load(a_ptr + (ra0 + 19) * N + cols, mask=m)
            for rb in tl.range(rb0, rb1):
                bv = tl.load(b_ptr + rb * N + cols, mask=m)
                tl.store(c_ptr + ((ra0 + 0) * M2 + rb) * N + cols, a0 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 1) * M2 + rb) * N + cols, a1 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 2) * M2 + rb) * N + cols, a2 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 3) * M2 + rb) * N + cols, a3 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 4) * M2 + rb) * N + cols, a4 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 5) * M2 + rb) * N + cols, a5 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 6) * M2 + rb) * N + cols, a6 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 7) * M2 + rb) * N + cols, a7 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 8) * M2 + rb) * N + cols, a8 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 9) * M2 + rb) * N + cols, a9 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 10) * M2 + rb) * N + cols, a10 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 11) * M2 + rb) * N + cols, a11 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 12) * M2 + rb) * N + cols, a12 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 13) * M2 + rb) * N + cols, a13 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 14) * M2 + rb) * N + cols, a14 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 15) * M2 + rb) * N + cols, a15 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 16) * M2 + rb) * N + cols, a16 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 17) * M2 + rb) * N + cols, a17 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 18) * M2 + rb) * N + cols, a18 * bv, mask=m)
                tl.store(c_ptr + ((ra0 + 19) * M2 + rb) * N + cols, a19 * bv, mask=m)


def _pick_kron_outer_plan(M1, M2, N, elem_bytes):
    if elem_bytes <= 2:
        if M1 > 64 and M1 % 12 == 0:
            ra = 12
        elif M1 > 64 and M1 % 20 == 0:
            ra = 20
        elif M1 > 64 and M1 % 10 == 0:
            ra = 10
        elif M1 > 64 and M1 % 16 == 0:
            ra = 16
        elif M1 % 8 == 0:
            ra = 8
        elif M1 % 6 == 0:
            ra = 6
        elif M1 % 4 == 0:
            ra = 4
        else:
            return None
    else:
        if M1 <= 64 and M1 % 8 == 0:
            ra = 8
        elif M1 % 16 == 0 and M1 % 12 != 0:
            ra = 16
        elif M1 % 12 == 0:
            ra = 12
        elif M1 % 8 == 0:
            ra = 8
        elif M1 % 10 == 0:
            ra = 10
        elif M1 % 6 == 0:
            ra = 6
        elif M1 % 4 == 0:
            ra = 4
        else:
            return None
    block = 4096
    if elem_bytes <= 2 and ra == 16 and N >= 16384 and N % 8192 == 0:
        block = 8192
    if elem_bytes <= 2 and ra == 20 and N >= 8192:
        block = 2048
    if elem_bytes == 4 and ra == 12 and N >= 8192:
        block = 2048
    nra = M1 // ra
    nct = (N + block - 1) // block
    best = None
    for nrb in range(1, 7):
        if nrb > M2:
            break
        tasks = nra * nct * nrb
        waves = (tasks + 47) // 48
        cost = (waves * 48.0 / tasks) * (1.0 + 0.015 * (nrb - 1))
        if best is None or cost < best[0]:
            best = (cost, nrb, tasks)
    if best is None:
        return None
    nrb = best[1]
    tasks = best[2]
    nw = 2 if (elem_bytes == 4 and M1 <= 64) else 4
    grid = min(48, tasks)
    return ra, block, nrb, nw, grid


def _pick_kron_repeat_plan(N1, N2, elem_bytes, dtype):
    if (N2 & (N2 - 1)) == 0 and N1 >= 2:
        cap = 8192 if elem_bytes <= 2 else 4096
        if elem_bytes == 4 and N2 >= 128:
            cap = min(cap, 2048)
        bk = N1 & (-N1)
        while bk > 2 and bk * N2 > cap:
            bk //= 2
        if bk >= 2 and bk * N2 <= cap:
            return 0, bk, N1, 1
    if N1 % 32 == 0 and N2 <= 512:
        kp2 = triton.next_power_of_2(N2)
        if elem_bytes <= 2 and dtype in (torch.float16, torch.bfloat16):
            return 1, 32, N1 // 2, kp2
        return 2, 32, N1, kp2
    return None


def _pick_kron_tile_plan(N1, N2):
    if N1 < 1 or N1 > 256 or N2 < 1 or N2 > 512:
        return None
    kp = triton.next_power_of_2(N2)
    g = 2 if N1 % 2 == 0 else 1
    bk = N1 // g
    if bk < 1:
        return None
    return kp, bk, kp == N2


_KRON_TL_DTYPES = {
    torch.float16: tl.float16,
    torch.float32: tl.float32,
    torch.bfloat16: tl.bfloat16,
}


_KRON_PLAN_CACHE = {}


def _kron_fast_plan(M1, M2, N1, N2, elem_bytes, dtype):
    key = (M1, M2, N1, N2, elem_bytes, dtype)
    cached = _KRON_PLAN_CACHE.get(key)
    if cached is not None:
        return cached
    plan = None
    if (
        dtype in _KRON_TL_DTYPES
        and M1 * M2 * N1 * N2 < 2**31
        and N1 <= 256
        and N2 <= 512
    ):
        outer_plan = _pick_kron_outer_plan(M1, M2, N1 * N2, elem_bytes)
        repeat_plan = _pick_kron_repeat_plan(N1, N2, elem_bytes, dtype)
        tile_plan = _pick_kron_tile_plan(N1, N2)
        if outer_plan and repeat_plan and tile_plan and (M1 + M2) * N1 * N2 < 2**31:
            mode, bk, kp, kp2 = repeat_plan
            kp_t, bk_t, unmasked = tile_plan
            grid_expand = min(48, M1 * (N1 // bk) + M2 * (N1 // bk_t))
            expand_nw = 2 if (elem_bytes == 4 and N1 >= 160) else 1
            plan = (
                outer_plan,
                repeat_plan,
                tile_plan,
                _KRON_TL_DTYPES[dtype],
                grid_expand,
                expand_nw,
            )
    _KRON_PLAN_CACHE[key] = plan
    return plan


def _launch_kron_single_batch(
    A_view,
    B_view,
    C_reshaped,
    M1,
    M2,
    N1,
    N2,
    M,
    N,
    plan,
):
    outer_plan, repeat_plan, tile_plan, tl_dtype, grid_expand, expand_nw = plan
    ra, block, nrb, nw, grid_outer = outer_plan
    mode, bk, kp, kp2 = repeat_plan
    kp_t, bk_t, unmasked = tile_plan
    expand_buf = torch.empty((M1 + M2, N), device=A_view.device, dtype=A_view.dtype)
    a_rep = expand_buf[:M1]
    b_rep = expand_buf[M1:]
    rep_src = A_view.view(torch.int32) if mode == 1 else A_view
    kron_repeat_element_kernel[(grid_expand,)](
        rep_src,
        a_rep,
        B_view,
        b_rep,
        M1,
        M2,
        KA=N1,
        K2A=N2,
        KPA=kp,
        KP2A=kp2,
        BKA=bk,
        KB=N2,
        K2B=N1,
        KPB=kp_t,
        BKB=bk_t,
        MODE=mode,
        UNMASKED_B=unmasked,
        DTYPE=tl_dtype,
        num_warps=expand_nw,
    )
    kron_outer_kernel[(grid_outer,)](
        a_rep,
        b_rep,
        C_reshaped,
        M1=M1,
        M2=M2,
        N=N,
        RA=ra,
        NRB=nrb,
        BLOCK=block,
        NEED_MASK=(N % block != 0),
        num_warps=nw,
    )


def kron(A, B):
    logger.debug("GEMS_ENFLAME_GCU400 KRON")
    if A.dim() == 0 and B.dim() == 0:
        return A * B

    if A.numel() == 0 or B.numel() == 0:
        A_prepared, B_prepared, out_shape = prepare_tensor_for_kron(A, B)
        output_dtype = torch.promote_types(A.dtype, B.dtype)
        return torch.empty(out_shape, device=A.device, dtype=output_dtype)

    if A.dim() == 0:
        return A.unsqueeze(0) * B
    if B.dim() == 0:
        return A * B.unsqueeze(0)

    A_prepared, B_prepared, out_shape = prepare_tensor_for_kron(A, B)
    M1, N1 = A_prepared.shape[-2:]
    M2, N2 = B_prepared.shape[-2:]
    M, N = M1 * M2, N1 * N2

    batch_size = math.prod(out_shape[:-2]) if out_shape[:-2] else 1

    output_dtype = torch.promote_types(A.dtype, B.dtype)

    if output_dtype == torch.int64:
        output_dtype = torch.int32
    elif output_dtype == torch.uint64:
        output_dtype = torch.uint32

    C = torch.empty(out_shape, device=A.device, dtype=output_dtype)

    C_reshaped = C.view(-1, M, N)
    A_view = A_prepared.reshape(-1, M1, N1)
    B_view = B_prepared.reshape(-1, M2, N2)

    if not A_view.is_contiguous():
        A_view = A_view.contiguous()
    if not B_view.is_contiguous():
        B_view = B_view.contiguous()

    a_batch_stride = M1 * N1
    b_batch_stride = M2 * N2
    c_batch_stride = M * N
    # Pass strides as python ints so Triton can widen c_batch_stride to int64
    # when M*N exceeds int32 (large kron shapes).
    a_batch_stride = int(a_batch_stride)
    b_batch_stride = int(b_batch_stride)
    c_batch_stride = int(c_batch_stride)

    single_batch = batch_size == 1
    if single_batch and A.dtype == B.dtype and output_dtype == A.dtype:
        elem_bytes = C_reshaped.element_size()
        plan = _kron_fast_plan(M1, M2, N1, N2, elem_bytes, A.dtype)
        if plan is not None:
            with torch_device_fn.device(A.device):
                _launch_kron_single_batch(
                    A_view,
                    B_view,
                    C_reshaped,
                    M1,
                    M2,
                    N1,
                    N2,
                    M,
                    N,
                    plan,
                )
            if A.dim() <= 1 and B.dim() <= 1:
                return C.reshape(-1)
            return C

    # NOTE: never build the batch map on device -- on GCU every small tensor op
    # is a separate kernel with a serialization sync, so both a Python loop of
    # scalar device writes (~1.4ms for 36 batches) AND ~20 elementwise ops
    # (~1.4ms) are unacceptable.  Build it in CPU then copy once.
    a_batch_dims = A_prepared.shape[:-2] or (1,)
    b_batch_dims = B_prepared.shape[:-2] or (1,)
    if batch_size > 1:
        out_batch_dims = tuple(a * b for a, b in zip(a_batch_dims, b_batch_dims))
        pairs = []
        for i in range(batch_size):
            remaining = i
            out_indices = []
            for dim_size in out_batch_dims[::-1]:
                out_indices.insert(0, remaining % dim_size)
                remaining //= dim_size
            a_mp = b_mp = 0
            for out_idx, (ad, bd) in zip(out_indices, zip(a_batch_dims, b_batch_dims)):
                a_mp = a_mp * ad + (out_idx // bd)
                b_mp = b_mp * bd + (out_idx % bd)
            pairs += [a_mp, b_mp]
        batch_indices = torch.tensor(pairs, device=A.device, dtype=torch.int32)
    else:
        batch_indices = torch.zeros(2, device=A.device, dtype=torch.int32)
    with torch_device_fn.device(A.device):
        elem_bytes = C_reshaped.element_size()
        use_v3 = M2 * N2 >= _KRON_V3_MIN_B
        if use_v3:
            BM, BN, BLOCK_A = _pick_kron_tiles(M2, N2, single_batch)
            use_v3 = (M2 % BM == 0) and (N2 % BN == 0)

        if use_v3:
            num_a_tiles = (batch_size * M1 * N1 + BLOCK_A - 1) // BLOCK_A
            num_b_tiles = (M2 + BM - 1) // BM * ((N2 + BN - 1) // BN)
            grid = (min(MAX_GRID_DIM, num_a_tiles * num_b_tiles),)
            kron_v3_kernel[grid](
                A_view,
                B_view,
                C_reshaped,
                batch_indices,
                batch_size,
                M,
                N,
                M1,
                N1,
                M2,
                N2,
                a_batch_stride,
                b_batch_stride,
                c_batch_stride,
                A_view.stride(1),
                A_view.stride(2),
                C_reshaped.stride(1),
                C_reshaped.stride(2),
                BLOCK_A=BLOCK_A,
                BLOCK_M=BM,
                BLOCK_N=BN,
                SINGLE_BATCH=single_batch,
                NEED_MASK=False,
            )
        else:
            BN = min(max(triton.next_power_of_2(N), _KRON_V4_MIN_BN), _KRON_V4_MAX_BN)
            NEED_MASK = N % BN != 0
            num_n_tiles = (N + BN - 1) // BN
            grid = (min(MAX_GRID_DIM, batch_size * M * num_n_tiles),)
            kron_v4_kernel[grid](
                A_view,
                B_view,
                C_reshaped,
                batch_indices,
                batch_size,
                M,
                N,
                M1,
                N1,
                M2,
                N2,
                a_batch_stride,
                b_batch_stride,
                c_batch_stride,
                A_view.stride(1),
                A_view.stride(2),
                BLOCK_N=BN,
                SINGLE_BATCH=single_batch,
                NEED_MASK=NEED_MASK,
            )

    if A.dim() <= 1 and B.dim() <= 1:
        return C.reshape(-1)

    return C
