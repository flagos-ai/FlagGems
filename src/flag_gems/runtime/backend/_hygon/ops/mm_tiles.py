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

"""Fixed gfx936 tiles for short output grids, without compiler extensions."""

import torch
import triton
import triton.language as tl

from .mm_wave import launch_wave


def supports_tiles(a, b, c):
    # Buffer descriptors and tile arithmetic use signed 32-bit byte offsets.
    if not (
        a.dtype == b.dtype == c.dtype
        and a.dtype in (torch.float16, torch.bfloat16)
        and a.device == b.device == c.device
        and c.is_contiguous()
        and all(t.untyped_storage().nbytes() < 2**31 for t in (a, b, c))
    ):
        return False
    target = triton.runtime.driver.active.get_current_target()
    return target.backend == "hip" and target.arch == "gfx936"


@triton.jit
def _reduce_partials(W, C, MN: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), tl.float32)
    for split in tl.static_range(SPLITS):
        acc += tl.load(W + split * MN + i, i < MN, other=0.0)
    tl.store(C + i, acc, i < MN)


@triton.jit
def _row_products(
    A, B, C, N: tl.constexpr, K: tl.constexpr, WIDTH: tl.constexpr, COLS: tl.constexpr
):
    # With two dense reduction axes, share a long A row across neighboring
    # columns while keeping enough independent work for short reductions.
    i = tl.program_id(1)
    j = tl.program_id(0) * COLS + tl.arange(0, COLS)
    offsets = tl.arange(0, WIDTH)
    acc = tl.zeros((COLS, WIDTH), tl.float32)
    for start in tl.range(0, K, WIDTH, num_stages=1):
        k = start + offsets
        a = tl.load(A + i * K + k, k < K, 0.0).to(tl.float32)
        b = tl.load(B + j[:, None] * K + k[None, :], k[None, :] < K, 0.0).to(tl.float32)
        acc += b * a[None, :]
    tl.store(C + i * N + j, tl.sum(acc, axis=1))


@triton.jit
def _partial_mm(
    A,
    B,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    NT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLITS: tl.constexpr,
    UNROLL: tl.constexpr,
):
    # Keep all K partitions of a tile adjacent in the launch grid.
    # Round the partition size up to a whole number of dot instructions.
    steps: tl.constexpr = (K + BK * SPLITS - 1) // (BK * SPLITS)
    z = tl.program_id(0)
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    n = tl.program_id(2) * BN + tl.arange(0, BN)
    k = z * (steps * BK) + tl.arange(0, BK)
    rows = tl.minimum(m, M - 1)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for _ in tl.range(steps, loop_unroll_factor=UNROLL):
        ap = A + rows[:, None] * K + k[None, :]
        if NT:
            bp = B + k[:, None] + n[None, :] * K
        else:
            bp = B + k[:, None] * N + n[None, :]
        if K % (BK * SPLITS) == 0:
            a = tl.load(ap)
            if N % BN == 0:
                b = tl.load(bp)
            else:
                b = tl.load(bp, n[None, :] < N, 0.0)
        else:
            a = tl.load(ap, k[None, :] < K, 0.0)
            b = tl.load(bp, (n[None, :] < N) & (k[:, None] < K), 0.0)
        acc = tl.dot(a, b, acc)
        k += BK
    cp = C + z * (M * N) + m[:, None] * N + n[None, :]
    tl.store(cp, acc, (m[:, None] < M) & (n[None, :] < N))


@triton.jit
def _broadcast_rows(A, B, C, M, N, K, SA, WIDTH: tl.constexpr):
    # All rows of A are the same view. Reuse one reduction per column
    # across 32 output rows without materializing the expanded tensor.
    m = tl.program_id(0) * 32 + tl.arange(0, 32)
    n = tl.program_id(1) * 8 + tl.arange(0, 8)
    k = tl.arange(0, WIDTH)
    a = tl.load(A + k * SA, k < K, 0.0).to(tl.float32)
    b = tl.load(
        B + k[:, None] * N + n[None, :], (k[:, None] < K) & (n[None, :] < N), 0.0
    )
    value = tl.sum(a[:, None] * b.to(tl.float32), 0)
    tl.store(
        C + m[:, None] * N + n[None, :],
        value[None, :],
        (m[:, None] < M) & (n[None, :] < N),
    )


@triton.jit
def _gram(
    A,
    C,
    M: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
):
    # Enumerate the upper triangle in column order. Off-diagonal tiles
    # have a unique owner which also writes their transpose.
    pk = tl.program_id(1)
    pid = tl.program_id(0)
    y = ((tl.sqrt(8.0 * pid + 1) - 1) * 0.5).to(tl.int32)
    x = pid - y * (y + 1) // 2
    m = x * B + tl.arange(0, B)
    n = y * B + tl.arange(0, B)
    acc = tl.full((B, B), 0.0, tl.float32)
    for i in range(tl.cdiv(K, D * S)):
        k = (i * S + pk) * D + tl.arange(0, D)
        a = tl.load(
            A + m[:, None] + k[None, :] * M, (m[:, None] < M) & (k[None, :] < K), 0.0
        )
        b = tl.load(
            A + n[None, :] + k[:, None] * M, (n[None, :] < M) & (k[:, None] < K), 0.0
        )
        acc = tl.dot(a, b, acc)
    o = C + pk * M * M
    tl.store(o + m[:, None] * M + n[None, :], acc, (m[:, None] < M) & (n[None, :] < M))
    if x != y:
        tl.store(
            o + n[None, :] * M + m[:, None], acc, (m[:, None] < M) & (n[None, :] < M)
        )


def _tile(m, n, k, nt):
    """Return BM, BN, BK, K partitions and waves per CTA."""
    # A large grid already fills the device. Avoid a second pass over C.
    if m * n >= 256 * 1024:
        return 32, 32, 64, 1, 1
    # For long reductions amortize B traffic over the whole short axis.
    if m * n >= 64 * 1024:
        if nt:
            if k <= 1024:
                return 32, 32, 128, 1, 2
            return 64, 64, 128, 4, 4
        return 64, 64, 64, 8, 2
    # A ragged leading dimension inhibits vector loads. When both K and
    # N have tails, fan out one K tile per partition up to the 16 MiB
    # workspace limit. Use fewer waves when the row tile is also narrow.
    if k % 16:
        if m < 32:
            return 16, 16, 64, min(32, triton.cdiv(k, 64)), 1
        if n % 16:
            return 32, 64, 64, min(64, triton.cdiv(k, 64)), 4
        return 32, 64, 64, min(32, triton.cdiv(k, 128)), 2
    if min(m, n) < 16:
        return 16, 16, 128, min(64, triton.cdiv(k, 256)), 1
    if m < 32:
        return 16, 32, 64, 16, 1
    if k > 4096:
        return 32, 32 if nt else 64, 64, 16, 1 if nt else 2
    return 32, 32, 128, 16, 2


def launch_mm(a, b, c):
    m, k = a.shape
    n = b.shape[1]
    if not (b.is_contiguous() or b.stride() == (1, k)):
        return False
    if (
        a.is_contiguous()
        and b.stride(0) == 1
        and min(m, n) < 8
        and m * n <= 320
        and 512 <= k <= 16384
    ):
        cols = 2 if k > 4096 and n % 2 == 0 else 1
        _row_products[(n // cols, m)](
            a,
            b,
            c,
            n,
            k,
            min(4096, triton.next_power_of_2(k)),
            cols,
            num_warps=4,
            num_stages=2,
        )
        return True
    if (
        a.stride(0) == 0
        and a.stride(1) in (0, 1)
        and b.is_contiguous()
        and k <= 512
        and m * n <= 1024 * 1024
    ):
        _broadcast_rows[(triton.cdiv(m, 32), triton.cdiv(n, 8))](
            a,
            b,
            c,
            m,
            n,
            k,
            a.stride(1),
            triton.next_power_of_2(k),
            num_warps=2,
            num_stages=1,
        )
        return True
    gram = (
        m == n
        and m <= 8192
        and k <= 2048
        and a.stride() == (1, m)
        and b.stride() == (m, 1)
        and a.data_ptr() == b.data_ptr()
    )
    if gram:
        if m >= 512:
            bm, bk, splits, warps = 64, 32 if k <= 128 else 64, 1, 4
        elif k >= 512:
            bm, bk, splits, warps = 32, 64, 8, 1
        else:
            bm, bk, splits, warps = 16, 64 if k <= 64 else 128, 1, 1
    elif (
        a.is_contiguous()
        and b.stride() == (1, k)
        and min(m, n, k) >= 1024
        and m % 128 == n % 128 == k % 64 == 0
    ):
        # Full, two-dimensional output grids can reuse a larger tile.
        bm, bn, bk, splits, warps = 128, 128, 64, 1, 8
    elif (
        a.is_contiguous()
        and 2 <= m <= 256
        and 2 <= n <= 65536
        and 512 <= k <= 16384
        and m * n <= 1024 * 1024
    ):
        if launch_wave(a, b, c):
            return True
        bm, bn, bk, splits, warps = _tile(m, n, k, b.stride(0) == 1)
    else:
        return False
    if not gram:
        splits = min(splits, triton.cdiv(k, bk))
    work = (
        c
        if splits == 1
        else torch.empty((splits, m * n), device=a.device, dtype=torch.float32)
    )
    if gram:
        tiles = triton.cdiv(m, bm)
        _gram[(tiles * (tiles + 1) // 2, splits)](
            a, work, m, k, bm, bk, splits, num_warps=warps, num_stages=2
        )
    else:
        unroll = 4 if splits > 1 and k % (splits * bk) == 0 and bk >= 64 else 1
        grid = (splits, triton.cdiv(m, bm), triton.cdiv(n, bn))
        _partial_mm[grid](
            a,
            b,
            work,
            m,
            n,
            k,
            b.stride(0) == 1,
            bm,
            bn,
            bk,
            splits,
            unroll,
            num_warps=warps,
            num_stages=1 if unroll > 1 else 2,
            kpack=1 if bm == 128 else 2,
            schedule_hint="none" if unroll > 1 else "local-prefetch",
            optimize_epilogue=False,
        )
    if splits > 1:
        # Misaligned planes need one lane per element. On larger aligned
        # planes each lane can reduce four contiguous FP32 values.
        block = 1024 if m * n >= 64 * 1024 else 256
        post_warps = 4 if block == 1024 or m * n % 4 or gram else 1
        _reduce_partials[(triton.cdiv(m * n, block),)](
            work, c, m * n, splits, block, num_warps=post_warps, num_stages=1
        )
    return True


@triton.jit
def _paired_rows(A, B, C, K: tl.constexpr):
    # Reuse a vector fragment for two rows without a cross-wave reduction.
    pid = tl.program_id(0)
    x = tl.arange(0, 512)
    u = tl.full((512,), 0.0, tl.float32)
    v = tl.full((512,), 0.0, tl.float32)
    for i in tl.static_range(0, K, 512):
        k = i + x
        vec = tl.load(B + k).to(tl.float32)
        u += tl.load(A + pid * 2 * K + k).to(tl.float32) * vec
        v += tl.load(A + (pid * 2 + 1) * K + k).to(tl.float32) * vec
    tl.store(C + 2 * pid, tl.sum(u, 0))
    tl.store(C + 2 * pid + 1, tl.sum(v, 0))


@triton.jit
def _peel_mv(
    A,
    B,
    C,
    M: tl.constexpr,
    K: tl.constexpr,
    SA: tl.constexpr,
    SK: tl.constexpr,
    R: tl.constexpr,
    W: tl.constexpr,
    P: tl.constexpr,
):
    # Keep the short tail out of both the load mask and the main reduction.
    x = tl.program_id(0) * R + tl.arange(0, R)
    y = tl.arange(0, W)
    p = A + x[:, None] * SA + y[None, :] * SK
    acc = tl.full((R, W), 0.0, tl.float32)
    for i in tl.static_range(0, K // W * W, W):
        a = tl.load(p + i * SK, x[:, None] < M, 0.0)
        b = tl.load(B + y + i)
        acc += a.to(tl.float32) * b[None, :].to(tl.float32)
    v = tl.sum(acc, 1)
    z = tl.arange(0, P) + K // W * W
    u = tl.load(
        A + x[:, None] * SA + z[None, :] * SK, (x[:, None] < M) & (z[None, :] < K), 0.0
    )
    h = tl.load(B + z, z < K, 0.0)
    v += tl.sum(u.to(tl.float32) * h[None, :].to(tl.float32), 1)
    tl.store(C + x, v, x < M)


def launch_mv(a, b, c):
    m, k = a.shape
    if b.stride(0) != 1 or not 1024 <= k <= 8192:
        return False
    if (
        a.is_contiguous()
        and 256 <= m <= 2048
        and m % 2 == 0
        and k % 512 == 0
        and k <= 4096
    ):
        _paired_rows[(m // 2,)](a, b, c, k, num_warps=1, num_stages=1)
    elif k % 1024 and (a.is_contiguous() or (m <= 512 and a.stride() == (1, m))):
        r, w, warps = (1, 1024, 1) if a.is_contiguous() else (4, 1024, 8)
        _peel_mv[(triton.cdiv(m, r),)](
            a,
            b,
            c,
            m,
            k,
            *a.stride(),
            r,
            w,
            triton.next_power_of_2(k % w),
            num_warps=warps,
            num_stages=1,
        )
    else:
        return False
    return True
