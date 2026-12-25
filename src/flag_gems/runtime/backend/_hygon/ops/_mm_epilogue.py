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
from flag_gems.utils import libentry


@libentry()
@triton.jit
def _sum_mm_kernel(
    A,
    B,
    BIAS,
    OUT,
    ALPHA,
    BETA,
    BATCH: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    B_K: tl.constexpr,
    B_N: tl.constexpr,
    IM: tl.constexpr,
    IN: tl.constexpr,
    RELU: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    tm: tl.constexpr = (M + BM - 1) // BM
    tn: tl.constexpr = (N + BN - 1) // BN
    start = (pid // (GROUP * tn)) * GROUP
    height = tl.minimum(tm - start, GROUP)
    mi = start + (pid % (GROUP * tn)) % height
    ni = (pid % (GROUP * tn)) // height
    m = mi * BM + tl.arange(0, BM)
    n = ni * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    # Keep a single FP32 accumulator across the batch reduction. Only
    # the epilogue touches the bias or writes global output.
    # For short, low-precision products a second K tile hides the load
    # latency. Use the smaller live set for larger batched reductions.
    UNROLL: tl.constexpr = (
        2
        if (
            not RELU
            and A.dtype.element_ty != tl.float32
            and M <= 1024
            and N <= 1024
            and K % (2 * BK) == 0
        )
        else 1
    )
    # Unroll the two small FP32 products with a narrow output tile.
    SHORT: tl.constexpr = BM == 16 and BN == 32 and BATCH == 2
    for batch in tl.range(0, BATCH, loop_unroll_factor=2 if SHORT else 1):
        pa = A + batch * SA + m[:, None] * K + kk[None, :]
        pb = B + batch * SB + kk[:, None] * B_K + n[None, :] * B_N
        for k in tl.range(0, K, BK, loop_unroll_factor=2 if SHORT else UNROLL):
            if M % BM == 0 and N % BN == 0 and K % BK == 0:
                x = tl.load(pa)
                y = tl.load(pb)
            else:
                x = tl.load(pa, (m[:, None] < M) & (k + kk[None, :] < K), other=0.0)
                y = tl.load(pb, (k + kk[:, None] < K) & (n[None, :] < N), other=0.0)
            acc = tl.dot(x, y, acc=acc, input_precision="ieee")
            pa += BK
            pb += BK * B_K
    mask = (m[:, None] < M) & (n[None, :] < N)
    acc *= ALPHA
    if BETA != 0:
        bias = tl.load(BIAS + m[:, None] * IM + n[None, :] * IN, mask, other=0.0)
        acc += BETA * bias.to(tl.float32)
    if RELU:
        acc = tl.where(acc < 0, 0.0, acc)
    tl.store(OUT + m[:, None] * N + n[None, :], acc, mask)


def sum_mm_epilogue(bias, a, b, alpha, beta, relu, schedule=None):
    m, k = a.shape[-2:]
    n = b.shape[-1]
    batch = a.shape[0] if a.ndim == 3 else 1
    partial = bias.expand(m, n)
    out = a.new_empty((m, n))
    if schedule is None:
        tiles = triton.cdiv(m, 128) * triton.cdiv(n, 128)
        if tiles <= 16:
            schedule = (32, 32, 32, 2, 2)
        elif a.dtype == torch.float32:
            if tiles <= 64:
                schedule = (128, 64, 32, 4, 1)
            elif not relu and tiles <= 256:
                schedule = (64, 128, 32, 4, 2)
            else:
                schedule = (64, 64, 32, 4, 2)
        elif tiles <= 64:
            schedule = (128, 128, 64, 8, 2)
        else:
            schedule = (128, 128, 32 if relu else 64, 4, 2)
    bm, bn, bk, warps, stages = schedule
    with torch_device_fn.device(a.device):
        _sum_mm_kernel[(triton.cdiv(m, bm) * triton.cdiv(n, bn),)](
            a,
            b,
            partial,
            out,
            float(alpha),
            float(beta),
            batch,
            m,
            n,
            k,
            a.stride(0) if a.ndim == 3 else 0,
            b.stride(0) if b.ndim == 3 else 0,
            *b.stride()[-2:],
            *partial.stride(),
            relu,
            bm,
            bn,
            bk,
            8,
            num_warps=warps,
            num_stages=stages,
        )
    return out


@libentry()
@triton.jit
def _transpose_batch_kernel(
    X, Y, ROWS: tl.constexpr, COLS: tl.constexpr, TILE: tl.constexpr
):
    pid = tl.program_id(0)
    batch = pid // ((ROWS // TILE) * (COLS // TILE))
    row = (pid // (COLS // TILE) % (ROWS // TILE)) * TILE + tl.arange(0, TILE)
    col = (pid % (COLS // TILE)) * TILE + tl.arange(0, TILE)
    tile = tl.load(X + (batch * ROWS + row[:, None]) * COLS + col[None, :])
    tl.store(Y + (batch * COLS + col[:, None]) * ROWS + row[None, :], tl.trans(tile))


def transpose_batch(x, *, num_warps=4):
    """Transpose contiguous, 64-aligned matrices on the current device."""
    batch, rows, cols = x.shape
    out = x.new_empty((batch, cols, rows))
    _transpose_batch_kernel[(x.numel() // 4096,)](
        x, out, rows, cols, 64, num_warps=num_warps
    )
    return out
