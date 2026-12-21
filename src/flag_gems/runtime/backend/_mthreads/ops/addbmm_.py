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

from flag_gems.ops.addbmm import addbmm_ as _fallback
from flag_gems.runtime import torch_device_fn

from .mm import (
    TLE_MM_ON,
    TensorDescriptor,
    mm_fp32,
    mm_large_half,
    mm_persistent_tile,
    mm_persistent_tme_consumer,
    mm_tme,
    tle,
)

logger = logging.getLogger(__name__)


@triton.jit
def _produce(
    A,
    B,
    writer,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BATCH: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
    ROWS: tl.constexpr,
    START: tl.constexpr,
):
    i, j = mm_persistent_tile(tl.program_id(0), ROWS, N, BM, BN, GROUP)
    steps: tl.constexpr = (
        tl.cdiv(BATCH * (K // BK), ROWS // BM) if START else BATCH * (K // BK)
    )
    for step in range(steps):
        # The B descriptor zero-pads the final partial range.
        pos = i * steps + step if START else step
        batch = (pos // (K // BK)) % BATCH
        col = pos % (K // BK) * BK
        slot = writer.acquire(step)
        tle.gpu.copy(
            A,
            slot.a,
            (BM, BK),
            (batch * M + (START if START else i * BM), col),
            cache_policy=tle.gpu.mthreads.TMECachePolicy(
                inner="normal",
                outer="normal" if ROWS != M and A.dtype == tl.bfloat16 else "persist",
            ),
        )
        tle.gpu.copy(
            B,
            slot.b,
            (BK, BN),
            (pos * BK, j * BN),
            cache_policy=tle.gpu.mthreads.TMECachePolicy(
                inner="normal", outer="normal"
            ),
        )
        writer.commit(step)


@triton.jit
def _batch_mm(
    A,
    B,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BATCH: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    STAGES: tl.constexpr,
    GROUP: tl.constexpr,
    ROWS: tl.constexpr,
    START: tl.constexpr,
):
    a = tle.gpu.alloc((STAGES, BM, BK), A.dtype)
    b = tle.gpu.alloc((STAGES, BK, BN), B.dtype)
    pipe = tle.pipe(capacity=STAGES, a=a, b=b)
    tle.gpu.warp_specialize(
        (
            (
                mm_persistent_tme_consumer,
                (
                    C,
                    pipe.reader(),
                    ROWS,
                    N,
                    tl.cdiv(BATCH * (K // BK), ROWS // BM) * BK if START else K * BATCH,
                    BM,
                    BN,
                    BK,
                    STAGES,
                    False,
                    GROUP,
                    (tl.cdiv(ROWS, BM)) * (N // BN),
                    0,
                ),
            ),
            (
                _produce,
                (A, B, pipe.writer(), M, N, K, BATCH, BM, BN, BK, GROUP, ROWS, START),
            ),
        ),
        (4,),
        (64,),
    )


def _direct(a, b, out, bm, bn, bk, stages, group, rows=None, start=0):
    batch, m, k = a.shape
    if rows is None:
        rows = m
    n = b.shape[-1]
    ad = TensorDescriptor.from_tensor(a.view(batch * m, k), [bm, bk])
    bd = TensorDescriptor.from_tensor(b.view(batch * k, n), [bk, bn])
    _batch_mm[(triton.cdiv(rows, bm) * (n // bn),)](
        ad,
        bd,
        out,
        m,
        n,
        k,
        batch,
        bm,
        bn,
        bk,
        stages,
        group,
        rows,
        start,
        num_warps=16,
        num_stages=1,
        enable_backend_opt=True,
    )


@triton.jit
def _batch_vector(A, B, Out, M: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    batch = row // M
    acc = tl.zeros((BLOCK,), tl.float32)
    for i in range(tl.cdiv(K, BLOCK)):
        col = i * BLOCK + tl.arange(0, BLOCK)
        a = tl.load(A + row.to(tl.int64) * K + col, col < K, 0.0).to(tl.float32)
        b = tl.load(B + batch.to(tl.int64) * K + col, col < K, 0.0).to(tl.float32)
        acc = tl.fma(a, b, acc)
    tl.store(Out + row, tl.sum(acc, 0))


@triton.jit
def _small(
    A,
    B,
    X,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BATCH: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    part = tl.program_id(2)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in tl.range(
        BATCH * K // (BK * SPLIT), loop_unroll_factor=6 if SPLIT == 1 else 1
    ):
        start = (i * SPLIT + part) * BK
        kk = start + tl.arange(0, BK)
        offsets = (start // K * M + rows[:, None]) * K + kk[None, :] % K
        a = tl.load(A + offsets, rows[:, None] < M, 0.0)
        b = tl.load(B + kk[:, None] * N + cols[None, :])
        acc = tl.dot(
            a,
            b,
            acc,
            input_precision="tf32x3" if A.dtype.element_ty == tl.float32 else "ieee",
        )
    ptr = X + (part * M + rows[:, None]) * N + cols[None, :]
    if SPLIT == 1:
        acc += tl.load(ptr, rows[:, None] < M, 0.0)
    tl.store(ptr, acc, rows[:, None] < M)


@triton.jit
def _pack_left(
    A, Packed, M: tl.constexpr, B: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(1)
    batch = row // M
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    dst = (row % M * B + batch) * K
    tl.store(
        Packed + dst + col,
        tl.load(A + row.to(tl.int64) * K + col, col < K, 0.0),
        col < K,
    )


@triton.jit
def _finish(X, Product, Count, GROUPS: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < Count
    acc = tl.load(Product + idx, mask, 0.0)
    for group in tl.static_range(1, GROUPS):
        acc += tl.load(Product + group * Count.to(tl.int64) + idx, mask, 0.0)
    tl.store(X + idx, acc + tl.load(X + idx, mask, 0.0), mask)


def _large_half(bias, batch1, batch2):
    b, m, k = batch1.shape
    n = batch2.shape[2]
    if (
        b == 2
        and m == n == k == 4096
        and torch.musa.get_device_properties(bias.device.index).multi_processor_count
        == 60
    ):
        # Four full waves on 60 SMs. Split the last tile row across three K ranges.
        main = m - 256
        parts = bias.new_empty((main + 3 * 256, n), dtype=torch.float32)
        _direct(batch1, batch2, parts, 256, 256, 64, 3, 2, main)
        _direct(batch1, batch2, parts[main:], 256, 256, 64, 3, 2, 3 * 256, main)
        _finish[(main * n // 1024,)](bias, parts, main * n, 1, 1024)
        _finish[(256 * n // 1024,)](bias[main:], parts[main:], 256 * n, 3, 1024)
        return bias
    # Limit the length of each FP32 accumulation for very deep products.
    chunks = b if k > 65536 else 1
    parts = bias.new_empty((chunks, m, n), dtype=torch.float32)
    if n == 512:
        config = (256, 128, 64, 4, 1)
    elif m * n <= 2048**2 and m % 128 == 0:
        config = (128, 256, 64, 4, 4)
    else:
        config = (256, 256, 64, 3, 2)
    step = b // chunks
    for i in range(chunks):
        start = i * step
        end = start + step
        _direct(batch1[start:end], batch2[start:end], parts[i], *config)
    _finish[(triton.cdiv(m * n, 1024),)](bias, parts, m * n, chunks, 1024)
    return bias


def addbmm_(bias, batch1, batch2, beta=1.0, alpha=1.0):
    logger.debug("GEMS_MTHREADS ADDBMM_")
    if batch1.ndim != 3 or batch2.ndim != 3:
        return _fallback(bias, batch1, batch2, beta, alpha)
    b, m, k = batch1.shape
    if batch2.shape[0] != b:
        raise RuntimeError("batch1 and batch2 must have the same batch size")
    n = batch2.shape[2]
    if not (
        alpha == beta == 1
        and b in (2, 4, 8, 16)
        and batch2.shape[1] == k
        and bias.shape == (m, n)
        and bias.dtype == batch1.dtype == batch2.dtype
        and bias.device == batch1.device == batch2.device
        and bias.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and bias.is_contiguous()
        and batch1.is_contiguous()
        and batch2.is_contiguous()
        and batch1.data_ptr() % 16 == batch2.data_ptr() % 16 == 0
        and m > 0
        and k >= 256
        and k % 128 == 0
        and (n == 1 or (n >= 256 and n % 64 == 0))
        and TLE_MM_ON
    ):
        return _fallback(bias, batch1, batch2, beta, alpha)

    if n == 1:
        if b * m >= 2**31 or k >= 2**31:
            return _fallback(bias, batch1, batch2, beta, alpha)
        with torch_device_fn.device(bias.device):
            parts = bias.new_empty((b, m), dtype=torch.float32)
            _batch_vector[(b * m,)](
                batch1, batch2, parts, m, k, 2048, num_warps=4, num_stages=1
            )
            _finish[(triton.cdiv(m, 1024),)](bias, parts, m, b, 1024)
            return bias

    # Group batches to keep matrix offsets in the signed 32-bit range.
    size = 1 if bias.dtype == torch.float32 and k > 65536 else b
    while size > 1 and (
        size * k * max(m, n) >= 2**31
        or size * m > 65535
        or (bias.dtype == torch.float32 and m * n > 2**22 and size * k > 32768)
    ):
        size //= 2
    groups = b // size
    depth = size * k
    if (
        max(depth * max(m, n), m * n) >= 2**31
        or size * m > 65535
        or (bias.dtype == torch.float32 and m > 256 and depth > 32768 and m * n > 2**22)
    ):
        return _fallback(bias, batch1, batch2, beta, alpha)
    with torch_device_fn.device(bias.device):
        half = bias.dtype != torch.float32
        if (
            half
            and b == 2
            and m == n == k == 384
            and not any(torch._C._overlaps(bias, t) for t in (batch1, batch2))
        ):
            _small[(m // 32, n // 64, 1)](
                batch1,
                batch2,
                bias,
                m,
                n,
                k,
                b,
                32,
                64,
                128,
                1,
                num_warps=8,
                num_stages=2,
            )
            return bias
        if (
            not half
            and m <= 8
            and (n <= 1024 or (n == 4096 and k >= 8192))
            and b * k % 512 == 0
            and size == b
        ):
            bn = 64 if n == 4096 else 32
            parts = bias.new_empty((32, m, n), dtype=torch.float32)
            _small[(1, n // bn, 32)](
                batch1,
                batch2,
                parts,
                m,
                n,
                k,
                b,
                16,
                bn,
                16,
                32,
                num_warps=2,
                num_stages=2,
            )
            _finish[(triton.cdiv(m * n, 128),)](bias, parts, m * n, 32, 128)
            return bias
        if half and m >= 1024 and n % 256 == 0 and b * k < 2**31 and b * m < 2**31:
            return _large_half(bias, batch1, batch2)
        products = bias.new_empty((groups, m, n), dtype=torch.float32)
        if m > 1 and size > 1:
            left = bias.new_empty((m, depth))
        for group in range(groups):
            start = group * size
            a = batch1[start : start + size]
            right = batch2[start : start + size].view(depth, n)
            if m == 1 or size == 1:
                left = a.view(m, depth)
            else:
                _pack_left[(triton.cdiv(k, 1024), size * m)](a, left, m, size, k, 1024)
            out = products[group]
            if bias.dtype == torch.float32:
                mm_fp32(left, right, out)
            elif m <= 256:
                mm_tme(left, right, out)
            else:
                mm_large_half(left, right, m, n, depth, False, out)
        _finish[(triton.cdiv(m * n, 1024),)](bias, products, m * n, groups, 1024)
    return bias
