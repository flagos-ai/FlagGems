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

import builtins
import functools
import logging
import math
import os

import torch
import triton
import triton.language as tl

# from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry, tl_extra_shim
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)
pow = tl_extra_shim.pow


def heur_block_m(args):
    return triton.next_power_of_2(triton.cdiv(args["M"], 12))


def heur_block_n(args):
    # TritonXPU accepts `tl.arange(0, W)` for a NON power-of-two W but silently
    # MIS-LOWERS it: trailing lanes are dropped from the tile and, for
    # BLOCK_M > 1, the row pitch inside the [BLOCK_M, W] tile is wrong so lanes
    # are attributed to the neighbouring row.  Measured on XPU 4 (2026-08-29,
    # harness/results/functional/l2_norm_masked_tail_xpu4_20260829):
    #   W=127  -> 126 lanes summed        W=997  -> 992 (BLOCK_M=1) / 872-875
    #   W=1009 -> 1008                    W=1789 -> 1764-1677
    #   W=6000 -> 5922                    W=513  -> 448-455 (BLOCK_M=128)
    # e.g. (997, 997) dim=1 was off by maxrel 0.13-0.22 for ord=2 and 1.4e3 for
    # ord=-inf, on every dtype, with no error reported.
    # Power-of-two widths (64..8192) are exact, INCLUDING the masked column
    # tail (`cols < N`) -- both over-wide single tiles (1024 over N=997) and
    # multi-iteration tiles (512 over N=997) match the CPU fp32 reference to
    # ~2e-7.  So force a power-of-two width:
    #   * N >= 64  -> round DOWN (the accumulator tile never grows, and the
    #     column loop needs at most 2 iterations).
    #   * N <  64  -> round UP (rounding down would land on the 1..32 widths
    #     that are a separate documented XPU mis-lowering; rounding up costs
    #     < 2x on an already tiny tile).  Do NOT floor this at 64: for
    #     N == 1 with M == 10000 a [1024, 64] fp16 tile fails to compile
    #     ("size mismatch when packing elements for LLVM struct",
    #     PassManager::run failed) -- measured on the official
    #     benchmark/test_norm.py -m norm_scalaropt_dim (10000, 1) cell.
    n = builtins.min(args["N"], 8192)
    w = 1 << (int(n).bit_length() - 1)
    if w == n:
        return w
    return w << 1 if n < 64 else w


@libentry()
@triton.jit
def zero_workspace_kernel(X, BLOCK_SIZE: tl.constexpr):
    offsets = tl.arange(0, BLOCK_SIZE)
    tl.store(X + offsets, 0.0)


@libentry()
@triton.jit
def zero_scalar_kernel(Out):
    tl.store(Out, 0.0)


@libentry()
# @triton.autotune(configs=runtime.get_tuned_config("vector_norm"), key=["M", "N"])
@triton.heuristics(
    {
        "BLOCK_M": heur_block_m,
        "BLOCK_N": heur_block_n,
    }
)
@triton.jit
def l2_norm_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = ext.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    X = X + pid * N
    Out = Out + pid
    row_mask = pid < M

    _sum = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        col_mask = cols < N
        mask = row_mask and col_mask

        a = tl.load(X + cols, mask, other=0.0).to(tl.float32)
        _sum += a * a
    sum = tl.sum(_sum, axis=1)

    out = tl.sqrt(sum)[:, None]
    tl.store(Out, out, row_mask)


@libentry()
@triton.jit
def l2_norm_kernel_1(
    X, Mid, M, BLOCK_SIZE: tl.constexpr, buffer_size_limit: tl.constexpr
):
    pid = ext.program_id(0).to(tl.int64)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    X = X + offset
    Mid = Mid + pid
    mask = offset < M

    x = tl.load(X, mask=mask, other=0.0).to(tl.float32)
    mid = tl.sum(x * x)
    tl.store(Mid, mid)


@libentry()
@triton.jit
def l2_norm_tail_kernel(
    X,
    Mid,
    TAIL_OFFSET: tl.constexpr,
    TAIL_SIZE: tl.constexpr,
    MID_INDEX: tl.constexpr,
    buffer_size_limit: tl.constexpr,
):
    total = 0.0
    full_size = (TAIL_SIZE // 8) * 8
    for offset in tl.range(0, full_size, 8):
        values = tl.load(X + TAIL_OFFSET + offset + tl.arange(0, 8)).to(tl.float32)
        total += tl.sum(values * values)
    for offset in tl.static_range(TAIL_SIZE % 8):
        value = tl.load(X + TAIL_OFFSET + full_size + offset).to(tl.float32)
        total += value * value
    tl.store(Mid + MID_INDEX, total)


@libentry()
@triton.jit
def l2_norm_kernel_2(
    Mid, Out, MID_SIZE, BLOCK_MID: tl.constexpr, buffer_size_limit: tl.constexpr
):
    offset = tl.arange(0, BLOCK_MID)
    Mid = Mid + offset
    mask = offset < MID_SIZE
    mid = tl.load(Mid, mask=mask, other=0.0).to(tl.float32)
    out = tl.sqrt(tl.sum(mid))
    tl.store(Out, out)


@libentry()
# @triton.autotune(configs=runtime.get_tuned_config("vector_norm"), key=["M", "N"])
@triton.heuristics(
    {
        "BLOCK_M": heur_block_m,
        "BLOCK_N": heur_block_n,
    }
)
@triton.jit
def max_norm_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = ext.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    X = X + pid * N
    Out = Out + pid
    row_mask = pid < M

    _max = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        col_mask = cols < N
        mask = row_mask and col_mask

        a = tl.load(X + cols, mask, other=0.0).to(tl.float32)
        _max = tl.maximum(tl.abs(a), _max)

    max = tl.max(_max, axis=1)
    out = max[:, None]
    tl.store(Out, out, row_mask)


@libentry()
@triton.jit
def max_norm_kernel_1(
    X, Mid, M, BLOCK_SIZE: tl.constexpr, buffer_size_limit: tl.constexpr
):
    pid = ext.program_id(0).to(tl.int64)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    X = X + offset
    Mid = Mid + pid
    mask = offset < M

    x = tl.load(X, mask=mask, other=0.0).to(tl.float32)
    mid = tl.max(tl.abs(x))
    tl.store(Mid, mid)


@libentry()
@triton.jit
def max_norm_kernel_2(
    Mid, Out, MID_SIZE, BLOCK_MID: tl.constexpr, buffer_size_limit: tl.constexpr
):
    offset = tl.arange(0, BLOCK_MID)
    Mid = Mid + offset
    mask = offset < MID_SIZE
    mid = tl.load(Mid, mask=mask, other=0.0).to(tl.float32)
    out = tl.max(mid)
    tl.store(Out, out)


@libentry()
# @triton.autotune(configs=runtime.get_tuned_config("vector_norm"), key=["M", "N"])
@triton.heuristics(
    {
        "BLOCK_M": heur_block_m,
        "BLOCK_N": heur_block_n,
    }
)
@triton.jit
def min_norm_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = ext.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    X = X + pid * N
    Out = Out + pid
    row_mask = pid < M

    _min = tl.full([BLOCK_M, BLOCK_N], value=float("inf"), dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        col_mask = cols < N
        mask = row_mask and col_mask

        a = tl.load(X + cols, mask, other=float("inf")).to(tl.float32)
        _min = tl.minimum(tl.abs(a), _min)

    min = tl.min(_min, axis=1)
    out = min[:, None]
    tl.store(Out, out, row_mask)


@libentry()
@triton.jit
def min_norm_kernel_1(
    X, Mid, M, BLOCK_SIZE: tl.constexpr, buffer_size_limit: tl.constexpr
):
    pid = ext.program_id(0).to(tl.int64)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    X = X + offset
    Mid = Mid + pid
    mask = offset < M

    x = tl.load(X, mask=mask, other=float("inf")).to(tl.float32)
    mid = tl.min(tl.abs(x))
    tl.store(Mid, mid)


@libentry()
@triton.jit
def min_norm_kernel_2(
    Mid, Out, MID_SIZE, BLOCK_MID: tl.constexpr, buffer_size_limit: tl.constexpr
):
    offset = tl.arange(0, BLOCK_MID)
    Mid = Mid + offset
    mask = offset < MID_SIZE
    mid = tl.load(Mid, mask=mask, other=float("inf")).to(tl.float32)
    out = tl.min(mid)
    tl.store(Out, out)


@libentry()
# @triton.autotune(configs=runtime.get_tuned_config("vector_norm"), key=["M", "N"])
@triton.heuristics(
    {
        "BLOCK_M": heur_block_m,
        "BLOCK_N": heur_block_n,
    }
)
@triton.jit
def l0_norm_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = ext.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    X = X + pid * N
    Out = Out + pid
    row_mask = pid < M

    _sum = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        col_mask = cols < N
        mask = row_mask and col_mask

        a = tl.load(X + cols, mask, other=0).to(tl.float32)
        _sum += tl.where(a != 0, 1, 0)
    sum = tl.sum(_sum, axis=1)
    out = sum[:, None]
    tl.store(Out, out, row_mask)


@libentry()
@triton.jit
def l0_norm_kernel_1(
    X, Mid, M, BLOCK_SIZE: tl.constexpr, buffer_size_limit: tl.constexpr
):
    pid = ext.program_id(0).to(tl.int64)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    X = X + offset
    Mid = Mid + pid
    mask = offset < M

    x = tl.load(X, mask=mask, other=0.0).to(tl.float32)
    cnt = (x != 0).to(tl.float32)
    mid = tl.sum(cnt)
    tl.store(Mid, mid)


@libentry()
@triton.jit
def l0_norm_tail_kernel(
    X,
    Mid,
    TAIL_OFFSET: tl.constexpr,
    TAIL_SIZE: tl.constexpr,
    MID_INDEX: tl.constexpr,
    buffer_size_limit: tl.constexpr,
):
    total = 0.0
    full_size = (TAIL_SIZE // 8) * 8
    for offset in tl.range(0, full_size, 8):
        values = tl.load(X + TAIL_OFFSET + offset + tl.arange(0, 8)).to(tl.float32)
        total += tl.sum((values != 0).to(tl.float32))
    for offset in tl.static_range(TAIL_SIZE % 8):
        value = tl.load(X + TAIL_OFFSET + full_size + offset).to(tl.float32)
        total += (value != 0).to(tl.float32)
    tl.store(Mid + MID_INDEX, total)


@libentry()
@triton.jit
def l0_norm_kernel_2(
    Mid, Out, MID_SIZE, BLOCK_MID: tl.constexpr, buffer_size_limit: tl.constexpr
):
    offset = tl.arange(0, BLOCK_MID)
    Mid = Mid + offset
    mask = offset < MID_SIZE
    mid = tl.load(Mid, mask=mask, other=0.0).to(tl.float32)
    out = tl.sum(mid)
    tl.store(Out, out)


@libentry()
# @triton.autotune(configs=runtime.get_tuned_config("vector_norm"), key=["M", "N"])
@triton.heuristics(
    {
        "BLOCK_M": heur_block_m,
        "BLOCK_N": heur_block_n,
    }
)
@triton.jit(do_not_specialize=["ord"])
def v_norm_kernel(
    X,
    Out,
    M,
    N,
    ord,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NEG2: tl.constexpr = False,
):
    ord = ord.to(tl.float32)
    pid = ext.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    X = X + pid * N
    Out = Out + pid
    row_mask = pid < M

    _sum = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        col_mask = cols < N
        mask = row_mask and col_mask

        a = tl.load(X + cols, mask, other=0.0).to(tl.float32)
        if NEG2:
            # ord == -2: pow(x, -2) collapses large fp32 sums to 0 on this
            # backend; use the reciprocal-square form and gate the masked tail.
            # The host sets NEG2 with `ord == -2`, which is also true for
            # ord == -2.0 (Python numeric equality), so both forms share this
            # mathematically identical path: (sum x^-2)^(-1/2) == 1/sqrt(sum).
            _sum += tl.where(mask, 1.0 / (a * a), 0.0)
        else:
            # Masked columns load as 0.0; for a negative order pow(0, ord) is
            # +inf and would poison the row sum, so exclude them explicitly.
            _sum += tl.where(mask, pow(tl.abs(a), ord), 0.0)
    sum = tl.sum(_sum, axis=1)
    if NEG2:
        out = 1.0 / tl.sqrt(sum)
    else:
        out = pow(sum, 1 / ord)
    out = out[:, None]
    tl.store(Out, out, row_mask)


@libentry()
@triton.jit(do_not_specialize=["ord"])
def l1_norm_kernel_1(
    X, Mid, ord, M, BLOCK_SIZE: tl.constexpr, buffer_size_limit: tl.constexpr
):
    ord = ord.to(tl.float32)
    pid = ext.program_id(0).to(tl.int64)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    X = X + offset
    Mid = Mid + pid
    mask = offset < M

    x = tl.load(X, mask=mask, other=0.0).to(tl.float32)
    mid = tl.sum(pow(tl.abs(x), ord))
    tl.store(Mid, mid)


@libentry()
@triton.jit(do_not_specialize=["ord"])
def l1_norm_tail_kernel(
    X,
    Mid,
    ord,
    TAIL_OFFSET: tl.constexpr,
    TAIL_SIZE: tl.constexpr,
    MID_INDEX: tl.constexpr,
    buffer_size_limit: tl.constexpr,
):
    ord = ord.to(tl.float32)
    total = 0.0
    full_size = (TAIL_SIZE // 8) * 8
    for offset in tl.range(0, full_size, 8):
        values = tl.load(X + TAIL_OFFSET + offset + tl.arange(0, 8)).to(tl.float32)
        total += tl.sum(pow(tl.abs(values), ord))
    for offset in tl.static_range(TAIL_SIZE % 8):
        value = tl.load(X + TAIL_OFFSET + full_size + offset).to(tl.float32)
        total += pow(tl.abs(value), ord)
    tl.store(Mid + MID_INDEX, total)


@libentry()
@triton.jit(do_not_specialize=["ord"])
def l1_norm_kernel_2(
    Mid, Out, ord, MID_SIZE, BLOCK_MID: tl.constexpr, buffer_size_limit: tl.constexpr
):
    ord = ord.to(tl.float32)
    offset = tl.arange(0, BLOCK_MID)
    Mid = Mid + offset
    mask = offset < MID_SIZE
    mid = tl.load(Mid, mask=mask, other=0.0).to(tl.float32)
    out = pow(tl.sum(mid), 1 / ord)
    tl.store(Out, out)


@libentry()
@triton.jit
def l1_norm_rows_kernel_1(
    X,
    Mid,
    M,
    N,
    MID_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    buffer_size_limit: tl.constexpr,
):
    pid = ext.program_id(0).to(tl.int64)
    row = pid // MID_SIZE
    chunk = pid % MID_SIZE
    offsets = chunk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    values = tl.load(
        X + row * N + offsets,
        mask=(row < M) & (offsets < N),
        other=0.0,
    ).to(tl.float32)
    tl.store(Mid + row * MID_SIZE + chunk, tl.sum(tl.abs(values)), mask=row < M)


@libentry()
@triton.jit
def l1_norm_rows_tail_kernel(
    X,
    Mid,
    M,
    N,
    MID_SIZE: tl.constexpr,
    TAIL_OFFSET: tl.constexpr,
    TAIL_SIZE: tl.constexpr,
    buffer_size_limit: tl.constexpr,
):
    row = ext.program_id(0).to(tl.int64)
    total = 0.0
    full_size = (TAIL_SIZE // 8) * 8
    for offset in tl.range(0, full_size, 8):
        values = tl.load(X + row * N + TAIL_OFFSET + offset + tl.arange(0, 8)).to(
            tl.float32
        )
        total += tl.sum(tl.abs(values))
    for offset in tl.static_range(TAIL_SIZE % 8):
        value = tl.load(X + row * N + TAIL_OFFSET + full_size + offset).to(tl.float32)
        total += tl.abs(value)
    tl.store(Mid + row * MID_SIZE + MID_SIZE - 1, total, mask=row < M)


@libentry()
@triton.jit
def l1_norm_rows_kernel_2(
    Mid,
    Next,
    M,
    MID_SIZE: tl.constexpr,
    NEXT_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    buffer_size_limit: tl.constexpr,
):
    pid = ext.program_id(0).to(tl.int64)
    row = pid // NEXT_SIZE
    chunk = pid % NEXT_SIZE
    offsets = chunk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    partial = tl.load(
        Mid + row * MID_SIZE + offsets,
        mask=(row < M) & (offsets < MID_SIZE),
        other=0.0,
    ).to(tl.float32)
    tl.store(Next + row * NEXT_SIZE + chunk, tl.sum(partial), mask=row < M)


@libentry()
@triton.jit
def l1_norm_rows_reduce_tail_kernel(
    Mid,
    Next,
    M,
    MID_SIZE: tl.constexpr,
    NEXT_SIZE: tl.constexpr,
    TAIL_OFFSET: tl.constexpr,
    TAIL_SIZE: tl.constexpr,
    buffer_size_limit: tl.constexpr,
):
    row = ext.program_id(0).to(tl.int64)
    total = 0.0
    full_size = (TAIL_SIZE // 8) * 8
    for offset in tl.range(0, full_size, 8):
        values = tl.load(
            Mid + row * MID_SIZE + TAIL_OFFSET + offset + tl.arange(0, 8)
        ).to(tl.float32)
        total += tl.sum(values)
    for offset in tl.static_range(TAIL_SIZE % 8):
        total += tl.load(Mid + row * MID_SIZE + TAIL_OFFSET + full_size + offset).to(
            tl.float32
        )
    tl.store(Next + row * NEXT_SIZE + NEXT_SIZE - 1, total, mask=row < M)


@libentry()
@triton.jit
def l1_norm_rows_kernel_3(
    Next,
    Out,
    M,
    NEXT_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    buffer_size_limit: tl.constexpr,
):
    row = ext.program_id(0).to(tl.int64)
    total = 0.0
    full_size = (NEXT_SIZE // 8) * 8
    for offset in tl.range(0, full_size, 8):
        values = tl.load(Next + row * NEXT_SIZE + offset + tl.arange(0, 8)).to(
            tl.float32
        )
        total += tl.sum(values)
    for offset in tl.static_range(NEXT_SIZE % 8):
        total += tl.load(Next + row * NEXT_SIZE + full_size + offset).to(tl.float32)
    tl.store(Out + row, total, mask=row < M)


# ---------------------------------------------------------------------------
# Flat L2-norm fast path (ord == 2, dim == all dims; the entry the official
# norm / linalg_vector_norm benchmarks hit).
#
# The legacy path launches one tl.sum program per MID_SIZE chunk plus
# zero-workspace + masked tail + final kernels. This path keeps the same
# proven 1D chunk-reduce (each program reduces exactly one chunk of
# _L2_BLOCK lanes with a single tl.sum -- 8192 plain, the documented
# XPU-safe lane count without buffer_size_limit) but removes every masked
# load (chunks are only launched for exact multiples of the block; the
# non-divisible remainder is accumulated by an exact unmasked tail kernel)
# and drops the zero-workspace pad. All accumulation is fp32; the sqrt
# result is cast to x.dtype on store. NaN and +-inf propagate like the
# legacy sum-of-squares path (NaN stays NaN; inf -> inf), which matches
# torch.norm on CPU and the device for the finite matrices exercised by
# the accuracy tests.
_L2_BLOCK = 8192  # tl.sum-safe plain lane count (stage 2+)
_L2_BLOCK_WIDE = 32768  # stage-1 blocks for big tensors (needs buffer_size_limit=2048)
_L2_SMALL_LIMIT = _L2_BLOCK
_L2_VEC = 512  # lanes per loop iteration in the small/tail/final kernels


def _l2_pick(m, cap=8192, floor=2):
    """Pick the VEC lane count for a chunked accumulate kernel over exactly m
    lanes. The XPU backend only accepts ONE tl.sum width per kernel (mixed
    widths fail in TritonXPULegalize) and scalar loop iterations are ~0.4us
    each, so the sweet spot minimizes iters = m // VEC + m % VEC over
    VEC in pow2 [floor, cap]; the caller then launches one kernel whose
    scalar remainder is <= floor - 1 lanes."""
    best, best_score = floor, 1 << 62
    v = floor
    while v <= cap:
        score = m // v + m % v
        if score < best_score:
            best, best_score = v, score
        v <<= 1
    return best


def _l2_pick2(m, p, cap=8192, floor=2):
    """VEC for the merged tail+final kernel: minimize total iterations over
    m tail lanes (fp32 accumulator) plus p partial lanes (fp64 accumulator)."""
    best, best_score = floor, 1 << 62
    v = floor
    while v <= cap:
        score = m // v + m % v + p // v + p % v
        if score < best_score:
            best, best_score = v, score
        v <<= 1
    return best


# Only merge the stage-1 tail with the final kernel when the number of earlier
# partials is small; otherwise the merged kernel's per-partial fp64 scalar
# loops dominate and the split path stays faster (measured on XPU).
_L2_MERGE_PREV_MAX = 8


@libentry()
@triton.jit
def _l2_flat_small_kernel(X, Out, N, VEC: tl.constexpr):
    """Exact unmasked sum-of-squares over 0 < N <= _L2_SMALL_LIMIT: VEC-wide
    chunks plus a scalar tail for the remainder (two dynamic loops; the
    three-loop and static-unroll variants fail to compile on this XPU)."""
    total = tl.zeros((), dtype=tl.float32)
    full = (N // VEC) * VEC
    for off in tl.range(0, full, VEC):
        v = tl.load(X + off + tl.arange(0, VEC)).to(tl.float32)
        total += tl.sum(v * v)
    for off in tl.range(0, N - full):
        v = tl.load(X + full + off).to(tl.float32)
        total += v * v
    tl.store(Out, tl.sqrt(total))


@libentry()
@triton.jit
def _l2_flat_tail_kernel(X, Out, TAIL_N, SQUARED: tl.constexpr, VEC: tl.constexpr):
    """Exact unmasked chunk accumulation (squares when SQUARED); callers pass
    a VIEW starting at the tail so the pointer stays affine; VEC chunks plus
    a scalar tail for the remainder (the compilable two-loop shape)."""
    total = tl.zeros((), dtype=tl.float32)
    full = (TAIL_N // VEC) * VEC
    for off in tl.range(0, full, VEC):
        v = tl.load(X + off + tl.arange(0, VEC)).to(tl.float32)
        if SQUARED:
            v = v * v
        total += tl.sum(v)
    for off in tl.range(0, TAIL_N - full):
        v = tl.load(X + full + off).to(tl.float32)
        if SQUARED:
            v = v * v
        total += v
    tl.store(Out, total)


@libentry()
@triton.jit
def _l2_flat_blk_kernel(
    X,
    Partial,
    BLOCK: tl.constexpr,
    SQUARED: tl.constexpr,
    buffer_size_limit: tl.constexpr,
):
    """One fp32 partial per contiguous BLOCK-lane chunk of the flat input.
    Masks-free: every lane is in-bounds, the pointer stays affine
    (X + pid * BLOCK + arange), and the tl.sum lane count is a safe size
    (8192 plain / 32768 w/ bsl=2048)."""
    pid = ext.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(X + offs).to(tl.float32)
    if SQUARED:
        v = v * v
    tl.store(Partial + pid, tl.sum(v))


@libentry()
@triton.jit
def _l2_flat_final_kernel(Partial, Out, N, VEC: tl.constexpr):
    """Sum <= 8192 fp32 partials in fp64 and sqrt into Out. The fp64
    accumulation keeps the final rounding far below one output ulp for all
    supported input dtypes, matching torch's result to within the rounding
    of the output dtype (the fp32 mid-array rounding is ~1e-7 relative)."""
    total = tl.zeros((), dtype=tl.float64)
    full = (N // VEC) * VEC
    for off in tl.range(0, full, VEC):
        total += tl.sum(tl.load(Partial + off + tl.arange(0, VEC)).to(tl.float64))
    for off in tl.range(0, N - full):
        total += tl.load(Partial + full + off).to(tl.float64)
    # The fp64 sqrt intrinsic is not linked on this backend (ld.lld:
    # undefined symbol sqrt); the fp32 sqrt adds < 1 ulp of fp32 error.
    tl.store(Out, tl.sqrt(total.to(tl.float32)))


@libentry()
@triton.jit
def _l2_flat_merge_tail_final_kernel(
    X,
    Partial,
    Out,
    TAIL_N,
    MID_PREV: tl.constexpr,
    SQUARED: tl.constexpr,
    VEC: tl.constexpr,
):
    """Fused stage-1 tail + final accumulate: adds the fp32 tail sum to the
    earlier fp32 partials (fp64), then sqrt into Out, in ONE launch. Exact
    and unmasked: the tail is processed in VEC-wide chunks plus the scalar
    remainder; both loops use the single VEC tl.sum width the XPU backend
    accepts. Only used when MID_PREV (partial count) is small."""
    total = tl.zeros((), dtype=tl.float32)
    full = (TAIL_N // VEC) * VEC
    for off in tl.range(0, full, VEC):
        v = tl.load(X + off + tl.arange(0, VEC)).to(tl.float32)
        if SQUARED:
            v = v * v
        total += tl.sum(v)
    for off in tl.range(0, TAIL_N - full):
        v = tl.load(X + full + off).to(tl.float32)
        if SQUARED:
            v = v * v
        total += v
    ft = total.to(tl.float64)
    fullp = (MID_PREV // VEC) * VEC
    for off in tl.range(0, fullp, VEC):
        ft += tl.sum(tl.load(Partial + off + tl.arange(0, VEC)).to(tl.float64))
    for off in tl.range(0, MID_PREV - fullp):
        ft += tl.load(Partial + fullp + off).to(tl.float64)
    tl.store(Out, tl.sqrt(ft.to(tl.float32)))


def _l2_flat(x, out):
    """Compute ||x||_2 over the whole flat contiguous x into scalar out."""
    n = x.numel()
    x1 = x if x.dim() == 1 else x.view(-1)
    if n <= _L2_SMALL_LIMIT:
        _l2_flat_small_kernel[(1,)](x1, out, n, VEC=_l2_pick(n))
        return

    # Stage 1: wide (32768-wide) blocks; the residue is split into 8192-lane
    # chunks plus one exact < 8192-lane tail (views, affine pointers).
    rows1 = n // _L2_BLOCK_WIDE
    tail1 = n - rows1 * _L2_BLOCK_WIDE
    t_rows = tail1 // _L2_BLOCK
    t_rem = tail1 - t_rows * _L2_BLOCK
    prev = rows1 + t_rows
    mid_cnt = prev + (1 if t_rem else 0)
    mid = torch.empty_strided((mid_cnt,), (1,), dtype=torch.float32, device=x.device)
    if rows1:
        _l2_flat_blk_kernel[(rows1,)](
            x1, mid, _L2_BLOCK_WIDE, SQUARED=True, buffer_size_limit=2048
        )
    if t_rows:
        _l2_flat_blk_kernel[(t_rows,)](
            x1[rows1 * _L2_BLOCK_WIDE :],
            mid[rows1:],
            _L2_BLOCK,
            SQUARED=True,
            buffer_size_limit=2048,
        )
    if t_rem:
        if prev <= _L2_MERGE_PREV_MAX:
            # Fuse tail + final into one launch: saves the separate tail and
            # final kernels (plus their launch latencies) for small partial
            # counts; exact fp32 tail + fp64 partial accumulation preserves the
            # split-path numerics.
            _l2_flat_merge_tail_final_kernel[(1,)](
                x1[rows1 * _L2_BLOCK_WIDE + t_rows * _L2_BLOCK :],
                mid,
                out,
                t_rem,
                MID_PREV=prev,
                SQUARED=True,
                VEC=_l2_pick2(t_rem, prev),
            )
            return
        _l2_flat_tail_kernel[(1,)](
            x1[rows1 * _L2_BLOCK_WIDE + t_rows * _L2_BLOCK :],
            mid[rows1 + t_rows :],
            t_rem,
            SQUARED=True,
            VEC=_l2_pick(t_rem),
        )

    # Stages 2..: reduce partials with 8192-lane blocks until a scalar.
    while mid_cnt > _L2_BLOCK:
        rows2 = mid_cnt // _L2_BLOCK
        rem2 = mid_cnt - rows2 * _L2_BLOCK
        next_cnt = rows2 + (1 if rem2 else 0)
        nxt = torch.empty_strided(
            (next_cnt,), (1,), dtype=torch.float32, device=x.device
        )
        if rows2:
            _l2_flat_blk_kernel[(rows2,)](
                mid, nxt, _L2_BLOCK, SQUARED=False, buffer_size_limit=2048
            )
        if rem2:
            _l2_flat_tail_kernel[(1,)](
                mid[rows2 * _L2_BLOCK :],
                nxt[rows2:],
                rem2,
                SQUARED=False,
                VEC=_l2_pick(rem2),
            )
        mid = nxt
        mid_cnt = next_cnt

    _l2_flat_final_kernel[(1,)](mid, out, mid_cnt, VEC=_l2_pick(mid_cnt))


# ---------------------------------------------------------------------------
# Trailing-dim L2 fast path (ord == 2, the reduced dims are the LAST dims of a
# contiguous input -- the entry aten norm with dim / the linalg vector_norm
# with dim reaches, i.e. the official
# norm_scalaropt_dim benchmark).
#
# The generic partial-dim path below runs l2_norm_kernel with the unbounded
# heuristic BLOCK_M = next_pow2(cdiv(M, 12)) over a fully masked
# [BLOCK_M, BLOCK_N] accumulator tile.  On the official benchmark matrix that
# produces absurd tiles (shape (100, 65536, 100), dim=-1 -> BLOCK_M = 1048576
# with BLOCK_N = 100) and lands at 0.03-0.11x of torch.
#
# Measured on this XPU (do_bench, isolated probes, 2026-08-29):
#   * per-program cost dominates, so the program count must be small AND each
#     program must move a large *contiguous* run.  ~65536 elements per tile is
#     the sweet spot ([64, 512] = 8192 elements is 4.4x slower than
#     [128, 512] / [64, 1024]; 131072 gives nothing back).
#   * masks kill the block-DMA lowering, so where it is provably sound TILE_M is
#     an exact divisor of M and the whole [TILE_M, N] tile is unmasked, with N as
#     an exact constexpr column width (one stride-1 contiguous block).
#     "Provably sound" is narrow: the unmasked tile is only trustworthy when
#     BOTH tile extents are powers of two.  With an exact constexpr width that is
#     not a power of two, or a TILE_M that is not a power of two, TritonXPU
#     silently mis-lowers the tile -- lanes are dropped and/or attributed to the
#     neighbouring row.  Measured on XPU 4, 2026-08-29
#     (harness/results/functional/l2_dim_tile_pow2_xpu4_20260829):
#       N=1009 TILE_M=60  -> 505 of 1009 lanes summed, bf16 maxrel 1.98e36
#       N=1000 TILE_M=50  -> fp16/bf16 NaN
#       N=1789 TILE_M=32  -> 1344 lanes, maxrel 0.33
#       N=1024 TILE_M=50  -> POW2 N, still fp16 NaN / bf16 2.3e35
#       N=4096 TILE_M=15  -> POW2 N, fp16 maxrel 593 / bf16 3.9e32
#       N=2048 TILE_M=25  -> POW2 N, fp16 maxrel 1.04 / bf16 1.5e26
#     A 172-config sweep over pow2 N x TILE_M found every TILE_M in
#     {3,5,6,7,9,10,12,14,15,20,21,24,25,30,40,48,50,60} wrong and every pow2
#     TILE_M (2..1024) exact; an 81-config sweep over non-pow2 N x TILE_M >= 64
#     still broke at N=513/1009/1023.  Values such as N=100/300/333 or TILE_M=150
#     happen to come out right, so no width may be extrapolated from a sample --
#     pow2 x pow2 is the only rule that holds.
#   * so shapes outside that window use l2_dim_mask_kernel: the *generic*
#     l2_norm_kernel body (pow2 BLOCK_N, 2D `row_mask and col_mask`,
#     [BLOCK_M, BLOCK_N] fp32 accumulator -- the load shape probe_tile.py proved
#     exact to ~2e-7) but with a bounded pow2 BLOCK_M instead of the generic
#     next_pow2(cdiv(M, 12)).  BLOCK_M = 64 (= the core count) measured fastest:
#     (25600,100) 0.111ms vs 0.155ms at BLOCK_M=512, and BLOCK_N=next_pow2(N)
#     beats prev_pow2(N) (one column iteration instead of two).  A 1D column-mask
#     broadcast without the row mask is NOT equivalent and is wrong (bf16 inf) --
#     see probe_tilefix.py in the 2026-08-29 evidence dir.
#   * tiles below ~8192 elements are not only slow, they MIS-COMPILE: TILE_M=4
#     with N=100 and TILE_M=25 with N=256 return silently wrong values
#     (maxrel 0.38 / 0.32 against an fp32 ground truth) while TILE_M=80/100/125
#     at the same N are exact.  _DIM_MIN_TILE keeps us out of that regime.
#   * N > 8192 cannot be reduced by a single in-tile tl.sum (a [1, 20000] tile
#     is off by ~9e-3 even in fp32), so wide rows are split into CHUNK-lane
#     blocks (32768 with buffer_size_limit=2048 -- the documented XPU-safe
#     width) that each stay inside one row, and a second pass adds the K
#     partials per row.  Partials are stored TRANSPOSED ([K, M]) so the merge
#     pass reads contiguous fp32 blocks: the natural [M, K] layout needs a
#     stride-K gather and that mis-compiles for fp32/bf16 outputs (rows keep
#     only one of the K partials, maxrel 0.30).
# Everything that does not fit these windows (narrow rows, non-trailing dims,
# non-contiguous input, N neither <= 8192 nor a multiple of a safe chunk width)
# falls through to the untouched generic path.  Accumulation is fp32 and the
# sqrt is cast to the output dtype on store, as in the generic path.
_DIM_MIN_N = 64  # narrower reduces stay on the generic path
_DIM_MAX_TILE_N = 8192  # widest row a single 2D tl.sum reduces correctly
_DIM_TILE_BUDGET = 65536  # elements per 2D tile (measured sweet spot)
_DIM_MIN_TILE = 8192  # below this the XPU tile reduce mis-compiles
_DIM_MIN_WORK = 65536  # smaller tensors are launch-bound; keep generic path
_DIM_MAX_INDEX = 1 << 31  # tile offsets are int32
_DIM_CHUNKS = (32768, 8192)  # tl.sum-safe row chunk widths (bsl=2048)
_DIM_MERGE_BLOCK = 1024
_DIM_MASK_ROWS = 64
_DIM_TILE_ROWS_WIDE = 128
_DIM_TILE_ROWS_WIDE_SHORTN = 256
_DIM_TILE_SHORTN = 512


@libentry()
@triton.jit
def l2_dim_tile_kernel(
    X, Out, TILE_M: tl.constexpr, N: tl.constexpr, buffer_size_limit: tl.constexpr
):
    """Unmasked 2D row tile: one program reduces TILE_M consecutive rows of
    exactly N columns. Callers guarantee M % TILE_M == 0, so every lane is
    in-bounds and the tile is a single contiguous block."""
    pid = ext.program_id(0)
    m_off = pid * TILE_M + tl.arange(0, TILE_M)
    n_off = tl.arange(0, N)
    x = tl.load(X + m_off[:, None] * N + n_off[None, :]).to(tl.float32)
    tl.store(Out + m_off, tl.sqrt(tl.sum(x * x, axis=1)))


@libentry()
@triton.jit
def l2_dim_mask_kernel(
    X,
    Out,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    buffer_size_limit: tl.constexpr,
):
    """Masked 2D row tile for the shapes l2_dim_tile_kernel cannot express with
    two power-of-two extents. Body is the generic l2_norm_kernel (2D
    `row_mask and col_mask`, pow2 BLOCK_N, [BLOCK_M, BLOCK_N] fp32 accumulator),
    the only load shape measured exact on this backend, with a bounded pow2
    BLOCK_M instead of the generic unbounded next_pow2(cdiv(M, 12))."""
    pid = ext.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    Xp = X + pid * N
    Outp = Out + pid
    row_mask = pid < M
    _sum = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        col_mask = cols < N
        mask = row_mask and col_mask
        a = tl.load(Xp + cols, mask, other=0.0).to(tl.float32)
        _sum += a * a
    s = tl.sum(_sum, axis=1)
    tl.store(Outp, tl.sqrt(s)[:, None], row_mask)


@libentry()
@triton.jit
def l2_dim_chunk_kernel(
    X,
    Partial,
    M,
    K: tl.constexpr,
    CHUNK: tl.constexpr,
    buffer_size_limit: tl.constexpr,
):
    """One fp32 partial per CHUNK-lane block of the flat input; CHUNK divides N
    so a block never straddles two rows. Partials go to Partial[k * M + row]
    (transposed) so the merge pass can read them contiguously."""
    pid = ext.program_id(0).to(tl.int64)
    v = tl.load(X + pid * CHUNK + tl.arange(0, CHUNK)).to(tl.float32)
    tl.store(Partial + (pid % K) * M + pid // K, tl.sum(v * v))


@libentry()
@triton.jit
def l2_dim_merge_kernel(Partial, Out, M, K: tl.constexpr, BLOCK_M: tl.constexpr):
    """Add the K transposed fp32 partials of each row and take the sqrt. The
    per-lane accumulate (no tl.sum) keeps masked tail lanes independent, and
    tl.static_range is required: a dynamic loop fails TritonXPUUnrollControl."""
    pid = ext.program_id(0).to(tl.int64)
    m_off = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = m_off < M
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k in tl.static_range(K):
        acc += tl.load(Partial + k * M + m_off, mask=mask, other=0.0).to(tl.float32)
    tl.store(Out + m_off, tl.sqrt(acc), mask=mask)


# ---------------------------------------------------------------------------
# tle.gpu fast path for the trailing-dim L2 (sum-of-squares row-reduce), the
# min.py tle row-reduce pattern plus the tritonxpu-tle-pipeline pass: with
# tl.range(..., num_stages=NS) the pass double-buffers the GM -> LM descriptor
# copy, which is exactly what a memory-bound row-reduce needs (measured on KL3
# [4096, 4096] f16: 37.8us vs 205us for the l2_dim path; [600, 40999] f32:
# 92.3us).
#
# Short column tiles are NOT masked: the descriptor copy clamps to the tensor
# shape and leaves the un-transferred LM bytes stale, so the last (possibly
# partial) tile first zeroes the buffer and then re-accumulates the clamped
# copy -- the how_to_write_reduce sum_case_study "zero-fill, not mask" recipe,
# which also keeps the bf16 path exact.
try:
    # `.language` carries both surfaces: `tle.gpu` for the cluster/LM path.
    import triton.experimental.tle.language as tle
    from triton.tools.tensor_descriptor import TensorDescriptor

    _TLE_GPU_OK = True
except ImportError:  # triton without the XPU tile-language extension
    tle = None
    TensorDescriptor = None
    _TLE_GPU_OK = False

# tritonxpu-tle-pipeline (third_party/xpu/backend/compiler.py) is gated by this
# env var: without it tl.range(num_stages=...) is left alone and the loop runs
# synchronously (~2-3x slower, measured). setdefault so an explicit user
# setting still wins.
os.environ.setdefault("TRITONXPU_TLE_PIPELINE", "1")

_TLE_NORM_DTYPE = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}

# Flat `vector_norm(x, 2)` TLE path: re-enabled after #11501/#11769 with the
# crash fixed at its root (`_tle_norm_row_kernel` no longer prefetches a
# single-row descriptor copy starting at offset N, the past-the-end copy that
# faulted on #11501's (1024,) / (65536,) single-row shapes and reproduces here
# for n=32768/65536/131072 fp32). The 16-byte TMA stride alignment
# checks for every descriptor remain (an unaligned (1, n) fp16 descriptor such
# as (1, 2) is the other #11501 repro), n < 64 bails out to the plain chunked
# kernel, and `_tle_flat_safe` still disables the path for the process if the
# TLE kernel fails to compile ("make_range is not legalised", #11769).
_TLE_FLAT_OK = True

# Flat all-dims L2 sizes handled by the single-launch [1, n] TLE path (one
# program, YBLOCK <= 32768 lanes): below this the whole tensor streams through
# one program faster than the two-launch row-reduce + scalarise path (whose
# second launch costs ~6us alone); above it one program stops saturating the
# memory system.  Crossover measured on KL3 (see _tle_flat).
_TLE_FLAT_SINGLE_MAX = 1 << 17  # 131072


# ---------------------------------------------------------------------------
# Cached scratch + descriptors for the two-launch _tle_flat path.
#
# Building a TensorDescriptor costs ~3us on this XPU and torch.empty_strided
# ~4.3us (measured); with 2-3 descriptor builds and one scratch allocation per
# call that is 10-16us of CPU, which shows up as GPU gaps in a steady-state
# benchmark: the phase-2 launch of (1024,1024) f16 is only ~6us of GPU work,
# so the CPU debt is comparable to the whole op (harness 24.5us vs 14.7us of
# raw kernel time).  Both caches are bounded and keyed by value identity
# (address/shape/...) rather than by tensor object, so a recycled allocator
# block yields a live hit while a fresh block just rebuilds.  The scratch is
# fully overwritten by phase 1 and consumed by phase 2 in enqueue order on one
# stream, so reuse is race-free; descriptors only pin the tensors they were
# built from (at most `maxsize` of them).
_TLE_DESC_CACHE_MAX = 32


class _TleDescCache:
    """Bounded {key: descriptor} with FIFO eviction."""

    __slots__ = ("_d", "_max")

    def __init__(self, maxsize=_TLE_DESC_CACHE_MAX):
        self._d = {}
        self._max = maxsize

    def get(self, key, build):
        d = self._d
        v = d.get(key)
        if v is None:
            v = build()
            if len(d) >= self._max:
                d.pop(next(iter(d)))
            d[key] = v
        return v


_tle_desc_cache = _TleDescCache()
_tle_sq_cache = _TleDescCache()


def _tle_sq_scratch(m2, device):
    """One f32 (m2,) sum-of-squares scratch per (size, device), reused across
    calls (see the cache block comment above)."""
    return _tle_sq_cache.get(
        (m2, device),
        lambda: torch.empty_strided((m2,), (1,), dtype=torch.float32, device=device),
    )


if _TLE_GPU_OK:

    @triton.jit(
        do_not_specialize=["N"],
        do_not_specialize_on_alignment=["a_desc", "c_desc"],
    )
    def _tle_norm_row_kernel(
        a_desc,
        c_desc,
        N,
        XBLOCK: tl.constexpr,
        YBLOCK: tl.constexpr,
        NS: tl.constexpr,
        DTYPE: tl.constexpr,
        NEED_PAD: tl.constexpr,
        TAIL: tl.constexpr = 0,
        SQ_ONLY: tl.constexpr = False,
        SQUARE: tl.constexpr = True,
        C_DTYPE: tl.constexpr = None,
    ):
        pid = tl.program_id(0)
        row_off = pid * XBLOCK
        if SQ_ONLY:
            c_dtype = tl.float32
        elif C_DTYPE is not None:
            c_dtype = C_DTYPE
        else:
            c_dtype = DTYPE
        a_lmem = tle.gpu.alloc(
            [XBLOCK, YBLOCK], dtype=DTYPE, layout=None, scope=tle.gpu.lmem
        )
        # Stage the per-row statistics in the cluster-shared SM and copy them
        # out with one coalesced transfer. The LM strip writeback costs
        # +10..22us on KL3 (narrow-writeback contention on one GM cache line);
        # switching to missing scope measured [64,64] f16 14.1 -> 5.5us,
        # [1024,1024] f16 10.9 -> 7.7us, [4096,4096] f16 32.0 -> 28.9us.
        c_smem = tle.gpu.alloc([XBLOCK], dtype=c_dtype, layout=None, scope=tle.gpu.smem)
        row_ids = tl.broadcast_to(tl.arange(0, XBLOCK)[:, None], (XBLOCK, YBLOCK))
        col_ids = tl.broadcast_to(tl.arange(0, YBLOCK)[None, :], (XBLOCK, YBLOCK))
        a_ptrs = tle.gpu.local_ptr(a_lmem, (row_ids, col_ids))
        c_ptrs = tle.gpu.local_ptr(c_smem, (tl.arange(0, XBLOCK),))
        acc = tl.zeros([XBLOCK], tl.float32)
        if NEED_PAD:
            n_full = (N // YBLOCK) * YBLOCK
            for coff in tl.range(0, n_full, YBLOCK, num_stages=NS):
                tle.gpu.copy(a_desc, a_lmem, [XBLOCK, YBLOCK], [row_off, coff])
                v = tl.load(a_ptrs).to(tl.float32)
                if SQUARE:
                    v = v * v
                acc += tl.sum(v, 1)
            # epilogue: the OOB columns of the partial tile are NOT transferred
            # by the clamped copy, so zero the buffer first (stale LM bytes
            # would otherwise be double-counted) and re-accumulate.
            tl.store(a_ptrs, tl.zeros([XBLOCK, YBLOCK], DTYPE))
            if TAIL > 0:
                # Never describe a tile wider than what is left of the row: a
                # build that does not clamp a partial transfer faults the device.
                tle.gpu.copy(a_desc, a_lmem, [XBLOCK, TAIL], [row_off, n_full])
            else:
                tle.gpu.copy(a_desc, a_lmem, [XBLOCK, YBLOCK], [row_off, n_full])
            v = tl.load(a_ptrs).to(tl.float32)
            if SQUARE:
                v = v * v
            acc += tl.sum(v, 1)
        else:
            if XBLOCK == 1:
                # Peel the last full tile out of the pipelined loop for the
                # single-row calls: with `tl.range(..., num_stages=NS)` over
                # the full `N` the software pipeline prefetches one tile past
                # the last iteration, building a descriptor copy that starts at
                # offset N (exactly the tensor end), which faults on XPU
                # (e.g. flat n=32768/65536/131072 fp32, #11501). Iterating to
                # `N - YBLOCK` keeps every prefetch/copy offset < N; the peeled
                # tile is copied once at the end (no clamping needed). The
                # multi-row phase-1 tiles keep the plain pipelined loop.
                n_last = N - YBLOCK
                for coff in tl.range(0, n_last, YBLOCK, num_stages=NS):
                    tle.gpu.copy(a_desc, a_lmem, [XBLOCK, YBLOCK], [row_off, coff])
                    v = tl.load(a_ptrs).to(tl.float32)
                    if SQUARE:
                        v = v * v
                    acc += tl.sum(v, 1)
                tle.gpu.copy(a_desc, a_lmem, [XBLOCK, YBLOCK], [row_off, n_last])
                v = tl.load(a_ptrs).to(tl.float32)
                if SQUARE:
                    v = v * v
                acc += tl.sum(v, 1)
            else:
                for coff in tl.range(0, N, YBLOCK, num_stages=NS):
                    tle.gpu.copy(a_desc, a_lmem, [XBLOCK, YBLOCK], [row_off, coff])
                    v = tl.load(a_ptrs).to(tl.float32)
                    if SQUARE:
                        v = v * v
                    acc += tl.sum(v, 1)
        if SQ_ONLY:
            nrm = acc
        else:
            nrm = tl.sqrt(acc)
        tl.store(c_ptrs, nrm.to(c_dtype))
        tle.gpu.copy(c_smem, c_desc, [XBLOCK], [row_off])


def _tle_norm_plan(m, n, dtype):
    """(XBLOCK, YBLOCK, NS) for the tle.gpu row-reduce, or None when the shape
    stays on the l2_dim / generic paths.

    Tuned on KL3 with the SM-staged statistics writeback: the input stage is
    sized to ~128 KB per stage (so the [XBLOCK, YBLOCK] buffer stays in the LM
    budget with NS=2), YBLOCK targets ~n//4 clamped to [64, 512] so the row
    loop pipelines 4+ stages, and XBLOCK follows from the remaining stage
    budget. Measured (SM stats): [64, 64] f16 (64, 64) 5.5us; [1024, 1024]
    f16 (128, 256) 7.7us / f32 (128, 256) 8.7us; [4096, 4096] f16 (128, 512)
    28.9us / f32 (128, 256) 46.2us; [32768, 512] f16 (512, 128) 34.0us /
    f32 (256, 128) 50.8us. YBLOCK is a power of two (the XPU mis-lowering
    documented above); the column tail is handled by the kernel's zero-fill
    epilogue, so no divisibility is required.
    """
    if not _TLE_GPU_OK:
        return None
    if dtype not in _TLE_NORM_DTYPE:
        return None
    if m < 64 or n < 64 or m * n >= _DIM_MAX_INDEX:
        return None
    esz = dtype.itemsize
    if m <= 4096:
        # small / medium M: a 128-row (or m-sized) block keeps >= 8 programs
        # for the 12 clusters while the YBLOCK follows the stage budget.
        xb = builtins.min(128, 1 << (m.bit_length() - 1))
        yb_cap = 256 if n <= 1024 else 512
        yb = (128 * 1024) // (xb * esz)
        yb = 1 << (builtins.min(n, yb_cap, yb).bit_length() - 1)
    else:
        # large M: tile the row loop over ~n//4 columns and let XBLOCK grow to
        # fill the ~128 KB stage (fewer, larger programs beat more small ones).
        yb = builtins.min(n, 512, builtins.max(64, n // 4))
        yb = 1 << (yb.bit_length() - 1)
        xb = 1 << (((128 * 1024) // (yb * esz)).bit_length() - 1)
        xb = builtins.min(xb, 1024, 1 << (m.bit_length() - 1))
    if yb < 64 or xb < 1:
        return None
    if xb * yb * esz > 256 * 1024:
        return None
    return (xb, yb, 2)


def _tle_tail(n, block):
    """Power-of-two floor of the tile remainder, or 0 when it divides evenly."""
    r = n % block
    return 1 << (r.bit_length() - 1) if r else 0


def _tle_norm_launch(x, m, n, xb, yb, ns, dtype):
    """Full-precision row norms of the logical (m, n) view of `x` via the tle
    kernel; returns a (m,) tensor. The grid is padded to a multiple of XBLOCK
    (descriptor-clamped rows read as garbage in LM but are sliced off here)."""
    mp = triton.cdiv(m, xb) * xb
    out = torch.empty_strided((mp,), (1,), dtype=dtype, device=x.device)
    _tle_norm_row_kernel[(triton.cdiv(m, xb),)](
        TensorDescriptor.from_tensor(x.view(m, n), block_shape=[xb, yb]),
        TensorDescriptor.from_tensor(out, block_shape=[xb]),
        n,
        xb,
        yb,
        ns,
        _TLE_NORM_DTYPE[dtype],
        n % yb != 0,
        TAIL=_tle_tail(n, yb),
        isCloseCoreTiling=False,
    )
    return out[:m]


def _tle_flat(x, out, dtype):
    """||x||_2 over the whole flat contiguous x in TLE passes; returns True when
    handled, False when the shape should stay on the legacy _l2_flat path.

    Small tensors (n <= _TLE_FLAT_SINGLE_MAX) are one program ([1, n] view,
    XBLOCK=1: square, reduce, sqrt, store) -- a single launch.  Larger tensors
    use the row-reduce then one scalarising pass:
      n = R * ncols + r   (ncols = min(4096, max(512, n // 4096 pow2 floor)))
    1. (R, ncols) per-row sum of squares -> f32 sq[R]       (full pipelined tiles)
    2. (1, r)    sum of squares (r tail) -> f32 sq[R]       (single row, zero-fill)
    3. (1, R(+1)) sum of squares, sqrt   -> out             (XBLOCK=1: the
       accumulation must be exact over EVERY row of phase-1, so the row axis
       may not overrun -- a single-program row view is the safe shape)
    Column tails are exact via the kernel's zero-fill epilogue (clamped
    descriptor copy), so no divisibility of n is required.
    """
    if not _TLE_GPU_OK or not _TLE_FLAT_OK or dtype not in _TLE_NORM_DTYPE:
        return False
    # dtype promotion (e.g. vector_norm(x_fp16, 2, dtype=torch.float32)) would
    # build the input descriptor from x.dtype while the LM buffer is allocated
    # as `dtype`, so tle.gpu.copy would see mismatched element types -- bail
    # out to _l2_flat (which accumulates in f32), same as _l2_trailing_dim.
    if dtype != x.dtype:
        return False
    n = x.numel()
    if n < 64:
        # Very small flat sizes do not need the descriptor path; the exact
        # chunked kernel with a >= 64-lane vector handles them.
        return False
    # A (1, n) TMA descriptor requires the outer stride to be 16-byte aligned.
    elem_bytes = x.element_size()
    if n <= _TLE_FLAT_SINGLE_MAX and (n * elem_bytes) % 16 != 0:
        return False
    if n <= _TLE_FLAT_SINGLE_MAX:
        # Single-launch small flat L2: ONE program streams [1, YBLOCK] tiles
        # (XBLOCK=1 so the row axis never overruns), squares + reduces the
        # full tensor and writes the sqrt straight into `out` -- no partials,
        # no second launch.  Measured on (64, 64) f16: 6.1us vs 14.6us for the
        # legacy single-program _l2_flat_small_kernel and 7.0us for torch.norm
        # (the launch floor is ~6us, so the leftover work is sub-microsecond).
        # Above ~128K elements one program stops saturating the memory system;
        # the row-reduce + scalarise two-launch path below wins there.
        x1 = x if x.dim() == 1 else x.view(-1)
        yb = 1 << (builtins.min(32768, n).bit_length() - 1)
        if yb < 64:
            # A tile narrower than 64 lanes would have to be wider than the row
            # itself (block larger than the tensor it describes); the legacy
            # _l2_flat kernels cover these tiny tensors.
            return False
        _tle_norm_row_kernel[(1,)](
            TensorDescriptor.from_tensor(x1.view(1, n), block_shape=[1, yb]),
            TensorDescriptor.from_tensor(out.view(-1), block_shape=[1]),
            n,
            1,
            yb,
            2,
            _TLE_NORM_DTYPE[dtype],
            n % yb != 0,
            TAIL=_tle_tail(n, yb),
            C_DTYPE=_TLE_NORM_DTYPE[dtype],
            isCloseCoreTiling=False,
        )
        return True
    if n < _DIM_MIN_WORK or n >= _DIM_MAX_INDEX:
        return False
    x1 = x if x.dim() == 1 else x.view(-1)
    # phase-1 row width: pick so R = n // ncols lands in ~[1024, 4096] rows
    # (measured: R < 1024 falls into the slow narrow-xb regime, and 2-4
    # iterations per tile already saturate the pipelined copy at ncols=512).
    # On 16M-element flat reductions ncols=4096 (R=4096, 32 row programs of
    # 128 rows) measured faster than ncols=8192 (R=2048, 16 programs): the
    # 16-program layout leaves 4 of the 12 clusters idle in its second wave,
    # while 32 programs fill 32/36 slots.  Measured on 16M fp16/fp32/bf16
    # [4096,4096]: 30.2/45.2/28.6us vs 34.7/52.6/31.7us with ncols=8192 and
    # torch.norm at 28.0/44.3/28.2us.
    if n >= 4 * 1024 * 1024 and n % 4096 == 0:
        ncols = 4096
    else:
        ncols = min(4096, max(512, 1 << (int(n // 4096).bit_length() - 1)))
    R = n // ncols
    r = n - R * ncols
    plan = _tle_norm_plan(R, ncols, dtype)
    if plan is None:
        return False
    # The tail-row and phase-2 descriptors need 16-byte-aligned outer strides.
    m2 = R + (1 if r else 0)
    if (r and (r * elem_bytes) % 16 != 0) or (m2 * 4) % 16 != 0:
        return False
    xb, yb, ns = plan
    # Cached f32 scratch (see the cache block comment above); `empty` is NOT
    # usable here -- it is intercepted by the gems empty op and JIT-recompiles
    # per call on this XPU (~100ms/call class, see layernorm.py).  The buffer is
    # padded to a whole number of XBLOCK rows: phase-1's last program writes a
    # full block, so an exactly-(m2,) allocation would be written past its end
    # on a build that does not clamp the result copy to the descriptor shape.
    sq_pad = _tle_sq_scratch(triton.cdiv(m2, xb) * xb, x.device)
    sq = sq_pad[:m2]
    # Cached descriptors: the phase-1/2 views are byte-identical on every call
    # of a steady-state loop, so don't rebuild them (~3us each, measured).
    x_v = x1[: R * ncols].view(R, ncols)
    sq_v = sq[:R]
    a_desc = _tle_desc_cache.get(
        (x_v.data_ptr(), (R, ncols), (ncols, 1), dtype, (xb, yb)),
        lambda: TensorDescriptor.from_tensor(x_v, block_shape=[xb, yb]),
    )
    c_desc = _tle_desc_cache.get(
        (sq_v.data_ptr(), (R,), (1,), torch.float32, (xb,)),
        lambda: TensorDescriptor.from_tensor(sq_v, block_shape=[xb]),
    )
    # phase 1: row squares (output dtype f32 via SQ_ONLY), row-overrun rows of
    # the last program are written past sq[:R] and sliced off -- safe, rows are
    # independent.
    _tle_norm_row_kernel[(triton.cdiv(R, xb),)](
        a_desc,
        c_desc,
        ncols,
        xb,
        yb,
        ns,
        _TLE_NORM_DTYPE[dtype],
        ncols % yb != 0,
        TAIL=_tle_tail(ncols, yb),
        SQ_ONLY=True,
        isCloseCoreTiling=False,
    )
    if r:
        yb_t = 1 << (
            int(r).bit_length() - 1
        )  # pow2 floor, <= r: zero-fill covers the rest
        x_t = x1[R * ncols :].view(1, r)
        sq_t = sq[R:]
        _tle_norm_row_kernel[(1,)](
            _tle_desc_cache.get(
                (x_t.data_ptr(), (1, r), (r, 1), dtype, (1, yb_t)),
                lambda: TensorDescriptor.from_tensor(x_t, block_shape=[1, yb_t]),
            ),
            _tle_desc_cache.get(
                (sq_t.data_ptr(), (1,), (1,), torch.float32, (1,)),
                lambda: TensorDescriptor.from_tensor(sq_t, block_shape=[1]),
            ),
            r,
            1,
            yb_t,
            2,
            _TLE_NORM_DTYPE[dtype],
            r % yb_t != 0,
            TAIL=_tle_tail(r, yb_t),
            SQ_ONLY=True,
            isCloseCoreTiling=False,
        )
    # phase 2: scalarise f32 sq straight into `out` (XBLOCK=1 so no row
    # overrun: every row counts). C_DTYPE = the output element type, so the
    # kernel writes the final dtype directly -- no `to`/`copy_` after the
    # launch, whose aten calls are intercepted by use_gems and recompile per
    # call (~40-80us each, measured on this XPU).
    yb2 = (128 * 1024) // 4  # f32: one row per 128KB stage
    if yb2 > m2:
        yb2 = m2
    yb2 = 1 << (int(yb2).bit_length() - 1)
    if yb2 < 64:
        yb2 = 64
    if yb2 > 16384:
        yb2 = 16384
    # Same descriptor rule on the column axis: a block wider than the (1, m2)
    # view is not clamped on every XRE build and faults the device.
    if yb2 > m2:
        yb2 = 1 << (max(1, m2).bit_length() - 1)
    sq_2 = sq.view(1, m2)
    out_v = out.view(-1)
    _tle_norm_row_kernel[(1,)](
        _tle_desc_cache.get(
            (sq_2.data_ptr(), (1, m2), (m2, 1), torch.float32, (1, yb2)),
            lambda: TensorDescriptor.from_tensor(sq_2, block_shape=[1, yb2]),
        ),
        _tle_desc_cache.get(
            (out_v.data_ptr(), (1,), (1,), dtype, (1,)),
            lambda: TensorDescriptor.from_tensor(out_v, block_shape=[1]),
        ),
        m2,
        1,
        yb2,
        2,
        tl.float32,
        m2 % yb2 != 0,
        TAIL=_tle_tail(m2, yb2),
        SQUARE=False,
        C_DTYPE=_TLE_NORM_DTYPE[dtype],
        isCloseCoreTiling=False,
    )
    return True


_TLE_RUNTIME_OK = [True]


def _tle_flat_safe(x, out, dtype):
    """_tle_flat with a one-shot fallback to the legacy flat kernels.

    The tile-language kernel can fail to *compile* on a driver/toolchain where
    the TLE extension still imports (make_range is not legalised), so a
    runtime compile error disables the fast path for the rest of the process.
    """
    if not _TLE_RUNTIME_OK[0]:
        return False
    try:
        return _tle_flat(x, out, dtype)
    except RuntimeError:
        _TLE_RUNTIME_OK[0] = False
        return False


@functools.lru_cache(maxsize=1024)
def _l2_dim_plan(m, n, wide=False):
    if m < 1 or n < _DIM_MIN_N:
        return None
    if m * n < _DIM_MIN_WORK or m * n >= _DIM_MAX_INDEX:
        return None
    if n <= _DIM_MAX_TILE_N:
        cap = _DIM_TILE_BUDGET // n
        if cap > m:
            cap = m
        div_m = 0
        for tile_m in range(cap, 0, -1):
            if m % tile_m == 0:
                div_m = tile_m
                break
        if div_m * n < _DIM_MIN_TILE:
            return None
        if n & (n - 1) == 0:
            # largest power of two that divides m, clamped to the tile budget
            p2 = m & (-m)
            tile_cap = _DIM_MASK_ROWS
            if wide:
                tile_cap = (
                    _DIM_TILE_ROWS_WIDE_SHORTN
                    if n <= _DIM_TILE_SHORTN
                    else _DIM_TILE_ROWS_WIDE
                )
            if p2 > tile_cap:
                p2 = tile_cap
            if p2 * n >= _DIM_MIN_TILE:
                return ("tile", p2)
        block_n = triton.next_power_of_2(n)
        block_m = _DIM_TILE_BUDGET // block_n
        if block_m > _DIM_MASK_ROWS:
            block_m = _DIM_MASK_ROWS
        if block_m < 1:
            block_m = 1
        if block_m > m:
            block_m = 1 << (int(m).bit_length() - 1)
        return ("mask", (block_m, block_n))
    for chunk in _DIM_CHUNKS:
        if n % chunk == 0:
            return ("chunk", chunk)
    return None


def _l2_dim_launch(x, m, n, plan, dtype):
    kind, param = plan
    flat = x.view(-1)
    out = torch.empty_strided((m,), (1,), dtype=dtype, device=x.device)
    if kind == "tile":
        l2_dim_tile_kernel[(m // param,)](flat, out, param, n, buffer_size_limit=2048)
        return out
    if kind == "mask":
        block_m, block_n = param
        l2_dim_mask_kernel[(triton.cdiv(m, block_m),)](
            flat, out, m, n, block_m, block_n, buffer_size_limit=2048
        )
        return out
    k = n // param
    partial = torch.empty_strided((k * m,), (1,), dtype=torch.float32, device=x.device)
    l2_dim_chunk_kernel[(m * k,)](flat, partial, m, k, param, buffer_size_limit=2048)
    l2_dim_merge_kernel[(triton.cdiv(m, _DIM_MERGE_BLOCK),)](
        partial, out, m, k, _DIM_MERGE_BLOCK
    )
    return out


# ---------------------------------------------------------------------------
# Single middle-axis L2 (sum-of-squares fold). A dim that is neither leading
# nor trailing cannot use the row path: `dim_compress` would permute it to the
# end and materialise the whole tensor first (a full read + write before the
# reduce reads anything). This keeps the (B, N, K) view untouched (N = reduced
# axis, K = the contiguous tail), folds N into NBLOCK planes with an
# elementwise [NBLOCK, KBLOCK] accumulator, and writes the partials with the
# reduction index outermost -- (NBLOCK, B * K) -- so the second fold reads
# contiguous planes instead of a transpose. Same geometry as the sum fold in
# sum.py, with the square applied on the load.

_TLE_FOLD_TILE = 16384 if os.environ.get("TRITONXPU_TLE_PIPELINE") == "1" else 32768


@triton.jit(
    do_not_specialize=["N", "K", "kblocks"],
    do_not_specialize_on_alignment=["a_desc", "c_desc"],
)
def _l2_mid_fold_kernel(
    a_desc,
    c_desc,
    N,
    K,
    kblocks,
    NBLOCK: tl.constexpr,
    KBLOCK: tl.constexpr,
    IN_DTYPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    SQRT_OUT: tl.constexpr,
    SQUARE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """`c[j, b, k] = sum_i f(a[b, i * NBLOCK + j, k])` over a (B, N, K) input,
    with `f` the square when SQUARE. K's last block is shifted back to end at K
    (K is contiguous, so an overhang would read the next row); NBLOCK divides N
    by contract. Both copies clamp to the descriptor extents."""
    pid = tl.program_id(0)
    kb = pid % kblocks
    b = pid // kblocks
    k_off = tl.minimum(kb * KBLOCK, K - KBLOCK)

    a_lmem = tle.gpu.alloc(
        [NBLOCK, KBLOCK], dtype=IN_DTYPE, layout=None, scope=tle.gpu.lmem
    )
    c_lmem = tle.gpu.alloc(
        [NBLOCK, KBLOCK], dtype=OUT_DTYPE, layout=None, scope=tle.gpu.lmem
    )
    n_ids = tl.broadcast_to(tl.arange(0, NBLOCK)[:, None], (NBLOCK, KBLOCK))
    k_ids = tl.broadcast_to(tl.arange(0, KBLOCK)[None, :], (NBLOCK, KBLOCK))
    a_ptrs = tle.gpu.local_ptr(a_lmem, (n_ids, k_ids))
    c_ptrs = tle.gpu.local_ptr(c_lmem, (n_ids, k_ids))

    acc = tl.zeros([NBLOCK, KBLOCK], tl.float32)
    for noff in tl.range(0, N, NBLOCK, num_stages=NUM_STAGES):
        tle.gpu.copy(a_desc, a_lmem, [NBLOCK, KBLOCK], [b * N + noff, k_off])
        v = tl.load(a_ptrs).to(tl.float32)
        if SQUARE:
            v = v * v
        acc += v
    if SQRT_OUT:
        acc = tl.sqrt(acc)
    tl.store(c_ptrs, acc.to(OUT_DTYPE))
    tle.gpu.copy(c_lmem, c_desc, [NBLOCK, KBLOCK], [0, b * K + k_off])


@functools.lru_cache(maxsize=256)
def _l2_mid_plan(B, N, K, itemsize):
    """(kblock, nblock) for the first fold and (kblock2,) for the second, or
    None when the fold does not apply."""
    if K < 64 or N < 2 or B < 1:
        return None
    kblock = min(triton.next_power_of_2(K), _TLE_FOLD_TILE)
    while kblock > K:
        kblock >>= 1
    nblock = _TLE_FOLD_TILE // kblock
    while nblock > 1 and (N % nblock or nblock >= N):
        nblock >>= 1
    plane = B * K
    kblock2 = min(triton.next_power_of_2(plane), _TLE_FOLD_TILE)
    while kblock2 > 1 and (kblock2 > plane or plane // kblock2 < 4):
        kblock2 >>= 1
    return (kblock, nblock, kblock2)


def _l2_middle_dim(x, dim, keepdim, dtype):
    """||x||_2 over a single non-trailing dim of a contiguous x, or None."""
    if not _TLE_GPU_OK or dtype not in _TLE_NORM_DTYPE or dtype != x.dtype:
        return None
    if not x.is_contiguous() or len(dim) != 1:
        return None
    d = dim[0]
    if d == 0 or d == x.ndim - 1:
        return None
    shape = list(x.shape)
    B = 1
    for s in shape[:d]:
        B *= s
    N = shape[d]
    K = 1
    for s in shape[d + 1 :]:
        K *= s
    if B * N * K >= _DIM_MAX_INDEX:
        return None
    # Both folds address 2-D descriptors, whose row pitch must be a multiple of
    # 16 bytes (otherwise the copy faults on a misaligned address).
    if (K * x.element_size()) % 16 or (B * K * 4) % 16:
        return None
    plan = _l2_mid_plan(B, N, K, x.element_size())
    if plan is None:
        return None
    kblock, nblock, kblock2 = plan
    plane = B * K
    part = torch.empty_strided(
        (nblock, plane), (plane, 1), dtype=torch.float32, device=x.device
    )
    out = torch.empty_strided((B, K), (K, 1), dtype=dtype, device=x.device)
    xv = x.view(B * N, K)
    try:
        _l2_mid_fold_kernel[(B * triton.cdiv(K, kblock),)](
            TensorDescriptor.from_tensor(xv, block_shape=[nblock, kblock]),
            TensorDescriptor.from_tensor(part, block_shape=[nblock, kblock]),
            N,
            K,
            triton.cdiv(K, kblock),
            nblock,
            kblock,
            _TLE_NORM_DTYPE[dtype],
            tl.float32,
            False,
            True,
            2,
            isCloseCoreTiling=False,
        )
        _l2_mid_fold_kernel[(triton.cdiv(plane, kblock2),)](
            TensorDescriptor.from_tensor(part, block_shape=[1, kblock2]),
            TensorDescriptor.from_tensor(out.view(1, plane), block_shape=[1, kblock2]),
            nblock,
            plane,
            triton.cdiv(plane, kblock2),
            1,
            kblock2,
            tl.float32,
            _TLE_NORM_DTYPE[dtype],
            True,
            False,
            1,
            isCloseCoreTiling=False,
        )
    except Exception:  # noqa: BLE001
        return None
    kept = [s for k, s in enumerate(shape) if k != d]
    if keepdim:
        kept.insert(d, 1)
    return out.view(kept)


def _l2_trailing_dim(x, dim, keepdim, dtype):
    """||x||_2 over a trailing block of dims of a contiguous x, or None when the
    shape/dims/dtype are not eligible for the fast path. `dim` is already
    normalized to non-negative, distinct dims with len(dim) < x.ndim."""
    if dtype != x.dtype or not x.is_contiguous():
        return None
    ndim = x.ndim
    red = sorted(dim)
    if red != list(range(ndim - len(red), ndim)):
        return None
    n = 1
    for d in red:
        n *= x.shape[d]
    m = 1
    for d in range(ndim - len(red)):
        m *= x.shape[d]
    kept = list(x.shape[: ndim - len(red)])
    # The descriptor copy needs a 16-byte-aligned row pitch; an odd row length
    # (e.g. n=561) faults on a misaligned address instead of falling back.
    tle_plan = _tle_norm_plan(m, n, dtype) if (n * x.element_size()) % 16 == 0 else None
    if tle_plan is not None:
        out = _tle_norm_launch(x, m, n, *tle_plan, dtype)
        if keepdim:
            return out.view(kept + [1] * len(red))
        return out.view(kept)
    plan = _l2_dim_plan(m, n, x.dtype in (torch.float16, torch.bfloat16))
    if plan is None:
        return None
    out = _l2_dim_launch(x, m, n, plan, dtype)
    if keepdim:
        return out.view(kept + [1] * len(red))
    return out.view(kept)


def vector_norm(x, ord=2, dim=None, keepdim=False, dtype=None):
    logger.debug("GEMS_KUNLUNXIN VECTOR_NORM")

    if dtype is None:
        dtype = x.dtype
    if dtype not in [torch.float16, torch.float32, torch.bfloat16]:
        raise NotImplementedError(f"vector_norm not implemented for {dtype}")

    if dim is None:
        dim = list(range(x.ndim))
    elif isinstance(dim, int):
        dim = [dim]
    else:
        dim = list(dim)
    normalized_dim = []
    for d in dim:
        if d < -x.ndim or d >= x.ndim:
            raise IndexError(
                f"Dimension out of range (expected to be in range of [{-x.ndim}, {x.ndim - 1}], but got {d})"
            )
        normalized_dim.append(d % x.ndim)
    if len(set(normalized_dim)) != len(normalized_dim):
        raise RuntimeError("dim must contain all distinct dimensions")
    dim = normalized_dim

    with torch_device_fn.device(x.device):
        if len(dim) == x.ndim:
            shape = [1] * x.ndim
            # A full reduction is independent of the dimension order, so a
            # contiguous input is already in a usable flat order: skip the
            # permute+contiguous view chain of dim_compress (measured ~3.2us of
            # pure host overhead on the small flat benchmark shapes).
            if not x.is_contiguous():
                x = dim_compress(x, dim)
            M = x.numel()
            # Empty reductions: torch/generic semantics are a zero result for
            # the defined norms and an error for the undefined ones (negative
            # order or either infinity norm). Without this guard the legacy
            # path computes next_power_of_2(0) == 0 and divides by zero.
            if M == 0:
                if math.isinf(ord) or ord < 0:
                    raise RuntimeError(
                        "linalg.vector_norm cannot compute the "
                        f"{ord} norm on an empty tensor"
                    )
                out = torch.empty_strided(
                    shape, [1] * len(shape), dtype=dtype, device=x.device
                )
                zero_scalar_kernel[(1,)](out)
                if not keepdim:
                    out = out.squeeze(dim=dim)
                return out
            # Fast flat L2 (ord == 2, all dims, non-empty): mask-free 2D row
            # reduce + exact tail, avoiding the legacy multi-kernel path below.
            if ord == 2:
                out = torch.empty_strided(
                    shape, [1] * len(shape), dtype=dtype, device=x.device
                )
                if not _tle_flat_safe(x, out, dtype):
                    _l2_flat(x, out)
                if not keepdim:
                    out = out.squeeze(dim=dim)
                return out
            cluster_num = 12
            # XPU: tl.sum over a 1D tile is only correct up to a bounded lane
            # count. Empirically BLOCK_SIZE=32768 (bsl=2048) is the safe max;
            # a larger tile silently drops lanes. Cap here (dtype-independent)
            # keeps stage-1 tiles correct AND bounds MID_SIZE <= 32768 for all
            # M <= 2**30 so stage-2's tl.sum(mid) is also within the safe range.
            # The old cap int(1024*64/element_size) gave 16384 for fp32 -> for
            # M=2**30 MID_SIZE=65536 which broke stage-2 (wrong fp32 results).
            BLOCK_SIZE = min(
                triton.next_power_of_2(triton.cdiv(M, cluster_num)),
                32768,
            )
            MID_SIZE = triton.cdiv(M, BLOCK_SIZE)
            BLOCK_MID = triton.next_power_of_2(MID_SIZE)

            # Stage-2 reduces a power-of-two tile. Pad and explicitly clear its
            # workspace so XPU masked loads never consume memory past MID_SIZE.
            mid = torch.empty_strided(
                [BLOCK_MID], [1], dtype=torch.float32, device=x.device
            )
            zero_workspace_kernel[(1,)](mid, BLOCK_MID)
            out = torch.empty_strided(
                shape, [1] * len(shape), dtype=dtype, device=x.device
            )
            if ord == 2:
                l2_norm_kernel_1[(MID_SIZE,)](
                    x, mid, M, BLOCK_SIZE, buffer_size_limit=2048
                )
                tail_size = M % BLOCK_SIZE
                if tail_size:
                    l2_norm_tail_kernel[(1,)](
                        x,
                        mid,
                        M - tail_size,
                        tail_size,
                        MID_SIZE - 1,
                        buffer_size_limit=2048,
                    )
                l2_norm_kernel_2[(1,)](
                    mid, out, MID_SIZE, BLOCK_MID, buffer_size_limit=2048
                )
            elif ord == float("inf"):
                max_norm_kernel_1[(MID_SIZE,)](
                    x, mid, M, BLOCK_SIZE, buffer_size_limit=2048
                )
                max_norm_kernel_2[(1,)](
                    mid, out, MID_SIZE, BLOCK_MID, buffer_size_limit=2048
                )
            elif ord == -float("inf"):
                min_norm_kernel_1[(MID_SIZE,)](
                    x, mid, M, BLOCK_SIZE, buffer_size_limit=2048
                )
                min_norm_kernel_2[(1,)](
                    mid, out, MID_SIZE, BLOCK_MID, buffer_size_limit=2048
                )
            elif ord == 0:
                l0_norm_kernel_1[(MID_SIZE,)](
                    x, mid, M, BLOCK_SIZE, buffer_size_limit=2048
                )
                tail_size = M % BLOCK_SIZE
                if tail_size:
                    l0_norm_tail_kernel[(1,)](
                        x,
                        mid,
                        M - tail_size,
                        tail_size,
                        MID_SIZE - 1,
                        buffer_size_limit=2048,
                    )
                l0_norm_kernel_2[(1,)](
                    mid, out, MID_SIZE, BLOCK_MID, buffer_size_limit=2048
                )
            else:
                l1_norm_kernel_1[(MID_SIZE,)](
                    x, mid, ord, M, BLOCK_SIZE, buffer_size_limit=2048
                )
                tail_size = M % BLOCK_SIZE
                if tail_size:
                    l1_norm_tail_kernel[(1,)](
                        x,
                        mid,
                        ord,
                        M - tail_size,
                        tail_size,
                        MID_SIZE - 1,
                        buffer_size_limit=2048,
                    )
                l1_norm_kernel_2[(1,)](
                    mid, out, ord, MID_SIZE, BLOCK_MID, buffer_size_limit=2048
                )
        else:
            if ord == 2:
                fast = _l2_trailing_dim(x, dim, keepdim, dtype)
                if fast is None:
                    fast = _l2_middle_dim(x, dim, keepdim, dtype)
                if fast is not None:
                    return fast
            shape = list(x.shape)
            dim = [d % x.ndim for d in dim]
            x = dim_compress(x, dim)
            N = 1
            for i in dim:
                N *= shape[i]
                shape[i] = 1
            M = x.numel() // N
            out = torch.empty(shape, dtype=dtype, device=x.device)
            grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]),)
            if ord == 2:
                l2_norm_kernel[grid](x, out, M, N)
            elif ord == float("inf"):
                max_norm_kernel[grid](x, out, M, N)
            elif ord == -float("inf"):
                min_norm_kernel[grid](x, out, M, N)
            elif ord == 0:
                l0_norm_kernel[grid](x, out, M, N)
            elif ord == 1 and N > 1024:
                BLOCK_SIZE = 1024
                MID_SIZE = triton.cdiv(N, BLOCK_SIZE)
                mid = torch.empty_strided(
                    (M, MID_SIZE), (MID_SIZE, 1), dtype=torch.float32, device=x.device
                )
                l1_norm_rows_kernel_1[(M * MID_SIZE,)](
                    x,
                    mid,
                    M,
                    N,
                    MID_SIZE,
                    BLOCK_SIZE,
                    buffer_size_limit=2048,
                )
                tail_size = N % BLOCK_SIZE
                if tail_size:
                    l1_norm_rows_tail_kernel[(M,)](
                        x,
                        mid,
                        M,
                        N,
                        MID_SIZE,
                        N - tail_size,
                        tail_size,
                        buffer_size_limit=2048,
                    )
                if MID_SIZE <= 1024:
                    l1_norm_rows_kernel_3[(M,)](
                        mid,
                        out,
                        M,
                        MID_SIZE,
                        triton.next_power_of_2(MID_SIZE),
                        buffer_size_limit=2048,
                    )
                else:
                    NEXT_SIZE = triton.cdiv(MID_SIZE, BLOCK_SIZE)
                    BLOCK_NEXT = triton.next_power_of_2(NEXT_SIZE)
                    next_mid = torch.empty_strided(
                        (M, NEXT_SIZE),
                        (NEXT_SIZE, 1),
                        dtype=torch.float32,
                        device=x.device,
                    )
                    l1_norm_rows_kernel_2[(M * NEXT_SIZE,)](
                        mid,
                        next_mid,
                        M,
                        MID_SIZE,
                        NEXT_SIZE,
                        BLOCK_SIZE,
                        buffer_size_limit=2048,
                    )
                    tail_size = MID_SIZE % BLOCK_SIZE
                    if tail_size:
                        l1_norm_rows_reduce_tail_kernel[(M,)](
                            mid,
                            next_mid,
                            M,
                            MID_SIZE,
                            NEXT_SIZE,
                            MID_SIZE - tail_size,
                            tail_size,
                            buffer_size_limit=2048,
                        )
                    l1_norm_rows_kernel_3[(M,)](
                        next_mid,
                        out,
                        M,
                        NEXT_SIZE,
                        BLOCK_NEXT,
                        buffer_size_limit=2048,
                    )
            else:
                # NEG2 is a compile-time flag: `ord == -2` is true for both
                # the integer -2 and the float -2.0, so both use the exact
                # reciprocal-square path above.
                v_norm_kernel[grid](
                    x, out, M, N, ord, NEG2=(ord == -2), isCloseUnrollControl=True
                )
    if not keepdim:
        out = out.squeeze(dim=dim)
    return out
