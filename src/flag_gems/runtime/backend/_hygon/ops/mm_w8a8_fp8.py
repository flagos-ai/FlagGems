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


"""Prequantized FP8 GEMM and whole-operation tuning on Hygon.

Read _run -> _get_tuner -> _prune -> _pipeline for dispatch. Generic tiled,
stream and split-K kernels support the full validated input contract. For
eligible gfx938 tensors the tuner also compares a fixed assembly schedule
or indexer specialization. YAML selects candidates, not arbitrary changes
to assembly tile sizes. K numbers identify schedules, FAMILY values are
persistent tuning IDs. The assembly ABI is shared by _build_asm_constraints
and _asm_gemm. Scales are applied after the K reduction."""

import hashlib
import os
import re
import threading
from enum import IntEnum
from functools import cached_property, lru_cache
from pathlib import Path
from typing import NamedTuple

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.language.extra.hip import libdevice as hcu_libdevice

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.libentry import LibTuner

_FLOATS = (torch.float16, torch.bfloat16, torch.float32)
_FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)


# ---- Family IDs and fixed schedule contracts ----


class _Family(IntEnum):
    DEFAULT = 0
    TILED = 1
    K11 = 2
    K12 = 3
    K13 = 4
    K02 = 5
    K09 = 6
    K14 = 7
    K14_CACHE = 8
    K16 = 9
    K17 = 10
    K24 = 11
    K25 = 12
    K23 = 13
    K07 = 14
    K10 = 15
    K05 = 16
    K22 = 17
    INDEX_SMALL = 18
    INDEX_SCALE = 19
    INDEX_LARGE = 20
    INDEX_PRIORITY = 21
    K04 = 22
    INDEX_UNROLL = 30
    INDEX_MASKED = 31
    INDEX_WAVE = 32
    INDEX_TAIL = 33


class _KernelSpec(NamedTuple):
    config: str
    tile: tuple
    group_m: int
    waves: int


# Insertion order is dispatch priority. Both K14 variants come from one
# YAML entry. Only the first is needed when finding a candidate group.
_SPECS = {
    _Family.K04: _KernelSpec("mm_w8a8_fp8_k04", (128, 128, 64), 8, 4),
    _Family.K10: _KernelSpec("mm_w8a8_fp8_k10", (128, 256, 128), 1, 8),
    _Family.K05: _KernelSpec("mm_w8a8_fp8_k05", (64, 128, 256), 1, 8),
    _Family.K22: _KernelSpec("mm_w8a8_fp8_k22", (64, 64, 128), 8, 4),
    _Family.K11: _KernelSpec("mm_w8a8_fp8_k11_lab", (128, 256, 128), 8, 8),
    _Family.K12: _KernelSpec("mm_w8a8_fp8_k12", (192, 256, 128), 8, 10),
    _Family.K13: _KernelSpec("mm_w8a8_fp8_k13", (256, 256, 128), 1, 12),
    _Family.K02: _KernelSpec("mm_w8a8_fp8_k02", (192, 256, 128), 8, 12),
    _Family.K09: _KernelSpec("mm_w8a8_fp8_k09", (256, 192, 128), 8, 12),
    _Family.K14: _KernelSpec("mm_w8a8_fp8_k14", (256, 256, 128), 5, 12),
    _Family.K14_CACHE: _KernelSpec("mm_w8a8_fp8_k14", (256, 256, 128), 5, 12),
    _Family.K16: _KernelSpec("mm_w8a8_fp8_k16", (16, 32, 256), 1, 4),
    _Family.K17: _KernelSpec("mm_w8a8_fp8_k17", (32, 32, 256), 1, 4),
    _Family.K25: _KernelSpec("mm_w8a8_fp8_k25", (32, 96, 128), 1, 4),
    _Family.K23: _KernelSpec("mm_w8a8_fp8_k23", (128, 96, 256), 1, 12),
    _Family.K07: _KernelSpec("mm_w8a8_fp8_k07", (128, 192, 128), 1, 8),
    _Family.K24: _KernelSpec("mm_w8a8_fp8_k24", (16, 96, 256), 1, 4),
}
_ASM_CONFIG_NAMES = {
    int(f): spec.config for f, spec in _SPECS.items() if f != _Family.K14_CACHE
}
_PANEL_FAMILIES = (_Family.K09, _Family.K23, _Family.K07)
_SMALL_M_FAMILIES = (_Family.K16, _Family.K17, _Family.K24, _Family.K25)
_WIDE_FAMILIES = (_Family.K11, _Family.K12, _Family.K13, _Family.K14)
_SHORT_OUTPUTS = {_Family.K05: 32, _Family.K22: 16, _Family.K04: 64}

_K11_SHAPES = ((256, 5120, 2304), (128, 25600, 6144))
_K12_SHAPE = (1024, 4608, 5120)
_K13_SHAPES = (
    (1024, 4096, 1280),
    (256, 32768, 1280),
    (512, 32768, 1280),
    (1024, 32768, 1280),
)


_WQKV_ASM_SHAPES = {
    _Family.K04: (512, 1792, 5120),
    _Family.K10: (1024, 1792, 5120),
    _Family.K05: (256, 1792, 5120),
    _Family.K22: (128, 1792, 5120),
}


_ADDITIONAL_ASM_SHAPES = {
    _Family.K02: tuple((m, 5120, k) for m in (512, 1024) for k in (2304, 8192)),
    _Family.K09: ((512, 4608, 5120),),
    _Family.K14: tuple((m, 25600, 6144) for m in (256, 512, 1024)),
}

# ((min M, max M), BM, BN, BK, GROUP_M, waves, stages).
_INDEXER_TILED = {
    _Family.INDEX_SMALL: ((8, 8), 16, 16, 128, 8, 1, 2),
    _Family.INDEX_SCALE: ((8, 8), 16, 16, 128, 8, 1, 2),
    _Family.INDEX_LARGE: ((512, 512), 128, 128, 128, 1, 8, 2),
    _Family.INDEX_PRIORITY: ((512, 512), 128, 128, 128, 1, 8, 2),
    _Family.INDEX_UNROLL: ((16, 32), 16, 32, 256, 8, 1, 1),
    _Family.INDEX_MASKED: ((119, 128), 64, 64, 256, 8, 4, 1),
    _Family.INDEX_WAVE: ((226, 256), 64, 128, 256, 8, 4, 1),
    _Family.INDEX_TAIL: ((888, 1023), 128, 128, 128, 8, 4, 1),
}
_INDEXER_CONFIG_NAMES = {
    _Family.INDEX_SMALL: "mm_w8a8_fp8_indexer_small",
    _Family.INDEX_LARGE: "mm_w8a8_fp8_indexer_large",
    _Family.INDEX_UNROLL: "mm_w8a8_fp8_indexer_unroll",
    _Family.INDEX_MASKED: "mm_w8a8_fp8_indexer_masked",
    _Family.INDEX_WAVE: "mm_w8a8_fp8_indexer_priority",
    _Family.INDEX_TAIL: "mm_w8a8_fp8_indexer_tail",
}


# ---- Generic Triton kernels ----


@triton.jit
def _stream_kernel(
    A,
    B,
    SA,
    SB,
    P,
    C,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SK: tl.constexpr,
    SA_STRIDE: tl.constexpr,
    SB_STRIDE: tl.constexpr,
    SA_SCALAR: tl.constexpr,
    SB_SCALAR: tl.constexpr,
):
    """``P[sk] = sum_k B[N,K] @ A[M,K].T`` in FP32, scaled once at the end.

    The accumulator is ``[BN, 16]`` -- the swapped layout -- so N feeds the MMA
    M slot while K stays inside the reduction.
    """
    pid = tl.program_id(0)
    sk = tl.program_id(1)
    num_k_blocks = tl.cdiv(K, BK)
    per_split = tl.cdiv(num_k_blocks, SK)

    on = pid * BN + tl.arange(0, BN)
    om = tl.arange(0, 16)
    mask_m = om < M
    mask_n = on < N

    acc = tl.zeros((BN, 16), dtype=tl.float32)
    base = sk * per_split * BK
    for _ in tl.range(0, per_split):
        if base < K:
            ok = base + tl.arange(0, BK)
            mask_k = ok < K
            a = tl.load(
                A + om[:, None] * stride_am + ok[None, :] * stride_ak,
                mask_m[:, None] & mask_k[None, :],
                0.0,
            )
            b = tl.load(
                B + on[:, None] * stride_bn + ok[None, :] * stride_bk,
                mask_n[:, None] & mask_k[None, :],
                0.0,
            )
            acc = tl.dot(b, tl.trans(a), acc)
        base += BK

    if SA_SCALAR:
        acc = acc * tl.load(SA).to(tl.float32)
    else:
        sa = tl.load(SA + om * SA_STRIDE, mask_m, 0.0).to(tl.float32)
        acc = acc * sa[None, :]
    if SB_SCALAR:
        acc = acc * tl.load(SB).to(tl.float32)
    else:
        sb = tl.load(SB + on * SB_STRIDE, mask_n, 0.0).to(tl.float32)
        acc = acc * sb[:, None]

    if SK == 1:
        # No reduction is needed, so write the result directly and save the
        # second kernel launch entirely.
        tl.store(
            C + om[None, :] * stride_cm + on[:, None] * stride_cn,
            acc.to(C.dtype.element_ty),
            mask=mask_n[:, None] & mask_m[None, :],
        )
    else:
        tl.store(
            P + sk * M * N + om[None, :] * N + on[:, None],
            acc,
            mask=mask_n[:, None] & mask_m[None, :],
        )


@triton.jit
def _stream_reduce(P, C, MN, SK: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < MN
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SK):
        acc += tl.load(P + s * MN + idx, mask, 0.0)
    tl.store(C + idx, acc.to(C.dtype.element_ty), mask)


@triton.jit
def _mm_w8a8_fp8_kernel(
    A,
    B,
    SA,
    SB,
    C,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    SA_STRIDE: tl.constexpr,
    SB_STRIDE: tl.constexpr,
    SA_SCALAR: tl.constexpr,
    SB_SCALAR: tl.constexpr,
    LOOP_UNROLL: tl.constexpr = None,
    CHAIN_DOT: tl.constexpr = False,
    SCALE_ASM: tl.constexpr = False,
    WAVE_PRIORITY: tl.constexpr = False,
    FIXED_INDEXER_NK: tl.constexpr = False,
    PAD_M_LOAD: tl.constexpr = False,
):
    if FIXED_INDEXER_NK:
        N, K = 4096, 1280
        stride_am, stride_ak = 1280, 1
        stride_bn, stride_bk = 1280, 1
        stride_cm, stride_cn = 4096, 1
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    # grouped ordering: adjacent workgroups share a B tile in L2
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    # A is [M,K]; B is read as [K,N] whatever its strides (column-major [K,N]
    # and row-major [N,K] both reduce to the same index arithmetic).
    rows_a = tl.where(mask_m, offs_m, 0) if PAD_M_LOAD else offs_m
    a_ptrs = A + rows_a[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if WAVE_PRIORITY:
        tl.inline_asm_elementwise(
            "s_setprio 1", "=v", [], dtype=tl.int32, is_pure=False, pack=1
        )
    for k0 in tl.range(tl.cdiv(K, BLOCK_K), loop_unroll_factor=LOOP_UNROLL):
        # Every branch below is chosen by a constexpr, so only one survives
        # compilation. Dropping the M/N predicates removes the per-iteration
        # v_cmp/v_cndmask pair; real model shapes are multiples of 128.
        if EVEN_K and EVEN_M and EVEN_N:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        elif EVEN_K and EVEN_M:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        elif EVEN_K and EVEN_N:
            if PAD_M_LOAD:
                # Redirect invalid rows to row zero. The output store still masks them.
                a = tl.load(a_ptrs)
            else:
                a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            b = tl.load(b_ptrs)
        elif EVEN_K:
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        else:
            k_remain = K - k0 * BLOCK_K
            mask_k = offs_k < k_remain
            if EVEN_M and EVEN_N:
                a = tl.load(a_ptrs, mask=mask_k[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=mask_k[:, None], other=0.0)
            elif EVEN_M:
                a = tl.load(a_ptrs, mask=mask_k[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=mask_n[None, :] & mask_k[:, None], other=0.0)
            elif EVEN_N:
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=mask_k[:, None], other=0.0)
            else:
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=mask_n[None, :] & mask_k[:, None], other=0.0)
        if CHAIN_DOT:
            acc = tl.dot(a, b, acc, out_dtype=tl.float32)
        else:
            acc += tl.dot(a, b, out_dtype=tl.float32)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    if WAVE_PRIORITY:
        tl.inline_asm_elementwise(
            "s_setprio 0", "=v", [], dtype=tl.int32, is_pure=False, pack=1
        )

    if SCALE_ASM:
        sa = tl.load(SA + offs_m * SA_STRIDE, mask=mask_m, other=0.0)
        sb = tl.load(SB + offs_n * SB_STRIDE, mask=mask_n, other=0.0)
        acc = tl.inline_asm_elementwise(
            "v_mul_f32_e32 $0, $1, $2\n\t v_mul_f32_e32 $0, $0, $3",
            constraints="=&v,v,v,v",
            args=[acc, sa[:, None], sb[None, :]],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
    else:
        # per-token / per-channel scale folded into the epilogue.  The A scale is
        # broadcast along M and the B scale along N: a bare ``acc * sa * sb`` would
        # align both 1-D operands with the trailing (N) axis, which fails to
        # compile for non-square tiles and silently applies the A scale along N for
        # square ones.
        if SA_SCALAR:
            acc = acc * tl.load(SA).to(tl.float32)
        elif EVEN_M:
            sa = tl.load(SA + offs_m * SA_STRIDE).to(tl.float32)
            acc = acc * sa[:, None]
        else:
            sa = tl.load(SA + offs_m * SA_STRIDE, mask=mask_m, other=0.0).to(tl.float32)
            acc = acc * sa[:, None]
        if SB_SCALAR:
            acc = acc * tl.load(SB).to(tl.float32)
        elif EVEN_N:
            sb = tl.load(SB + offs_n * SB_STRIDE).to(tl.float32)
            acc = acc * sb[None, :]
        else:
            sb = tl.load(SB + offs_n * SB_STRIDE, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc * sb[None, :]

    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    if EVEN_M and EVEN_N:
        tl.store(c_ptrs, acc.to(C.dtype.element_ty))
    else:
        tl.store(
            c_ptrs, acc.to(C.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :]
        )


@triton.jit
def _splitk_kernel(
    A,
    B,
    P,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    tiles = num_pid_m * num_pid_n
    pid_k = pid // tiles
    pmn = pid % tiles
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pmn // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pmn % group_size_m)
    pid_n = (pmn % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N

    kb = tl.cdiv(K, BLOCK_K)
    per = tl.cdiv(kb, SPLIT_K)
    k_start = pid_k * per
    k_end = min(k_start + per, kb)
    k_off = k_start * BLOCK_K

    a_ptrs = A + offs_m[:, None] * stride_am + (k_off + offs_k)[None, :] * stride_ak
    b_ptrs = B + offs_n[None, :] * stride_bn + (k_off + offs_k)[:, None] * stride_bk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(k_start, k_end):
        # Constexpr-specialised like the tiled kernel: dropping the masks removes
        # the per-iteration v_cmp/v_cndmask pair when the extent is exact.
        if EVEN_K and EVEN_M and EVEN_N:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        elif EVEN_K and EVEN_M:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        elif EVEN_K and EVEN_N:
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            b = tl.load(b_ptrs)
        elif EVEN_K:
            a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
            b = tl.load(b_ptrs, mask=mask_n[None, :], other=0.0)
        else:
            rem = K - k0 * BLOCK_K
            mk = offs_k < rem
            if EVEN_M and EVEN_N:
                a = tl.load(a_ptrs, mask=mk[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=mk[:, None], other=0.0)
            elif EVEN_M:
                a = tl.load(a_ptrs, mask=mk[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=mask_n[None, :] & mk[:, None], other=0.0)
            elif EVEN_N:
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mk[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=mk[:, None], other=0.0)
            else:
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mk[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=mask_n[None, :] & mk[:, None], other=0.0)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    p = (
        P
        + pid_k.to(tl.int64) * tl.cast(M, tl.int64) * N
        + offs_m[:, None].to(tl.int64) * N
        + offs_n[None, :]
    )
    if EVEN_M and EVEN_N:
        tl.store(p, acc)
    elif EVEN_M:
        tl.store(p, acc, mask=mask_n[None, :])
    elif EVEN_N:
        tl.store(p, acc, mask=mask_m[:, None])
    else:
        tl.store(p, acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _splitk_reduce(
    P,
    SA,
    SB,
    C,
    M,
    N,
    stride_cm,
    stride_cn,
    BLOCK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    SA_STRIDE: tl.constexpr,
    SB_STRIDE: tl.constexpr,
    SA_SCALAR: tl.constexpr,
    SB_SCALAR: tl.constexpr,
    OUT_BF16: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mn = tl.cast(M, tl.int64) * N
    mask = offs < mn
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(P + s * mn + offs, mask=mask, other=0.0)
    n_idx = offs % N
    m_idx = offs // N
    if SA_SCALAR:
        sa = tl.load(SA)
    else:
        sa = tl.load(SA + m_idx * SA_STRIDE, mask=mask, other=0.0)
    if SB_SCALAR:
        sb = tl.load(SB)
    else:
        sb = tl.load(SB + n_idx * SB_STRIDE, mask=mask, other=0.0)
    val = acc * sa * sb
    outc = C + m_idx * stride_cm + n_idx * stride_cn
    if OUT_BF16:
        tl.store(outc, val.to(tl.bfloat16), mask=mask)
    else:
        tl.store(outc, val, mask=mask)


# ---- gfx938 memory primitives and warp-specialized schedules ----


def _ws_advance(desc, step, *, bounded=False):
    # Descriptor base is 64-bit. Only byte-bounded producers shrink the extent.
    yield f"s_add_u32 s{desc}, s{desc}, s{step}"
    yield f"s_addc_u32 s{desc + 1}, s{desc + 1}, 0"
    if bounded:
        yield f"s_sub_u32 s{desc + 2}, s{desc + 2}, s{step}"


def _descriptor_stride(k, family=None):
    # K13/K14 use a fixed stride. Keep the launch offsets and SGPR bits in sync.
    return 1024 if family in (_Family.K13, _Family.K14) else 1 << (k.bit_length() - 1)


def _stride_flags(stride):
    return 0x40000000 | (stride << 16)


def _ws_producer(label, stage, desc, step, *, base=60, bounded=True):
    # Four loader waves alternate 32 KiB slots. The final rendezvous
    # releases consumers after the last panel.
    advance = "\n".join(_ws_advance(desc, step, bounded=bounded))
    return f"""s_mov_b32 s81, 0
{label}:
{stage}
s_barrier
s_add_u32 s81, s81, 1
{advance}
s_xor_b32 s{base}, s{base}, 0x8000
s_waitcnt vmcnt(0)
s_barrier
s_cmp_lt_i32 s81, s5
s_cbranch_scc1 {label}
s_waitcnt vmcnt(0)
s_barrier
s_endpgm"""


# K11/K12 and K13/K14 share a 4-wave loader and a 32-row consumer wave.
# Keep the original A descriptor stride and the consumer barrier phases.
_WIDE_PIPELINE = r"""
s_mov_b32 m0, 0x10000
v_readfirstlane_b32 s73, v0
s_lshr_b32 s73, s73, 6
s_or_b32 s13, s13, {a_flags:#x}
s_and_b32 s70, 3, s73
s_mul_i32 s60, s70, 0x20400
s_cmp_le_i32 s73, {last_wave}
s_cbranch_scc1 {compute_wave}
{producer}
{compute_wave}:
@indexed_panel 192 232 12
@zero_vgprs 128
@ws_ready 12 50
s_and_b32 s70, {last_wave}, s73
s_cmp_ge_u32 s70, {phase}
@ws_phases 13 {compute_even} {compute_odd} {write_output}
"""


def _wide_schedule(rows, stride):
    return _WIDE_PIPELINE.format(
        a_flags=_stride_flags(stride),
        last_wave=rows // 32 - 1,
        phase=4 if rows == 256 else 2,
        compute_wave=".Lcompute_wave${:uid}",
        producer=_ws_producer(
            ".Lprefetch_b${:uid}", "@direct_to_lds 224 8 8", 8, 7, bounded=False
        ),
        write_output=".Lout${:uid}",
        compute_odd=".Lcompute_odd${:uid}",
        compute_even=".Lcompute_even${:uid}",
    )


# K02 gfx938 producer/consumer schedule derived from the matching hipBLASLt kernel.
_K02_PIPELINE = (
    r"""
s_mov_b32 m0, 0x10000
v_readfirstlane_b32 s73, v0
s_lshr_b32 s73, s73, 6
s_or_b32 s9, s9, @stride_flags@
@input_format
s_mov_b32 s7, 128
s_mov_b32 s50, 128
s_and_b32 s70, 3, s73
s_mul_i32 s60, s70, 0x20400
s_mov_b32 s5, @iterations@
s_cmp_le_i32 s73, 7
s_cbranch_scc1 .Lk02_compute${:uid}
"""
    + _ws_producer(".Lk02_prefetch${:uid}", "@direct_to_lds 224 12 6", 12, 50)
    + """
.Lk02_compute${:uid}:
@zero_vgprs 96
@indexed_panel 192 232 8
@ws_ready 8 7
s_and_b32 s70, 7, s73
s_cmp_ge_u32 s70, 4
@ws_phases 2 .Lk02_even${:uid} .Lk02_odd${:uid} .Lk02_store${:uid}
.Lk02_store${:uid}:
"""
)


# K05/K07/K09/K10/K23 use four loader waves and indexed A loads.
# Only the two accepted K sizes (5120 and 8192) reach these schedules.
def _ws_inputs(family):
    # Feed read-only addresses directly to the physical registers used by
    # the producer and consumer waves. The other inputs reuse accumulators.
    deep = family in (_Family.K23, _Family.K05)
    strips = 6 if family in (_Family.K02, _Family.K09, _Family.K23, _Family.K07) else 8
    producer, consumer = (128, 184) if deep else (224, 232)
    lds = (142, 144, 150, 149) if deep else (242, 244, 247, 249)
    return (*lds, *range(producer, producer + strips), *range(consumer, consumer + 8))


def _lds_read128(dest, addr, offset=0, explicit_zero=False):
    suffix = f" offset:{offset}" if offset or explicit_zero else ""
    return f"ds_read_b128 v[{dest}:{dest + 3}], v{addr}{suffix}"


def _emit_direct_to_lds(first, descriptor, strips, m0_base=60, flags=""):
    yield f"s_mov_b32 m0, s{m0_base}"
    for strip in range(strips):
        if strip:
            yield "s_add_u32 m0, m0, 0x1000"
        yield f"buffer_load_dwordx4 v{first + strip}, s[{descriptor}:{descriptor + 3}], 0 offen{flags} lds"


def _panel_prefetch(bn, bk, k, waves, accumulators):
    # With aligned K, only the live descriptors are needed. B is bounded
    # in bytes (including the last N tile), A in rows plus a stride residual.
    deep = bk == 256
    stride = _descriptor_stride(k)
    strips = bk * bn // 4096
    m0_base = 100 if deep else 60
    first = 128 if deep else 224
    index = 184 if deep else 232
    stage_b = "\n".join(_emit_direct_to_lds(first, 8, strips, m0_base, " glc slc"))
    producer = _ws_producer(".Lpanel_stage${:uid}", stage_b, 8, 7, base=m0_base)
    wait = "s_waitcnt lgkmcnt(0)" if k == 8192 else ""
    return f"""
s_mov_b32 m0, 0x10000
{wait}
v_readfirstlane_b32 s73, v0
s_lshr_b32 s73, s73, 6
@input_format
s_or_b32 s13, s13, {_stride_flags(stride):#x}
s_mov_b32 s7, {bk}
s_mov_b32 s50, {bk}
s_and_b32 s64, 3, s73
s_mul_i32 s{m0_base}, s64, 0x20400
s_mov_b32 s5, {k // bk}
s_cmp_le_i32 s73, {waves - 1}
s_cbranch_scc1 .Lpanel_compute${{:uid}}
{producer}
.Lpanel_compute${{:uid}}:
@setup_output_descriptors
@zero_vgprs {accumulators}
@indexed_panel {96 if deep else 192} {index} 12
@ws_ready 12 50
s_and_b32 s64, {waves - 1}, s73
s_cmp_ge_u32 s64, {waves // 2}
"""


_K09_PIPELINE = (
    _panel_prefetch(192, 128, 5120, 8, 96)
    + """
@ws_phases 9 .Lk09_even${:uid} .Lk09_odd${:uid} .Lout${:uid}
"""
)


# ---- Small M and workgroup-local reductions ----


# K16 and K17 split K across four waves for 16x32 and 32x32 output tiles.
def _split_inputs(block_n):
    # One M tile. Both linear byte ranges fit in 32 bits, including the
    # 16-byte descriptor bias. Keep the true N extent on the last tile.
    return [
        "s_mov_b64 s[8:9], s[32:33]",
        f"s_mul_i32 s62, s2, {block_n}",
        "s_mul_i32 s62, s62, s42",
        "s_sub_u32 s10, s24, s62",
        "s_add_u32 s10, s10, 16",
        "s_mov_b32 s11, 0x20000",
        "s_mov_b64 s[12:13], s[34:35]",
        "s_add_u32 s14, s26, 16",
        "s_mov_b32 s15, 0x20000",
        "s_mov_b32 s7, 0x100",
    ]


def _split_lds_read(panels, stage):
    for slot in range(2 + panels):
        start = 16 + 4 * (stage % 2) + 8 * slot
        offset = stage * 16384 + (slot % 2) * 4096
        yield _lds_read128(start, 86 + slot // 2, offset)


def _small_m_loop_back(label, step, remaining):
    return (
        f"s_sub_u32 s5, s5, {step}",
        f"s_cmp_eq_i32 s5, {remaining}",
        f"s_cbranch_scc0 {label}",
    )


def _small_m_ring(panels, phase_wave=None):
    # K16/K17 split K across waves. K25 assigns waves to output panels,
    # with eight LDS reads but only four global loads per slot.
    split = phase_wave is not None
    reads = 2 + panels if split else 8
    loads = 2 + panels if split else 4

    def stage(slot):
        if split:
            return (f"@split_stage {panels} {slot}", "@update_a_and_b_extents")
        return (f"@k25_stage {slot}",)

    def read(slot):
        return _split_lds_read(panels, slot) if split else (f"@k25_read {slot}",)

    def cycle(drain=False, early=False):
        for slot in range(4):
            last = drain and slot == 3
            if not last:
                yield from read((slot + 1) % 4)
            if not drain:
                yield from stage(slot)
            yield f"s_waitcnt lgkmcnt({0 if last else reads})"
            if split and drain and slot:
                yield "s_nop 1"
            if split:
                dot = f"@split_dot {panels} {16 + 4 * (slot % 2)}"
            else:
                dot = "@k25_dot 36 68" if slot % 2 else "@k25_dot 12 60"
            if not early:
                yield dot
            if not drain or slot < 2:
                pending = loads * (1 - slot if drain else 2)
                yield f"s_waitcnt vmcnt({pending})"
                yield "s_barrier"
            if early:
                yield dot

    for slot in range(4):
        yield from stage(slot)
    yield f"@zero_vgprs {8 * panels if split else 12}"
    yield f"s_waitcnt vmcnt({4 if split else 8})"
    yield "s_barrier"
    yield from read(0)
    yield "s_waitcnt lgkmcnt(0)"
    yield "s_barrier"
    if split:
        yield f"s_cmp_lt_u32 s{phase_wave}, 2"
        yield "s_cbranch_scc1 .Lsplit_early${:uid}"
    labels = (".Lsplit_late", ".Lsplit_early") if split else (".Lk25_loop",)
    for early, name in enumerate(labels):
        label = name + "${:uid}"
        yield label + ":"
        yield from cycle(early=early)
        yield from _small_m_loop_back(label, 4, 4)
        if split and not early:
            yield "s_branch .Lsplit_drain${:uid}"
    if split:
        yield ".Lsplit_drain${:uid}:"
    yield from cycle(drain=True)


def _split_32_schedule(panels):
    # K16/K17 use K=5120. Prime four slots, then process four groups
    # of four K tiles. Both paths finish at slot zero with four tiles left.
    tid, wave, base = (88, 96, 100) if panels == 1 else (88, 100, 93)
    code = """
s_waitcnt lgkmcnt(0)
v_add_u32_e32 v87, 8192, v86
v_add_u32_e32 v51, 81920, v50
v_mov_b32_e32 v52, v50
""".strip().splitlines()
    if panels == 2:
        code.append("v_mov_b32_e32 v53, v51")
    code.extend(_split_inputs(32))
    code.extend(
        [
            f"v_lshrrev_b32_e32 v16, 6, v{tid}",
            f"v_readfirstlane_b32 s{wave}, v16",
            f"v_lshlrev_b32_e32 v48, 4, v{tid}",
            f"v_readfirstlane_b32 s{base}, v48",
            f"s_and_b32 s64, s{wave}, 3",
            "s_lshl_b32 s64, s64, 16",
            f"s_or_b32 s{base}, s{base}, s64",
            f"s_add_u32 s{base + 1}, 0x2000, s{base}",
            "s_mov_b32 s5, 20",
        ]
    )
    code.extend(_small_m_ring(panels, wave))
    code.append("@reduce")
    return "\n".join(code)


_K16_PIPELINE = _split_32_schedule(1)
_K17_PIPELINE = _split_32_schedule(2)


def _publish_partials(addr, fragments):
    yield "s_barrier"
    for i in range(fragments):
        offset = f" offset:{1024 * i}" if i else ""
        yield f"ds_write_b128 v{addr}, v[{4*i}:{4*i+3}]{offset}"
    yield "s_waitcnt lgkmcnt(0)"
    yield "s_barrier"


def _sum_partials(acc, first, second, tmp):
    # Pairwise FP32 reduction in the same order for both output mappings.
    for dst, lhs, rhs in (
        (tmp, second, first),
        (tmp + 4, second + 8, second + 4),
        (acc, tmp + 4, tmp),
    ):
        for j in range(4):
            yield f"v_add_f32_e32 v{dst + j}, v{lhs + j}, v{rhs + j}"


def _small_m_asm_epilogue(block_m, workitem):
    done = ".Lsplit_done${:uid}"
    # All four waves publish FP32 partials. Wave 0 keeps its own in VGPR.
    fragments = block_m // 8
    wave_stride = fragments * 1024
    code = [
        *_publish_partials(89, fragments),
        f"v_lshrrev_b32_e32 v70, 6, v{workitem}",
        "v_cmp_eq_u32_e64 vcc, v70, 0",
        f"s_cbranch_vccz {done}",
    ]
    for fragment in range(fragments):
        for wave, start in enumerate((58, 62, 66), 1):
            offset = wave_stride * wave + 1024 * fragment
            code.append(_lds_read128(start, 89, offset))
        code.append("s_waitcnt lgkmcnt(0)")
        code.extend(_sum_partials(4 * fragment, 4 * fragment, 58, 16))
    return code + [f"{done}:"]


# K24 uses four K waves and three output waves, one per 32 columns.
def _k24_schedule():
    # K24 stages six B panels and one A panel through VGPRs. Preserve
    # the interleaved wait/write/refill order in the two-slot pipeline.
    code = """
s_waitcnt lgkmcnt(0)
v_lshrrev_b32_e32 v24, 6, v94
v_readfirstlane_b32 s94, v24
v_mov_b32_e32 v92, %addr1
v_add_u32_e32 v93, 0x6800, v92
v_mov_b32_e32 v52, %addr2
v_add_u32_e32 v53, 0x6800, v52
v_mov_b32_e32 v60, v54
""".strip().splitlines()
    for panel in range(1, 6):
        code.append(f"v_add_u32_e32 v{54 + panel}, {panel * 131072}, v54")
    code.extend(_split_inputs(96))
    code.append("s_mov_b32 s5, 32")
    loads, stores = [], []
    for slot in range(7):
        start = 64 + slot * 4
        vector = f"v[{start}:{start + 3}]"
        desc = "s[8:11]" if slot < 6 else "s[12:15]"
        loads.append(
            f"buffer_load_dwordx4 {vector}, v{54 + slot}, {desc}, 0 offen glc slc"
        )
        offset = f" offset:{slot * 4352}" if 0 < slot < 6 else ""
        stores.append(f"ds_write_b128 v{52 if slot < 6 else 53}, {vector}{offset}")
    toggle = [f"v_xor_b32_e32 v{r}, 0x8000, v{r}" for r in (52, 53, 92, 93)]
    read = ("@read_lds128 6 24 92 0 4352", _lds_read128(48, 93))
    dot = """
v_mmac_f32_16x16x32_fp8_fp8 v[0:3], v[24:25], v[48:49], v[0:3]
s_setprio 1
@dot_grid 5 2 0 26 50 4 4 0 4 2 -2
v_mmac_f32_16x16x32_fp8_fp8 v[20:23], v[46:47], v[50:51], v[20:23]
s_setprio 0
""".strip().splitlines()
    code.extend(loads)
    code.extend(("@update_a_and_b_extents", "@zero_vgprs 24", "s_waitcnt vmcnt(0)"))
    code.extend(stores)
    code.extend(toggle[:2])
    code.extend(loads)
    code.extend(("s_waitcnt lgkmcnt(0)", "s_barrier", ".Lk24_next${:uid}:"))
    for refill in (True, False):
        code.extend(read)
        code.append("@update_a_and_b_extents")
        for slot, store in enumerate(stores):
            code.append(f"s_waitcnt vmcnt({6 if refill else 6 - slot})")
            code.append(store)
            if refill:
                code.append(loads[slot])
        code.extend(toggle)
        code.extend(("s_waitcnt lgkmcnt(0)", "s_barrier"))
        code.extend(dot)
        if refill:
            code.extend(_small_m_loop_back(".Lk24_next${:uid}", 1, 2))
    code.extend(read)
    code.append("s_waitcnt lgkmcnt(0)")
    code.extend(dot)
    code.extend(
        """
v_lshrrev_b32_e32 v88, 6, v94
s_mov_b32 s76, 0x600
v_mul_lo_u32 v88, s76, v88
v_and_b32_e32 v89, 63, v94
v_lshlrev_b32_e32 v89, 2, v89
v_add_lshl_u32 v95, v89, v88, 2
""".strip().splitlines()
    )
    code.extend(_publish_partials(95, 6))
    code.extend(
        """
s_cmp_eq_u32 s94, 3
s_cbranch_scc1 .Lk24_done${:uid}
v_lshrrev_b32_e32 v88, 6, v94
v_lshlrev_b32_e32 v88, 9, v88
v_and_b32_e32 v89, 63, v94
v_lshlrev_b32_e32 v89, 2, v89
v_add_lshl_u32 v96, v89, v88, 2
@read_lds128 4 64 96 0 6144
s_waitcnt lgkmcnt(0)
@split_sum 0
@read_lds128 4 64 96 1024 6144
s_waitcnt lgkmcnt(0)
@split_sum 4
.Lk24_done${:uid}:
""".strip().splitlines()
    )
    return "\n".join(code)


_K24_PIPELINE = _k24_schedule()


# K25 uses four 16 KiB slots for 64 complete K tiles. Each slot has
# three B panels followed by A. The final N tile has one valid panel.
_K25_PIPELINE = """
s_mov_b32 m0, 0x10000
s_waitcnt lgkmcnt(0)
v_readfirstlane_b32 s95, v0
v_add_u32_e32 v96, 32, v94
v_add_u32_e32 v98, 32, v96
v_mov_b32_e32 v97, v95
v_mov_b32_e32 v99, v95
s_mul_i32 s64, s2, 96
s_sub_u32 s10, s46, s64
s_mov_b64 s[8:9], s[32:33]
s_mov_b32 s11, 0x20000
s_or_b32 s9, s9, 0x60000000
s_mov_b64 s[12:13], s[34:35]
s_add_u32 s14, s26, 16
s_mov_b32 s15, 0x20000
s_mov_b32 s7, 0x80
s_add_u32 s96, s95, 0x3000
s_mov_b32 s5, 64
""" + "\n".join(
    _small_m_ring(3)
)


def _k25_stage(slot):
    yield from _expand_asm_schedule(f"@stage_k25 {slot * 16384}")
    # B bounds count indexed rows. A bounds count bytes remaining.
    for reg in (8, 12):
        yield f"s_add_u32 s{reg}, s{reg}, s7"
        yield f"s_addc_u32 s{reg + 1}, s{reg + 1}, 0"
    yield "s_sub_u32 s14, s14, s7"


def _k25_read(slot):
    for half in range(2):
        offset = 16384 * slot + 64 * half
        first = 12 + 24 * (slot % 2) + 12 * half
        yield from _expand_asm_schedule(
            f"@read_lds128 3 {first} {104 + 3 * half} {offset} 4096"
        )
        addr = 105 + 3 * half
        yield _lds_read128(60 + 8 * (slot % 2) + 4 * half, addr, offset)


# ---- Panel and projection schedules ----

# K23 is only dispatched for K=8192, with no partial K tile.
_K23_PIPELINE = (
    _panel_prefetch(96, 256, 8192, 8, 24)
    + """
@ws_phases 23 .Lk23_phase0${:uid} .Lk23_phase1${:uid} .Lk23_store${:uid}
.Lk23_store${:uid}:
@write23
"""
)


_K07_PIPELINE = (
    _panel_prefetch(192, 128, 8192, 4, 96)
    + """
@ws_phases 7 .Lk07_even${:uid} .Lk07_odd${:uid} .Lk07_store${:uid}
.Lk07_store${:uid}:
@write07
"""
)


def _panel_scale_loads(n, block_n, *, k23):
    # Each column scale covers a 16-column group for this lane.
    if k23:
        rows, row_base, col_base, addr = 4, 104, 108, 232
        wait, target = "2", "2f"
    else:
        rows, row_base, col_base, addr = 8, 108, 96, 250
        wait = target = ".Lk07_wait_scales${:uid}"
    for row in range(rows):
        yield f"global_load_dword v{row_base + row}, v{addr + 1}, s[94:95] offset:{16 * row}"
    tail_groups = (n % block_n or block_n) // 16
    for col in range(block_n // 16):
        if col == tail_groups:
            yield f"s_cmp_eq_u32 s2, {triton.cdiv(n, block_n) - 1}"
            yield f"s_cbranch_scc1 {target}"
        yield f"global_load_dword v{col_base + col}, v{addr}, s[92:93] offset:{64 * col}"
    yield f"{wait}:"
    yield "s_waitcnt vmcnt(0)"


_K10_PIPELINE = (
    _panel_prefetch(256, 128, 5120, 4, 128)
    + """
@ws_phases 10 .Lk10_even${:uid} .Lk10_odd${:uid} .Lk10_store${:uid}
.Lk10_store${:uid}:
@projection_scale_load
"""
)


_K05_PIPELINE = (
    _panel_prefetch(128, 256, 5120, 4, 32)
    + """
@ws_phases 5 .Lk05_even${:uid} .Lk05_odd${:uid} .Lk05_store${:uid}
.Lk05_store${:uid}:
@projection_scale_load
"""
)


# K22 and K04 target aligned 1792x5120 projections. Both have a four-slot
# LDS ring and two register banks. K22 uses a linear B descriptor, while
# K04 uses indexed addressing on both operands.
def _projection_ring(wide):
    bk = 64 if wide else 128
    banks = ((64, 80), (128, 144)) if wide else ((16, 80), (102, 118))

    def stage(slot):
        offset = slot * 16384
        if wide:
            yield f"@stage_k04 {offset}"
        else:
            for base, src, desc, mode in (
                (60, "70", 8, ""),
                (70, "71", 8, ""),
                (61, "[140:141]", 12, "idxen "),
                (71, "[142:143]", 12, "idxen "),
            ):
                yield f"s_add_u32 m0, s{base}, {hex(offset) if offset else 0}"
                yield f"buffer_load_dwordx4 v{src}, s[{desc}:{desc + 3}], 0 {mode}offen glc slc lds"
        if wide:
            # K04 uses indexed descriptors. Advancing K never changes the row limits.
            for ptr in (8, 12):
                yield f"s_add_u32 s{ptr}, s{ptr}, 64"
                yield f"s_addc_u32 s{ptr + 1}, s{ptr + 1}, 0"
        else:
            # Only K22 B is byte-addressed. Its limit shrinks by BK bytes.
            for ptr in (8, 12):
                yield f"s_add_u32 s{ptr}, s{ptr}, 128"
                yield f"s_addc_u32 s{ptr + 1}, s{ptr + 1}, 0"
            yield "s_sub_u32 s10, s10, s7"

    def read(slot):
        a, b = banks[slot % 2]
        offset = slot * 16384
        if wide:
            yield f"@read_k04_tile {a} 108 109 126 127 {offset}"
            return
        for half in range(2):
            for base, addr, shift in ((a, 64, 65), (b, 67, 68)):
                reg = base + half * 8
                start = offset + half * 64
                yield _lds_read128(reg, addr, start)
                yield _lds_read128(reg + 4, shift + half, start + 256)

    def consume(slot):
        a, b = banks[slot % 2]
        if wide:
            yield f"@k04_mmac_burst {a} {b} {a + 2} {b + 2}"
        else:
            yield f"@dot_2x2 {a} {b} 1"
            yield "s_setprio 0"

    yield f"s_mov_b32 s5, {5120 // bk}"
    for slot in range(4):
        if wide:
            yield "s_barrier"
        yield from stage(slot)
    yield "@setup_output_descriptors"
    yield f"@zero_vgprs {64 if wide else 16}"
    yield "s_waitcnt vmcnt(4)" if wide else "s_waitcnt vmcnt(8)"
    yield "s_barrier"
    yield from read(0)
    yield "s_waitcnt lgkmcnt(0)"
    yield "s_barrier"
    # 80 and 40 K tiles both drain after slot 3.
    yield ".Lprojection_loop${:uid}:"
    for slot in range(4):
        yield from read((slot + 1) % 4)
        yield from stage(slot)
        yield "s_waitcnt lgkmcnt(8)"
        yield from consume(slot)
        yield "s_waitcnt vmcnt(8)"
        yield "s_barrier"
    yield "s_sub_u32 s5, s5, 4"
    yield "s_cmp_eq_i32 s5, 4"
    yield "s_cbranch_scc0 .Lprojection_loop${:uid}"
    for slot in range(4):
        if slot < 3:
            yield from read(slot + 1)
        yield "s_waitcnt lgkmcnt(8)" if slot < 3 else "s_waitcnt lgkmcnt(0)"
        yield from consume(slot)
        if slot < 2:
            yield f"s_waitcnt vmcnt({4 - 4 * slot})"
            yield "s_barrier"


def _packed_scales(family):
    # (column VGPR, row VGPR, product scratch, columns, rows) per lane.
    col, row, tmp, cols, rows = {
        22: (84, 92, 110, 4, 16),  # K04
        17: (34, 38, 46, 2, 8),  # K22
        16: (208, 224, 228, 8, 4),  # K05
        15: (136, 168, 180, 16, 8),  # K10
    }[family]
    square = family in (_Family.K22, _Family.K04)
    col_addr, row_addr = (162, 161) if square else (253, 252)
    for j in range(cols):
        if square:
            offset = 256 * (j // 2) + 64 * (j % 2)
        elif family == _Family.K05:
            offset = 64 * j
        else:
            offset = 512 * (j // 8) + 4 * (j % 8)
        suffix = f" offset:{offset}" if offset else ""
        yield f"ds_read_b32 v{col + 2*j}, v{col_addr}{suffix}"
    for j in range(rows):
        offset = 256 * (j // 8) + 16 * (j % 8)
        suffix = f" offset:{offset}" if offset else ""
        yield f"ds_read_b32 v{row+j}, v{row_addr}{suffix}"
    yield "s_waitcnt lgkmcnt(0)"
    yield "s_barrier"
    for reg in range(col, col + 2 * cols, 2):
        yield f"v_mov_b32_e32 v{reg+1}, v{reg}"
    # Each group computes eight row/column scale pairs, then consumes
    # all eight products before the next group reuses the scratch VGPRs.
    for start in range(0, rows * cols, 16):
        for p in range(8):
            pair = start // 2 + p
            c = col + 2 * ((pair // 2) % cols)
            r = row + 2 * (pair % 2) + 4 * (pair // (2 * cols))
            dst = _asm_vgprs(tmp + 2 * p, 2)
            yield f"v_pk_mul_f32 {dst}, {_asm_vgprs(c, 2)}, {_asm_vgprs(r, 2)}"
        for p in range(8):
            acc = _asm_vgprs(start + 2 * p, 2)
            yield f"v_pk_mul_f32 {acc}, {_asm_vgprs(tmp + 2 * p, 2)}, {acc}"


# The LDS skew wraps at lane%16 + lane//16 >= 16 or >= 12
# for the two shifted loads, gated by the corresponding wave coordinate.
def _projection_schedule(wide):
    # K04 indexes both panels by row. K22 advances a byte-addressed B.
    code = [
        "s_mov_b32 m0, 0x10000",
        "v_readfirstlane_b32 s73, v0",
        "s_lshr_b32 s73, s73, 6",
        "s_or_b32 s13, s13, 0x50000000",
        "@input_format",
    ]
    if wide:
        code += [
            "s_or_b32 s9, s9, 0x50000000",
            "s_mul_i32 s70, s73, 0x10400",
            "s_add_u32 s71, s70, 0x2000",
            "s_waitcnt lgkmcnt(0)",
        ]
    else:
        code += [
            "v_add_u32_e32 v71, 20480, v70",
            "v_add_u32_e32 v142, 4, v140",
            "v_add_u32_e32 v143, 4096, v141",
            "s_mov_b32 s7, 128",
            "s_mul_i32 s60, s73, 0x10400",
            "s_add_u32 s70, s60, 0x41000",
            "s_add_u32 s61, s60, 0x2000",
            "s_add_u32 s71, s61, 0x41000",
        ]
    code.extend(_projection_ring(wide))
    if not wide:
        code.append("s_barrier")
    code.append("@projection_scale_load")
    if wide:
        code += ["s_waitcnt lgkmcnt(0)", "s_barrier"]
    return "\n".join(code)


_K22_PIPELINE = _projection_schedule(False)


_ASSEMBLY_FRAGMENTS = {
    "@projection_scale_load": """
@scale_base
s_lshl_b32 s60, s73, 8
s_waitcnt lgkmcnt(0)
s_barrier
s_mov_b32 m0, s60
@load_column_scale
s_add_u32 m0, m0, 0x1000
@load_row_scale
s_waitcnt vmcnt(0)
s_barrier
@packed_scales
""".strip().splitlines(),
    "@input_format": ("s_mov_b32 s11, 0x20000", "s_mov_b32 s15, 0x20000"),
    "@setup_output_descriptors": """
s_mov_b64 s[16:17], s[28:29]
s_mov_b32 s18, -2
s_mov_b32 s19, 0x20000
""".strip().splitlines(),
    "@update_a_and_b_extents": (
        *_ws_advance(8, 7, bounded=True),
        *_ws_advance(12, 7, bounded=True),
    ),
}


def _emit_indexed_panel(first, index, descriptor):
    for part in range(4):
        dest = _asm_vgprs(first + 4 * part, 4)
        addr = _asm_vgprs(index + 2 * part, 2)
        yield f"buffer_load_dwordx4 {dest}, {addr}, s[{descriptor}:{descriptor + 3}], 0 idxen offen"


def _ws_deep_reads(slot, burst, strips):
    # BK256 alternates two groups of packed 128-bit reads per burst.
    offset = 32768 * slot + 128 * burst
    yield f"@read_lds128 {strips} 32 {144 if burst else 142} {offset} 4096"
    if burst:
        yield f"@indexed_panel {112 - 16 * slot} 184 12"
    yield f"@read_lds128 {strips} 64 {149 if burst else 142} {offset + 64} 4096"


def _ws_deep_dot(slot, burst, strips):
    a = 96 + 16 * slot + 8 * burst
    yield f"v_mmac_f32_16x16x32_fp8_fp8 v[0:3], v[32:33], v[{a}:{a + 1}], v[0:3]"
    yield "s_setprio 1"
    yield f"@dot {strips - 1} 4 36 {a} 4 4 0"
    for b, delta in ((34, 2), (64, 4), (66, 6)):
        yield f"@dot {strips} 0 {b} {a + delta} 4 4 0"


def _ws_consume(kernel, barrier_first, repeat, done):
    # Kernel numbers here identify the schedule, not the YAML FAMILY.
    # K11-K14 use K13. K02 swaps the direct and shared operands.
    assert kernel in (2, 5, 7, 9, 10, 13, 23)
    swapped = kernel == 2
    desc, step = (8, 7) if swapped else (12, 50)
    deep = kernel in (5, 23)
    strips = 6 if kernel in (2, 7, 9, 23) else 8
    for slot in range(2):
        for burst in range(2):
            if deep:
                yield from _ws_deep_reads(slot, burst, strips)
            else:
                yield from _ws_panel_reads(slot, burst, 2 * strips, desc, kernel == 9)
            if burst:
                yield from _ws_advance(desc, step)
                yield "s_cmp_le_i32 s5, 2"
                yield f"s_cmov_b32 s{desc + 2}, 0"
                yield f"s_cmov_b32 s{step}, 0"
            yield "s_waitcnt lgkmcnt(0)"
            if barrier_first:
                yield "s_barrier"
            if deep:
                yield from _ws_deep_dot(slot, burst, strips)
            else:
                yield from _ws_panel_dot(slot, burst, 2 * strips, swapped)
            yield "s_setprio 0"
            if not barrier_first:
                yield "s_barrier"
        yield "s_waitcnt vmcnt(0)"
        yield "s_sub_u32 s5, s5, 1"
        yield "s_cmp_eq_i32 s5, 0"
        yield f"s_cbranch_scc0 {repeat}" if slot else f"s_cbranch_scc1 {done}"


# ---- Expand schedule directives into AMDGCN ----


def _expand_asm_schedule(schedule):
    """Expand repeated MMAC, LDS, and writeback operations in schedule order.

    These are host-side emitters. The compiler sees the same unrolled AMDGCN
    instructions and still owns the enclosing TLE kernel.
    """
    for line in schedule.strip().splitlines():
        if not line:
            continue
        directive, _, args = line.partition(" ")
        if directive in _ASSEMBLY_FRAGMENTS:
            yield from _ASSEMBLY_FRAGMENTS[directive]
        elif directive == "@k25_stage":
            yield from _k25_stage(int(args))
        elif directive == "@k25_read":
            yield from _k25_read(int(args))
        elif directive == "@k25_dot":
            # Three column fragments, each consuming four successive K fragments.
            a_reg, b_reg = map(int, args.split())
            for k_part in range(4):
                for col in range(3):
                    acc = _asm_vgprs(4 * col, 4)
                    lhs = _asm_vgprs(
                        a_reg + 12 * (k_part // 2) + 2 * (k_part % 2) + 4 * col, 2
                    )
                    rhs = _asm_vgprs(b_reg + 4 * (k_part // 2) + 2 * (k_part % 2), 2)
                    yield f"v_mmac_f32_16x16x32_fp8_fp8 {acc}, {lhs}, {rhs}, {acc}"
                    if k_part == 0 and col == 0:
                        yield "s_setprio 1"
            yield "s_setprio 0"
        elif directive == "@split_stage":
            panels, stage = map(int, args.split())
            base = 100 if panels == 1 else 93
            for slot in range(2 + panels):
                side, part = divmod(slot, 2)
                offset = stage * 16384 + part * 4096
                desc = 8 + side * 4
                yield f"s_add_u32 m0, s{base + side}, {hex(offset) if offset else 0}"
                yield f"buffer_load_dwordx4 v{50 + slot}, s[{desc}:{desc + 3}], 0 offen glc slc lds"
        elif directive == "@split_dot":
            panels, base = map(int, args.split())
            yield "s_setprio 1"
            for step in (0, 2):
                for panel in range(panels):
                    yield from _wo_b_emit_dot(
                        f"@dot 2 {8 * panel} {base + step} {base + 16 + step + 8 * panel} 4 8 0"
                    )
            yield "s_setprio 0"
        elif directive == "@split_sum":
            yield from _sum_partials(int(args), 64, 68, 24)
        elif directive == "@direct_to_lds":
            yield from _emit_direct_to_lds(*map(int, args.split()))
        elif directive == "@indexed_panel":
            yield from _emit_indexed_panel(*map(int, args.split()))
        elif directive == "@ws_ready":
            yield "s_barrier"
            yield "s_waitcnt vmcnt(0)"
            yield "s_barrier"
            yield from _ws_advance(*map(int, args.split()))
        elif directive == "@ws_phases":
            tag, even, odd, done = args.split()
            kernel = int(tag)
            yield f"s_cbranch_scc1 {odd}"
            for phase, repeat in enumerate((even, odd)):
                yield f"{repeat}:"
                for inst in _ws_consume(kernel, phase == 1, repeat, done):
                    yield from _expand_asm_schedule(inst)
                # K07/K23 retain their explicit odd-phase exit branch.
                if not phase or kernel in (7, 23):
                    yield f"s_branch {done}"
        elif directive == "@k04_mmac_burst":
            a, b, a_next, b_next = map(int, args.split())
            yield f"@mmac {a} {b} 0 1"
            yield "s_setprio 1"
            yield f"@mmac {a} {b} 1 15"
            yield f"@mmac {a_next} {b_next} 0 16"
            yield "s_setprio 0"
        elif directive == "@zero_vgprs":
            count = int(args)
            assert count % 2 == 0
            for reg in range(0, count, 2):
                yield f"v_mov_b64_e32 v[{reg}:{reg+1}], 0"
        elif directive == "@dot_2x2":
            a, b, set_priority = map(int, args.split())
            # Two M and two N fragments, stepping over both packed K halves.
            for k in (0, 2, 8, 10):
                for n in range(2):
                    yield from _wo_b_emit_dot(
                        f"@dot 1 {8 * n} {a + k} {b + k + 4 * n} 0 0 0"
                    )
                    if set_priority and k == n == 0:
                        yield "s_setprio 1"
                    yield from _wo_b_emit_dot(
                        f"@dot 1 {8 * n + 4} {a + k + 4} {b + k + 4 * n} 0 0 0"
                    )
        elif directive == "@dot_grid":
            rows, cols, *coords = map(int, args.split())
            accum, lhs, rhs, row_acc, row_lhs, row_rhs, col_acc, col_lhs, col_rhs = (
                coords
            )
            for row in range(rows):
                yield from _wo_b_emit_dot(
                    f"@dot {cols} {accum + row * row_acc} "
                    f"{lhs + row * row_lhs} {rhs + row * row_rhs} "
                    f"{col_acc} {col_lhs} {col_rhs}"
                )
        elif directive == "@read_lds128":
            count, dest, addr, offset, stride = map(int, args.split())
            for i in range(count):
                yield _lds_read128(dest + 4 * i, addr, offset + i * stride)
        elif directive in ("@stage_k04", "@stage_k25"):
            offset = int(args)
            immediate = f"{offset:#x}" if offset else "0"
            if directive == "@stage_k04":
                operands = ((70, 8, 164, 2, True), (71, 12, 164, 2, True))
            else:
                operands = ((95, 8, 94, 3, True), (96, 12, 120, 1, False))
            for lds, descriptor, first, count, indexed in operands:
                yield f"s_add_u32 m0, s{lds}, {immediate}"
                rsrc = f"s[{descriptor}:{descriptor + 3}]"
                for i in range(count):
                    if i:
                        yield "s_add_u32 m0, m0, 0x1000"
                    addr = _asm_vgprs(first + 2 * i, 2) if indexed else f"v{first}"
                    idxen = "idxen " if indexed else ""
                    yield f"buffer_load_dwordx4 {addr}, {rsrc}, 0 {idxen}offen glc slc lds"
        elif directive == "@read_k04_tile":
            dest, base_a, odd_a, base_b, odd_b, tile_offset = map(int, args.split())
            # Each operand repeats the same 2x2 offsets within its LDS panel.
            for even, odd in ((base_a, odd_a), (base_b, odd_b)):
                for address, offset in (
                    (even, 0),
                    (odd, 256),
                    (even, 4096),
                    (odd, 4352),
                ):
                    offset += tile_offset
                    yield _lds_read128(dest, address, offset)
                    dest += 4
        else:
            yield line


_K04_PIPELINE = _projection_schedule(True)


def _asm_vgprs(start, width):
    return f"v[{start}:{start + width - 1}]"


def _wo_b_emit_dot(line):
    _, count, accum, lhs, rhs, accum_step, lhs_step, rhs_step = line.split()
    count, accum, lhs, rhs, accum_step, lhs_step, rhs_step = map(
        int, (count, accum, lhs, rhs, accum_step, lhs_step, rhs_step)
    )
    for step in range(count):
        dest = _asm_vgprs(accum + step * accum_step, 4)
        left = _asm_vgprs(lhs + step * lhs_step, 2)
        right = _asm_vgprs(rhs + step * rhs_step, 2)
        yield f"v_mmac_f32_16x16x32_fp8_fp8 {dest}, {left}, {right}, {dest}"


def _ws_panel_dot(slot, burst, fragments, swapped):
    # Two K32 steps use the same accumulator grid and adjacent VGPR pairs.
    base = 192 + 16 * slot + 4 * burst
    for step in range(2):
        for tile in range(2 * fragments):
            row, col = divmod(tile, fragments)
            acc = _asm_vgprs(4 * tile, 4)
            shared = _asm_vgprs(128 + 4 * col + 2 * step, 2)
            direct = _asm_vgprs(base + 8 * row + 2 * step, 2)
            lhs, rhs = (direct, shared) if swapped else (shared, direct)
            yield f"v_mmac_f32_16x16x32_fp8_fp8 {acc}, {lhs}, {rhs}, {acc}"
            if step == 0 and tile == 0:
                yield "s_setprio 1"


def _ws_read(index, fragments=16, explicit_zero=False):
    # BK128: two 32 KiB slots, two K halves, one pair per 4 KiB stripe.
    batch, frag = divmod(index, fragments)
    slot, half = divmod(batch % 4, 2)
    stripe, odd = divmod(frag, 2)
    addr = 242 if not odd else (249 if half else 244)
    offset = 32768 * slot + 64 * half + 4096 * stripe + 512 * odd
    return _lds_read128(128 + 4 * frag, addr, offset, explicit_zero)


def _ws_panel_reads(slot, half, fragments, desc, explicit_zero=False):
    # The second half overlaps the next panel load with the remaining reads.
    start = (2 * slot + half) * fragments
    for frag in range(fragments):
        if half and frag == fragments // 2:
            yield f"@indexed_panel {208 - 16 * slot} 232 {desc}"
        yield _ws_read(start + frag, fragments, explicit_zero)


def _bounded_row_scales(ptr):
    # s47 holds the valid row count. The buffer limit is in bytes.
    return (f"s_mov_b64 s[12:13], s[{ptr}:{ptr + 1}]", "s_lshl_b32 s14, s47, 2")


def _k02_epilogue():
    code = [
        ".Lout${:uid}:",
        "global_load_dword v136, v250, s[96:97]",
        "global_load_dword v137, v250, s[96:97] offset:64",
        *_bounded_row_scales(98),
    ]
    for q in range(48):
        code.append(
            f"buffer_load_dword v{144+q}, v251, s[12:15], 0 offen offset:{q*16}"
        )
    code.append("s_waitcnt vmcnt(0)")
    return "\n".join(code)


def _k09_epilogue():
    code = [".Lout${:uid}:"]
    for q in range(12):
        code.append(f"global_load_dword v{136+q}, v250, s[96:97] offset:{64*q}")
    for t in range(8):
        code.append(f"global_load_dword v{152+t}, v251, s[98:99] offset:{16*t}")
    code.append("s_waitcnt vmcnt(0)")
    return "\n".join(code)


def _asm_epilogue(block_m, writeback_flags, compiler_store=False):
    code = [".Lout${:uid}:"]
    if block_m == 192:
        # All K12 live waves own complete 32-row tiles.
        code += [
            "s_mul_i32 s61, s3, 192",
            "s_lshl_b32 s60, s73, 5",
            "s_add_u32 s61, s61, s60",
            "s_cmp_ge_u32 s61, s47",
            "s_cbranch_scc1 .Ldone${:uid}",
        ]
    if not compiler_store:
        # Non-aligned shapes use bounded row-scale and store descriptors.
        code += [
            "s_mov_b64 s[16:17], s[28:29]",
            "s_mov_b32 s19, 0x20000",
            "s_mul_i32 s18, s47, s46",
            "s_lshl_b32 s18, s18, 1",
            *_bounded_row_scales(94),
        ]
    for q in range(0, 16, 4):
        off = 4 * ((q // 8) * 128 + q % 8)
        code.append(
            f"global_load_dwordx4 v[{136 + q}:{139 + q}], v250, s[92:93] offset:{off}"
        )
    for t in range(8):
        load = (
            f"global_load_dword v{152+t}, v251, s[94:95]"
            if compiler_store
            else f"buffer_load_dword v{152+t}, v251, s[12:15], 0 offen"
        )
        code.append(f"{load} offset:{16*t}")
    if compiler_store:
        code.append("s_waitcnt vmcnt(0)")
        if block_m == 192:
            code += ["s_branch 1f", ".Ldone${:uid}:", "s_endpgm", "1:"]
        return "\n".join(code)
    code += ["s_waitcnt vmcnt(0)", "s_lshl_b32 s60, s46, 3"]
    for t in range(8):
        for h in range(2):
            for j in range(8):
                q = h * 8 + j
                acc = (t // 4) * 64 + q * 4 + t % 4
                code.extend(
                    [
                        f"v_mul_f32_e32 v{160 + j}, v{152 + t}, v{136 + q}",
                        f"v_mul_f32_e32 v{160 + j}, v{160 + j}, v{acc}",
                        f"v_cvt_bf16_f32_e32 v{160 + j}, v{160 + j}",
                    ]
                )
            for j in range(4):
                code.append(
                    f"v_lshl_or_b32 v{168 + j}, v{161 + j * 2}, 16, v{160 + j * 2}"
                )
            # K13 uses the cache flags from the aligned hipBLASLt writeback.
            flags = " glc slc" if writeback_flags and (t, h) != (5, 0) else ""
            code.append(
                f"buffer_store_dwordx4 v[168:171], v252, s[16:19], 0 offen offset:{h * 256}{flags}"
            )
        if t < 7:
            code.append("v_add_u32_e32 v252, s60, v252")
    code += ["s_waitcnt vmcnt(0)", "s_endpgm"]
    return "\n".join(code)


def _k04_emit_run(line):
    directive, *args = line.split()
    *bases, first, count = map(int, args)
    assert directive == "@mmac"
    a_base, b_base = bases
    code = []
    for slot in range(first, first + count):
        row, col = divmod(slot, 4)
        acc = _asm_vgprs(4 * slot, 4)
        a = _asm_vgprs(a_base + 4 * col, 2)
        b = _asm_vgprs(b_base + 4 * row, 2)
        code.append(f"v_mmac_f32_16x16x32_fp8_fp8 {acc}, {a}, {b}, {acc}")
    return code


# ---- Assembly program and register ABI ----


@lru_cache(maxsize=18)
def _asm_program(m, n, k, family, writeback_flags=False, compiler_store=False):
    """Build one complete program with matching inline assembly constraints."""
    block_m, block_n, _ = _SPECS[family].tile
    if compiler_store and family == _Family.K12 and m % 32:
        raise ValueError("K12 vector stores require complete 32-row waves")
    if family == _Family.K25 and (m not in (24, 32) or (n, k) != (5120, 8192)):
        raise ValueError("K25 requires M=24/32, N=5120 and K=8192")
    if family == _Family.K23 and k % 256:
        raise ValueError("K23 requires complete K tiles")
    schedule = _select_schedule(k, family, block_m)
    code = _scalar_initialization(m, n, k, family, compiler_store)
    _expand_mainloop(code, schedule, family, block_m, block_n, n)
    _append_epilogue(code, family, block_m, writeback_flags, compiler_store)
    return _build_asm_constraints(code, family, block_m, compiler_store)


def _select_schedule(k, family, block_m):
    # K11/K12 use the largest power-of-two stride up to K.
    stride = _descriptor_stride(k, family)
    schedule = {
        _Family.K04: _K04_PIPELINE,
        _Family.K10: _K10_PIPELINE,
        _Family.K05: _K05_PIPELINE,
        _Family.K22: _K22_PIPELINE,
        _Family.K11: None,
        _Family.K12: None,
        _Family.K13: None,
        _Family.K02: _K02_PIPELINE,
        _Family.K09: _K09_PIPELINE,
        _Family.K14: None,
        _Family.K16: _K16_PIPELINE,
        _Family.K17: _K17_PIPELINE,
        _Family.K25: _K25_PIPELINE,
        _Family.K23: _K23_PIPELINE,
        _Family.K07: _K07_PIPELINE,
        _Family.K24: _K24_PIPELINE,
    }[family]
    if schedule is None:
        schedule = _wide_schedule(block_m, stride)
    if family == _Family.K02:
        # K02 uses the largest power-of-two descriptor stride up to K.
        stride = _descriptor_stride(k)
        for key, value in (
            ("iterations", k // 128),
            ("stride_flags", hex(_stride_flags(stride))),
        ):
            schedule = schedule.replace(f"@{key}@", str(value))

    return schedule


def _scalar_initialization(m, n, k, family, compiler_store):
    # Triton computes the tile bases and actual tail extents.
    constants = {24: n * k, 26: m * k, 38: n, 42: k, 46: n, 47: m}
    if family in _WIDE_FAMILIES:
        constants = {5: k // 128, 7: 128, 11: 0x20000, 15: 0x20000, 50: 128}
        if not compiler_store:
            constants[46] = n
        if not compiler_store or family == _Family.K12:
            constants[47] = m
    elif family == _Family.K02:
        constants = {47: m}
    elif family in (_Family.K09, _Family.K23, _Family.K07, _Family.K10, _Family.K05):
        constants = {}
    elif family == _Family.K25:
        constants = {26: m * k, 46: n}
    elif family in (_Family.K16, _Family.K17, _Family.K24):
        constants = {24: n * k, 26: m * k, 42: k}
    elif family in (_Family.K22, _Family.K04):
        constants = {}
    return [f"s_mov_b32 s{r}, 0x{v:x}" for r, v in constants.items()]


def _expand_mainloop(code, schedule, family, block_m, block_n, n):
    scale_base = 96 if family == _Family.K05 else 92
    for line in _expand_asm_schedule(schedule):
        if line == "@scale_base":
            for desc, ptr, width in (
                (8, scale_base, block_n),
                (12, scale_base + 2, block_m),
            ):
                code.extend(
                    (
                        f"s_mov_b64 s[{desc}:{desc+1}], s[{ptr}:{ptr+1}]",
                        f"s_mov_b32 s{desc+2}, {width*4}",
                    )
                )
        elif line in ("@load_column_scale", "@load_row_scale"):
            column = line == "@load_column_scale"
            addr = (
                160
                if family in (_Family.K22, _Family.K04)
                else (250 if column else 251)
            )
            desc = 8 if column else 12
            code.append(
                f"buffer_load_dword v{addr}, s[{desc}:{desc+3}], 0 offen glc slc lds"
            )
        elif line == "@packed_scales":
            code.extend(_packed_scales(family))
        elif not line.startswith("@"):
            code.append(line)
        elif family == _Family.K04:
            code.extend(_k04_emit_run(line))
        elif line.startswith("@dot "):
            code.extend(_wo_b_emit_dot(line))
        elif line in ("@write23", "@write07"):
            code.extend(_panel_scale_loads(n, block_n, k23=line == "@write23"))
        elif family in (_Family.K16, _Family.K17):
            assert line == "@reduce"
            code.extend(_small_m_asm_epilogue(block_m, 88))
        else:
            raise ValueError(f"Unknown assembly directive: {line}")


def _append_epilogue(code, family, block_m, writeback_flags, compiler_store):
    if family == _Family.K02:
        code.append(_k02_epilogue())
    elif family == _Family.K09:
        code.append(_k09_epilogue())
    elif family not in (
        _Family.K16,
        _Family.K17,
        _Family.K24,
        _Family.K25,
        _Family.K23,
        _Family.K07,
        _Family.K10,
        _Family.K05,
        _Family.K22,
        _Family.K04,
    ):
        code.append(
            _asm_epilogue(
                block_m, family == _Family.K13 or writeback_flags, compiler_store
            )
        )


def _build_asm_constraints(code, family, block_m, compiler_store):
    """Tie the 15 scalar inputs to SGPR outputs, then append the per-lane ABI.

    The returned register order must match the values tuple in the TLE
    epilogue. Read-only address inputs must stay out of the clobber list.
    """
    scale_regs = (
        (96, 97, 98, 99)
        if family in (_Family.K02, _Family.K09, _Family.K24, _Family.K05)
        else (92, 93, 94, 95)
    )
    vgpr_count = {13: 241, 16: 256, 17: 164, 22: 168}.get(
        family,
        (
            256
            if family
            in (_Family.K16, _Family.K17, _Family.K24, _Family.K25, _Family.K23)
            else 255
        ),
    )
    if family in (_Family.K16, _Family.K17, _Family.K25):
        scale_regs = (88, 89, 90, 91)
    ws = family in (
        _Family.K11,
        _Family.K12,
        _Family.K13,
        _Family.K02,
        _Family.K09,
        _Family.K14,
        _Family.K23,
        _Family.K07,
        _Family.K10,
        _Family.K05,
    )
    descriptors = (
        (10, 14, 8, 9, 12, 13)
        if ws or family in (_Family.K22, _Family.K04)
        else (30, 31, 32, 33, 34, 35)
    )
    fixed = [0, 2, 3, 28, 29, *descriptors, *scale_regs]
    # Scalar operands 0..14 carry the fixed ABI, then each schedule
    # exports its live VGPRs and optional output descriptor.
    returned = ()
    returned_sgprs = ()
    vector_inputs = []
    readonly = ()
    if compiler_store and family in _WIDE_FAMILIES:
        returned = (*range(128), 252, *range(136, 160))
    elif family == _Family.K25:
        # One lane holds four rows for each of three columns. K is aligned.
        returned = range(12)
        readonly = (104, 105, 107, 108, 94, 95, 120)
        vector_inputs = [f"{{v{r}}}" for r in readonly] + [str(len(fixed))]
        vgpr_count = 121
    elif family == _Family.K23:
        returned = (*range(24), 234, *range(108, 114), *range(104, 108))
        returned_sgprs = (16, 17, 18, 19)
    elif family in (_Family.K09, _Family.K07):
        # K09 and K07 own the same 8x12 fragment with distinct scale registers.
        returned = (
            (*range(96), 252, *range(136, 148), *range(152, 160))
            if family == _Family.K09
            else (*range(96), 252, *range(96, 116))
        )
        returned_sgprs = (16, 17, 18, 19)
    elif family in _SHORT_OUTPUTS:
        count = _SHORT_OUTPUTS[family]
        returned = (*range(count), 254 if family == _Family.K05 else 163)
        if family in (_Family.K22, _Family.K04):
            # LDS offsets, global panel offsets, then scale addresses.
            panel = (
                (64, 65, 66, 67, 68, 69, 70, 140, 141)
                if family == _Family.K22
                else (108, 109, 126, 127, 164, 165, 166, 167)
            )
            readonly = (*panel, 160, 161, 162)
            vector_inputs = [
                str(len(fixed)),
                *(f"{{v{r}}}" for r in readonly),
                str(len(fixed) + count),
            ]
        returned_sgprs = (16, 17, 18, 19)
    elif family == _Family.K10:
        returned = (*range(128), 254)
        returned_sgprs = (16, 17, 18, 19)
    elif family == _Family.K02:
        returned = (*range(96), 252, 136, 137, *range(144, 192))
    elif family in (_Family.K16, _Family.K17, _Family.K24):
        # The ABI returns four FP32 accumulators per 16×16 output fragment.
        num_accumulators = block_m // 2
        returned = range(num_accumulators)
        vgpr_count = 97 if family == _Family.K24 else 90
        if family == _Family.K24:
            readonly = (94, 54)
            vector_inputs = ["{v94}", "v", "v", "{v54}"]
        else:
            readonly = (88, 86, 50, 89)
            vector_inputs = [f"{{v{r}}}" for r in readonly]
    if ws:
        readonly = _ws_inputs(family)
        if not returned:
            returned = (0, 252)
        vector_inputs = ["15"] + [f"{{v{r}}}" for r in readonly]
        if family in (_Family.K10, _Family.K05):
            readonly += (250, 251, 252, 253)
            vector_inputs[5:5] = [f"{{v{r}}}" for r in range(250, 254)] + [
                str(len(fixed) + returned.index(254))
            ]
        else:
            col = 232 if family == _Family.K23 else 250
            readonly += (col, col + 1)
            vector_inputs += [
                f"{{v{col}}}",
                f"{{v{col + 1}}}",
                str(len(fixed) + returned.index(col + 2)),
            ]
    # Leave untouched scalar registers available to the compiler across
    # the assembly boundary (especially scale and output pointers).
    scalar_clobbers = set()
    for start, end, single in re.findall(
        r"\bs(?:\[(\d+):(\d+)\]|(\d+)\b)", "\n".join(code)
    ):
        if single:
            scalar_clobbers.add(int(single))
        else:
            scalar_clobbers.update(range(int(start), int(end) + 1))
    con = (
        [f"={{s{r}}}" for r in fixed]
        + [f"={{v{r}}}" for r in returned]
        + [f"={{s{r}}}" for r in returned_sgprs]
        + [str(i) for i in range(len(fixed))]
        + vector_inputs
        + [
            f"~{{s{r}}}"
            for r in sorted(scalar_clobbers)
            if r not in fixed and r not in returned_sgprs
        ]
        + [
            f"~{{v{r}}}"
            for r in range(vgpr_count)
            if r not in returned and r not in readonly
        ]
        + ["~{m0}", "~{vcc}", "~{scc}", "~{memory}"]
    )
    asm = "\n".join(code)
    if "%addr" in asm:
        first = 2 * len(fixed) + len(returned) + len(returned_sgprs)
        asm = re.sub(r"%addr(\d+)", lambda m: f"${first + int(m[1])}", asm)
    return asm, ",".join(con)


# ---- FlagTree writeback and TLE kernel ----


@triton.jit
def _pack_output_vector(
    values, row: tl.constexpr, half: tl.constexpr, scaled: tl.constexpr
):
    # Eight BF16 outputs per 16-byte store. K10 already applied both scales.
    start: tl.constexpr = 15 + 64 * (row // 4) + row % 4 + 32 * half
    packed = ()
    for pair in tl.static_range(4):
        low = values[start + 8 * pair]
        high = values[start + 8 * pair + 4]
        if not scaled:
            low = low * (values[144 + 8 * half + 2 * pair] * values[160 + row])
            high = high * (values[145 + 8 * half + 2 * pair] * values[160 + row])
        lo = low.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        hi = high.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        packed += (lo | (hi << 16),)
    return packed


@triton.jit
def _store_panel(
    operands,
    ASM: tl.constexpr,
    CON: tl.constexpr,
    PANEL_N: tl.constexpr,
    PANEL_BN: tl.constexpr,
    pid_n,
):
    # The fixed VGPR tuple is [accumulators, byte offset, column
    # scales, row scales], followed by four descriptor SGPRs.
    # K23 returns 4x6 values per lane, K07/K09 return 8x12. Each
    # fragment spans four rows and 16 lanes own adjacent columns.
    nr: tl.constexpr = 4 if PANEL_BN == 96 else 8
    nc: tl.constexpr = PANEL_BN // 16
    end: tl.constexpr = 15 + nr * nc
    desc: tl.constexpr = end + 1 + nc + nr
    values = tl.inline_asm_elementwise(
        ASM,
        CON,
        operands,
        dtype=(tl.uint32,) * 15
        + (tl.float32,) * (nr * nc)
        + (tl.uint32,)
        + (tl.float32,) * (nr + nc)
        + (tl.uint32,) * 4,
        is_pure=False,
        pack=1,
    )
    for row in tl.static_range(nr):
        for col in tl.static_range(nc):
            scale = values[end + 1 + nc + row] * values[end + 1 + col]
            value = (values[15 + 4 * nc * (row // 4) + 4 * col + row % 4] * scale).to(
                tl.bfloat16
            )
            offset = values[end] + 8 * PANEL_N * row
            # The last N tile skips entire groups of 16 columns.
            if PANEL_N % PANEL_BN and col >= (PANEL_N % PANEL_BN) // 16:
                if pid_n < PANEL_N // PANEL_BN:
                    tl.inline_asm_elementwise(
                        "buffer_store_short $1, $2, s[16:19], 0 offen",
                        "=v,v,v,{s16},{s17},{s18},{s19},~{memory}",
                        (
                            value.to(tl.uint16, bitcast=True).to(tl.uint32),
                            offset + 32 * col,
                        )
                        + values[desc : desc + 4],
                        dtype=tl.uint32,
                        is_pure=False,
                        pack=1,
                    )
            else:
                tl.inline_asm_elementwise(
                    "buffer_store_short $1, $2, s[16:19], 0 offen offset:"
                    + (
                        "0",
                        "32",
                        "64",
                        "96",
                        "128",
                        "160",
                        "192",
                        "224",
                        "256",
                        "288",
                        "320",
                        "352",
                    )[col],
                    "=v,v,v,{s16},{s17},{s18},{s19},~{memory}",
                    (value.to(tl.uint16, bitcast=True).to(tl.uint32), offset)
                    + values[desc : desc + 4],
                    dtype=tl.uint32,
                    is_pure=False,
                    pack=1,
                )


@triton.jit
def _store_packed(values, SHORTS: tl.constexpr, SHORT_N: tl.constexpr):
    for i in tl.static_range(SHORTS):
        value = values[15 + i].to(tl.bfloat16)
        if SHORTS == 32:
            delta = 32 * (i // 4)
        elif SHORTS == 16:
            delta = 32 * ((i // 4) % 2) + 32 * SHORT_N * (i // 8)
        else:
            delta = (
                32 * ((i // 4) % 2)
                + 128 * ((i // 8) % 2)
                + SHORT_N * (32 * ((i // 16) % 2) + 128 * (i // 32))
            )
        offset = values[15 + SHORTS] + 8 * SHORT_N * (i % 4) + delta
        tl.inline_asm_elementwise(
            "buffer_store_short $1, $2, s[16:19], 0 offen",
            "=v,v,v,{s16},{s17},{s18},{s19},~{memory}",
            (value.to(tl.uint16, bitcast=True).to(tl.uint32), offset)
            + values[16 + SHORTS : 20 + SHORTS],
            dtype=tl.uint32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _store_k10(values, K10_N: tl.constexpr):
    descriptor = values[144:148]
    for row in tl.static_range(8):
        for half in tl.static_range(2):
            packed = _pack_output_vector(values, row, half, True)
            offset = values[143] + 8 * K10_N * row + 256 * half
            tl.inline_asm_elementwise(
                "buffer_store_dwordx4 v[240:243], $5, s[16:19], 0 offen"
                + ("" if row == 5 and half == 0 else " glc slc"),
                "=v,{v240},{v241},{v242},{v243},v,{s16},{s17},{s18},{s19},~{memory}",
                packed + (offset,) + descriptor,
                dtype=tl.uint32,
                is_pure=False,
                pack=1,
            )


@triton.jit
def _store_k02(values, K02_M: tl.constexpr, K02_N: tl.constexpr, c):
    # The assembly returns the first byte offset and 2 column / 48 row scales.
    for row_slot in tl.static_range(48):
        for half in tl.static_range(2):
            offset = values[111] + 2 * (4 * row_slot * K02_N + 16 * half)
            value = (
                (values[114 + row_slot] * values[112 + half])
                * values[15 + row_slot + 48 * half]
            ).to(tl.bfloat16)
            # Preserve hardware tail checks using a bounded output descriptor.
            tl.inline_asm_elementwise(
                "buffer_store_short $1, $2, s[16:19], 0 offen",
                "=v,v,v,{s16},{s17},{s18},{s19},~{memory}",
                (
                    value.to(tl.uint16, bitcast=True).to(tl.uint32),
                    offset,
                    c.to(tl.uint32),
                    (c >> 32).to(tl.uint32),
                    K02_M * K02_N * 2,
                    0x20000,
                ),
                dtype=tl.uint32,
                is_pure=False,
                pack=1,
            )


@triton.jit
def _store_wide(values, WIDE_N: tl.constexpr, c):
    # Each compute lane owns eight rows and two groups of eight columns.
    for row in tl.static_range(8):
        for half in tl.static_range(2):
            packed = _pack_output_vector(values, row, half, False)
            addr = c + values[143] + 2 * (4 * row * WIDE_N + half * 128)
            tl.inline_asm_elementwise(
                "global_store_dwordx4 $5, v[248:251], off glc slc",
                "=v,{v248},{v249},{v250},{v251},v,~{memory}",
                packed + (addr,),
                dtype=tl.uint32,
                is_pure=False,
                pack=1,
            )


@triton.jit
def _store_k25(
    values, SA, SB, C, SMALL_M_ROWS: tl.constexpr, SMALL_M_N: tl.constexpr, tid
):
    # K25 assigns two waves per 16 rows. Clamp scale reads for
    # M=24 and the last 32 columns, then mask every output.
    row = 16 * (tid // 128) + (tid % 64) // 16
    col = tl.program_id(0) * 96 + 16 * ((tid // 64) % 2) + tid % 16
    rows = ()
    cols = ()
    for i in tl.static_range(4):
        rows += (tl.load(SA + tl.minimum(row + 4 * i, SMALL_M_ROWS - 1)),)
    for j in tl.static_range(3):
        cols += (tl.load(SB + tl.minimum(col + 32 * j, SMALL_M_N - 1)),)
    for i in tl.static_range(4):
        for j in tl.static_range(3):
            offset = (row + 4 * i) * SMALL_M_N + col + 32 * j
            valid = (row + 4 * i < SMALL_M_ROWS) & (col + 32 * j < SMALL_M_N)
            tl.store(C + offset, values[15 + 4 * j + i] * (rows[i] * cols[j]), valid)


@triton.jit
def _tile_coordinates(SHORTS: tl.constexpr, GROUP_ROWS: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    if SHORTS == 64 or SHORTS == 16:
        linear = pid_m * tl.num_programs(0) + pid_n
        pid_m = linear % tl.num_programs(1)
        pid_n = linear // tl.num_programs(1)
    elif GROUP_ROWS:
        linear = pid_m * tl.num_programs(0) + pid_n
        pid_n = linear // GROUP_ROWS
        pid_m = linear % GROUP_ROWS
    return pid_m, pid_n


@triton.jit
def _descriptor_limits(
    rows_left,
    cols_left,
    TILE_K: tl.constexpr,
    DESC_STRIDE: tl.constexpr,
    K02_M: tl.constexpr,
    PANEL_N: tl.constexpr,
    K10_N: tl.constexpr,
    SHORTS: tl.constexpr,
):
    # Indexed descriptors count rows. Byte limits include the 16-byte base bias.
    if K02_M:
        b_limit = cols_left
        a_limit = rows_left * TILE_K + 16
    elif PANEL_N or K10_N or SHORTS:
        b_limit = cols_left if SHORTS == 64 else cols_left * TILE_K + 16
        a_limit = rows_left
    else:
        b_limit = 256 * TILE_K + 16
        a_limit = rows_left * (TILE_K // DESC_STRIDE)
    return b_limit, a_limit


@triton.jit
def _asm_gemm(
    A,
    B,
    C,
    SA,
    SB,
    ASM: tl.constexpr,
    CON: tl.constexpr,
    SMALL_M_ROWS: tl.constexpr = 0,
    SMALL_M_N: tl.constexpr = 0,
    SMALL_M_BLOCK_N: tl.constexpr = 0,
    SHORTS: tl.constexpr = 0,
    PANEL_N: tl.constexpr = 0,
    PANEL_BN: tl.constexpr = 0,
    SHORT_N: tl.constexpr = 0,
    K10_N: tl.constexpr = 0,
    K02_M: tl.constexpr = 0,
    K02_N: tl.constexpr = 0,
    WIDE_N: tl.constexpr = 0,
    OUTPUT_M: tl.constexpr = 0,
    OUTPUT_N: tl.constexpr = 0,
    TILE_K: tl.constexpr = 0,
    TILE_M: tl.constexpr = 256,
    TILE_N: tl.constexpr = 256,
    WS8: tl.constexpr = False,
    PHYSICAL: tl.constexpr = False,
    DESC_STRIDE: tl.constexpr = 1024,
    GROUP_ROWS: tl.constexpr = 0,
):
    # Reserve 64 KiB for the workgroup. WS alternates the two 32 KiB
    # halves with XOR 0x8000. All waves rendezvous before producer exit.
    arena = tle.gpu.alloc((16384,), tl.uint32, nv_mma_shared_layout=False)
    base = tle.gpu.local_ptr(arena, (0,)).to(tl.uint64).to(tl.uint32)
    a = A.to(tl.uint64)
    b = B.to(tl.uint64)
    c = C.to(tl.uint64)
    sa = SA.to(tl.uint64)
    sb = SB.to(tl.uint64)
    pid_m, pid_n = _tile_coordinates(SHORTS, GROUP_ROWS)
    if SHORTS == 64 or SHORTS == 16:
        # K04 and K22 each have a single M group for their fixed shape.
        side: tl.constexpr = 128 if SHORTS == 64 else 64
        a = a + pid_m * (side * 5120) - 16
        b = b + pid_n * (side * 5120) - 16
    elif SMALL_M_ROWS:
        a = a - 16
        b = b + pid_n * (SMALL_M_BLOCK_N * TILE_K) - 16
    elif TILE_K:
        a = a + pid_m * (TILE_M * TILE_K) - 16
        b = b + pid_n * (TILE_N * TILE_K) - 16
    if K10_N or SHORTS:
        sa += pid_m * (TILE_M * 4)
        sb += pid_n * (TILE_N * 4)
    # K02 indexes B by row and A by byte. Other pipelines index A
    # by descriptor stride and B by byte, with a 16-byte base adjustment.
    if WS8 or PHYSICAL or SHORTS:
        rows_left = OUTPUT_M - pid_m * TILE_M
        cols_left = OUTPUT_N - pid_n * TILE_N
        b_limit, a_limit = _descriptor_limits(
            rows_left, cols_left, TILE_K, DESC_STRIDE, K02_M, PANEL_N, K10_N, SHORTS
        )
        if PANEL_N or K10_N or SHORTS:
            c += pid_m * (TILE_M * OUTPUT_N * 2)
    else:
        b_limit = c.to(tl.uint32)
        a_limit = (c >> 32).to(tl.uint32)
    # ABI slots 0..14: LDS base, tile N/M, C, B/A bounds, B, A, SB, SA.
    # Each pointer occupies two words. Per-lane address operands follow.
    operands = [
        base,
        pid_n,
        pid_m,
        c.to(tl.uint32),
        (c >> 32).to(tl.uint32),
        b_limit,
        a_limit,
        b.to(tl.uint32),
        (b >> 32).to(tl.uint32),
        a.to(tl.uint32),
        (a >> 32).to(tl.uint32),
        sb.to(tl.uint32),
        (sb >> 32).to(tl.uint32),
        sa.to(tl.uint32),
        (sa >> 32).to(tl.uint32),
    ]
    if WS8 or PHYSICAL:
        if PHYSICAL:
            index = hcu_libdevice.thread_idx(0)
        else:
            layout8: tl.constexpr = tle.gpu.BlockEncoding([1], [64], [8], [0])
            index = tle.gpu.set_layout(tl.arange(0, 512), layout8)
        lane = index % 64
        # BK256 doubles the spacing between groups.
        spacing: tl.constexpr = 256 if SHORTS == 32 or PANEL_BN == 96 else 128
        offset8 = (lane % 4) * 1056 + (lane // 4 % 4) * spacing + (lane // 16) * 16
        mask1 = (lane % 16 == 15) & (lane >= 32)
        mask2 = (lane % 16 >= 14) | ((lane % 16 == 13) & (lane >= 32))
        addr_args = (
            index,
            offset8,
            offset8 - tl.where(mask1, 1024, 0),
            offset8 - (lane % 4) * 32,
            offset8 - tl.where(mask2, 1024, 0),
        )
        for j in tl.static_range(5):
            operands += [addr_args[j].to(tl.float32, bitcast=True)]
        if K10_N or SHORTS == 32:
            # The output descriptor already includes the M tile offset.
            row8 = (index // 64 % 4) * (TILE_M // 4) + lane // 16
            col8 = (lane % 16) * (8 if K10_N else 1)
            pitch8: tl.constexpr = K10_N if K10_N else SHORT_N
            out8 = 2 * (row8 * pitch8 + pid_n * TILE_N + col8)
            scale_args = (
                (index % TILE_N) * 4,
                (index % TILE_M) * 4,
                4096 + row8 * 4,
                col8 * 4,
                out8,
            )
            for j in tl.static_range(5):
                operands += [scale_args[j].to(tl.uint32)]
        # Producer wave packets contain 4 KiB each. K02 exchanges A and B.
        strips: tl.constexpr = 6 if K02_M or PANEL_N else 8
        deep: tl.constexpr = SHORTS == 32 or PANEL_BN == 96
        wide: tl.constexpr = not K02_M and TILE_N == 256
        width: tl.constexpr = 16 if deep else 8
        wave_id = index // 64
        if wide:
            first = (wave_id % 4) * 8 + (lane // 8 % 4) * 32 + lane // 32
        else:
            first = wave_id % 4 + (lane // width) * 4
        for j in tl.static_range(strips):
            if wide:
                row_offset = first + (j % 4) * 2 + (j // 4) * 128
            else:
                row_offset = first + (256 // width) * j
            linear_addr = row_offset * TILE_K + (lane % width + 1) * 16
            operands += [linear_addr.to(tl.float32, bitcast=True)]
        for j in tl.static_range(4):
            row_idx = (16 if deep else 32) * wave_id + lane % 16
            if not deep:
                row_idx += (j // 2) * 16
            k_byte = (lane // 16 + 1) * 16 + (j if deep else j % 2) * 64
            pair = (
                row_idx * (TILE_K // DESC_STRIDE),
                row_idx * (TILE_K % DESC_STRIDE) + k_byte,
            )
            operands += [
                pair[0].to(tl.float32, bitcast=True),
                pair[1].to(tl.float32, bitcast=True),
            ]
        if not (K10_N or SHORTS == 32):
            # K02 maps waves along N. Panel stores already include the M base.
            local_row = lane // 16 + (0 if K02_M else wave_id * (16 if deep else 32))
            row = pid_m * TILE_M + local_row
            col = pid_n * TILE_N + (lane % 16) * (8 if wide else 1)
            if K02_M:
                col += wave_id * 32
            store_row = local_row if PANEL_N else row
            offsets = (4 * col, 4 * row, 2 * (store_row * OUTPUT_N + col))
            operands += [
                offsets[0].to(tl.uint32),
                offsets[1].to(tl.uint32),
                offsets[2].to(tl.uint32),
            ]
    if PANEL_N:
        _store_panel(operands, ASM, CON, PANEL_N, PANEL_BN, pid_n)
    elif SHORTS:
        if SHORTS == 16 or SHORTS == 64:
            layout: tl.constexpr = tle.gpu.BlockEncoding([1], [64], [4], [0])
            tid = tle.gpu.set_layout(tl.arange(0, 256), layout)
            lane = tid % 64
            wave = tid // 64
        if SHORTS == 16:
            # K22 has two shifted LDS reads for each operand.
            base = (lane % 8) * 1040 + ((lane // 8) % 2) * 128 + (lane // 16) * 16
            skew = lane % 16 + lane // 16
            idx = wave + (lane // 8) * 8
            byte = (lane % 8) * 16 + 16
            operands += [tid.to(tl.float32, bitcast=True)]
            for axis in tl.static_range(2):
                half = (wave >> axis) & 1
                off = base + 512 * half + axis * 8192
                operands += [
                    off,
                    off - tl.where((half == 1) & (skew >= 16), 1024, 0),
                    off - tl.where((half == 1) & (skew >= 12), 1024, 0),
                ]
            operands += [idx * 5120 + byte, idx, idx * 1024 + byte]
        elif SHORTS == 64:
            base = (
                (lane % 2) * 64
                + ((lane // 2) % 4) * 1040
                + ((lane // 8) % 2) * 128
                + (lane // 16) * 16
            )
            wrap = ((lane % 16) + 2 * (lane // 16) >= 17) & (lane % 2 == 1)
            x = base + (wave % 2) * 512
            y = base + (wave // 2) * 512 + 8192
            operands += [
                tid.to(tl.float32, bitcast=True),
                x,
                x - tl.where(wrap & (wave % 2 == 1), 1024, 0),
                y,
                y - tl.where(wrap & (wave >= 2), 1024, 0),
            ]
            idx = (lane // 8) * 8 + wave * 2 + (lane // 4) % 2
            byte = idx * 1024 + (lane % 4) * 16 + 16
            operands += [idx, byte, idx + 64, byte + 65536]
        if SHORTS == 16 or SHORTS == 64:
            row = (lane // 16) + (wave // 2) * 32
            col = (lane % 16) + (wave % 2) * 32
            out = 2 * (row * SHORT_N + pid_n * side + col)
            operands += [(tid % side) * 4, 4096 + row * 4, col * 4, out.to(tl.uint32)]
        # K05/K22/K04 retain packed scaling and return the byte offset
        # followed by the four words of the output descriptor.
        values = tl.inline_asm_elementwise(
            ASM,
            CON,
            operands,
            dtype=(tl.uint32,) * 15 + (tl.float32,) * SHORTS + (tl.uint32,) * 5,
            is_pure=False,
            pack=1,
        )
        _store_packed(values, SHORTS, SHORT_N)
    elif K10_N:
        # K10 keeps its original cache flags, including the unflagged
        # first half of row 5. All outputs are complete 16-byte vectors.
        values = tl.inline_asm_elementwise(
            ASM,
            CON,
            operands,
            dtype=(tl.uint32,) * 15 + (tl.float32,) * 128 + (tl.uint32,) * 5,
            is_pure=False,
            pack=1,
        )
        _store_k10(values, K10_N)
    elif K02_M:
        values = tl.inline_asm_elementwise(
            ASM,
            CON,
            operands,
            dtype=(tl.uint32,) * 15
            + (tl.float32,) * 96
            + (tl.uint32,)
            + (tl.float32,) * 50,
            is_pure=False,
            pack=1,
        )
        _store_k02(values, K02_M, K02_N, c)
    elif WIDE_N:
        values = tl.inline_asm_elementwise(
            ASM,
            CON,
            operands,
            dtype=(tl.uint32,) * 15
            + (tl.float32,) * 128
            + (tl.uint32,)
            + (tl.float32,) * 24,
            is_pure=False,
            pack=1,
        )
        _store_wide(values, WIDE_N, c)
    elif SMALL_M_BLOCK_N == 96 and SMALL_M_ROWS > 16:
        layout: tl.constexpr = tle.gpu.BlockEncoding([1], [64], [4], [0])
        tid = tle.gpu.set_layout(tl.arange(0, 256), layout)
        lane, wave = tid % 64, tid // 64
        base = (lane % 4) * 1040 + (lane // 4 % 4) * 128 + lane // 16 * 16
        skew = tl.where(lane % 16 + lane // 16 >= 16, 1024, 0)
        x = base + (wave % 2) * 512
        y = base + (wave // 2) * 512 + 12288
        idx = wave + 4 * (lane // 8)
        byte = (lane % 8) * 16 + 16
        addr_args = (
            x,
            y,
            x - skew * (wave % 2),
            y - skew * (wave // 2),
            idx,
            byte,
            idx * 8192 + byte,
            wave * 0x10400,
        )
        for j in tl.static_range(8):
            operands += [addr_args[j].to(tl.float32, bitcast=True)]
        values = tl.inline_asm_elementwise(
            ASM,
            CON,
            operands,
            dtype=(tl.uint32,) * 15 + (tl.float32,) * 12,
            is_pure=False,
            pack=1,
        )
        _store_k25(values, SA, SB, C, SMALL_M_ROWS, SMALL_M_N, tid)
    elif SMALL_M_ROWS:
        layout: tl.constexpr = tle.gpu.BlockEncoding([1], [64], [4], [0])
        tid = tle.gpu.set_layout(tl.arange(0, 256), layout)
        col = tl.program_id(0) * SMALL_M_BLOCK_N + tid % 16
        if SMALL_M_BLOCK_N == 96:
            col += 32 * (tid // 64)
        row = tid % 64 // 16
        if SMALL_M_BLOCK_N == 96:
            active = (tid < 192) & (col < SMALL_M_N)
        else:
            active = tid < 64
        # Keep scale loads ahead of the assembly block. The output wave holds
        # one accumulator per row for each of its two columns.
        col_scale0 = tl.load(SB + col, active, 0.0)
        col_scale1 = tl.load(SB + col + 16, active, 0.0)
        row_scales = ()
        for j in tl.static_range(SMALL_M_ROWS // 4):
            row_scales += (tl.load(SA + row + 4 * j, active, 0.0),)
        num_accumulators: tl.constexpr = 8 if SMALL_M_ROWS <= 16 else 16
        wave = tid // 64
        lane = tid % 64
        if SMALL_M_BLOCK_N == 96:
            # K24 transposes 16-byte vectors in a padded 16x16 panel.
            q, r = tid // 16, tid % 16
            operands += [
                tid,
                272 * r + 16 * q,
                272 * q + 16 * r,
                q * 8192 + 16 * r + 16,
            ]
        else:
            c, r = lane % 16, lane // 16
            base = 1040 * (c % 4) + 256 * (c // 4) + 16 * r + 64 * wave
            read = base - tl.where((wave == 3) & (c + r >= 16), 1024, 0)
            offset = (wave + 4 * r) * 5120 + 16 * (c + 1)
            partial = lane * 16 + wave * (2048 if SMALL_M_ROWS <= 16 else 4096)
            operands += [tid, read, offset, partial]
        values = tl.inline_asm_elementwise(
            ASM,
            CON,
            operands,
            dtype=(tl.uint32,) * 15 + (tl.float32,) * num_accumulators,
            is_pure=False,
            pack=1,
        )
        for j in tl.static_range(SMALL_M_ROWS // 4):
            offset = (row + 4 * j) * SMALL_M_N + col
            tl.store(
                C + offset,
                values[15 + (j // 4) * 8 + j % 4] * (col_scale0 * row_scales[j]),
                active,
            )
            tl.store(
                C + offset + 16,
                values[19 + (j // 4) * 8 + j % 4] * (col_scale1 * row_scales[j]),
                active,
            )
    else:
        tl.inline_asm_elementwise(
            ASM,
            CON,
            operands,
            dtype=(tl.uint32,) * 15 + (tl.float32, tl.uint32),
            is_pure=False,
            pack=1,
        )


# ---- Hardware and tensor eligibility, specialized launches ----


def _asm_eligible(a, b, sa, sb, c):
    m, k = a.shape
    kb, n = b.shape
    if (
        kb != k
        or a.dtype != torch.float8_e4m3fn
        or b.dtype != a.dtype
        or a.stride() != (k, 1)
        or b.stride() != (1, k)
        or c.shape != (m, n)
        or c.dtype != torch.bfloat16
        or not c.is_contiguous()
        or sa.shape != (m,)
        or sb.shape != (n,)
        or sa.dtype != torch.float32
        or sb.dtype != torch.float32
        or not sa.is_contiguous()
        or not sb.is_contiguous()
        or not a.is_cuda
        or any(t.device != a.device for t in (b, c, sa, sb))
        or any(t.data_ptr() % 16 for t in (a, b, c, sa, sb))
    ):
        return False
    arch = getattr(torch.cuda.get_device_properties(a.device), "gcnArchName", "")
    return arch.split(":")[0] == "gfx938"


def _k11_eligible(a, b, sa, sb, c):
    return _asm_family_eligible(_Family.K11, a, b, sa, sb, c)


@lru_cache(maxsize=2)
def _supports_asm_launch(num_warps):
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import make_backend

    backend = make_backend(GPUTarget("hip", "gfx938", 64))
    try:
        options = backend.parse_options(
            {"num_warps": num_warps, "enable_scalar_asm_workgroup": True}
        )
    except (AssertionError, ValueError):
        return False
    return (
        getattr(options, "enable_scalar_asm_workgroup", False)
        and options.num_warps == num_warps
    )


def _k12_eligible(a, b, sa, sb, c):
    return _asm_family_eligible(_Family.K12, a, b, sa, sb, c)


def _k13_eligible(a, b, sa, sb, c):
    return _asm_family_eligible(_Family.K13, a, b, sa, sb, c)


def _matches_shape(family, m, n, k):
    shape = (m, n, k)
    if family == _Family.K11:
        return shape in _K11_SHAPES
    if family == _Family.K12:
        return shape == _K12_SHAPE
    if family == _Family.K13:
        return shape in _K13_SHAPES or (
            (n, k) == (32768, 1280) and 232 <= m <= 1024 and m % 8 == 0
        )
    if family in _WQKV_ASM_SHAPES:
        return shape == _WQKV_ASM_SHAPES[family]
    if family in _SMALL_M_FAMILIES:
        nk = (1792, 5120) if family in (_Family.K16, _Family.K17) else (5120, 8192)
        return (n, k) == nk and m in (
            (8, 16) if family in (_Family.K16, _Family.K24) else (24, 32)
        )
    if family == _Family.K23:
        return shape == (128, 5120, 8192)
    if family == _Family.K07:
        return shape == (256, 5120, 8192)
    aligned_rows = m % 8 == 0
    # K07 and K11 retain their existing precise-shape routes.
    wo_tail = (
        family == _Family.K02
        and (n, k) == (5120, 8192)
        and 232 <= m <= 1024
        and m != 256
    )
    engram_tail = (
        family in (_Family.K14, _Family.K14_CACHE)
        and (n, k) == (25600, 6144)
        and 120 <= m <= 1024
        and m != 128
    )
    return shape in _ADDITIONAL_ASM_SHAPES[
        _Family.K14 if family == _Family.K14_CACHE else family
    ] or (aligned_rows and (wo_tail or engram_tail))


def _asm_family_eligible(family, a, b, sa, sb, c):
    m, k = a.shape
    if not _matches_shape(family, m, b.shape[1], k) or not _asm_eligible(
        a, b, sa, sb, c
    ):
        return False
    waves = _SPECS[family].waves
    return waves not in (10, 12) or _supports_asm_launch(waves)


def _k11_launch(a, b, sa, sb, c):
    m, k = a.shape
    n = b.shape[1]
    if not _k11_eligible(a, b, sa, sb, c):
        raise ValueError("unsupported K11 tensor contract")
    asm, con = _asm_program(m, n, k, _Family.K11, compiler_store=True)
    return _asm_gemm[(n // 256, m // 128, 1)](
        a,
        b,
        c,
        sa,
        sb,
        asm,
        con,
        WIDE_N=n,
        OUTPUT_M=m,
        OUTPUT_N=n,
        DESC_STRIDE=_descriptor_stride(k),
        WS8=True,
        TILE_M=128,
        TILE_K=k,
        GROUP_ROWS=m // 128,
        num_warps=8,
        num_stages=1,
    )


def _asm_launch(a, b, sa, sb, c, family, writeback_flags):
    m, k = a.shape
    n = b.shape[1]
    spec = _SPECS[family]
    block_m, block_n, _ = spec.tile
    num_warps = spec.waves
    # K12 exits invalid 32-row waves after the last barrier. Other vector
    # stores require full M tiles.
    wide = (
        family == _Family.K12
        or (family == _Family.K13 and (m, n, k) in _K13_SHAPES)
        or (
            family == _Family.K14
            and writeback_flags
            and (m, n, k) in _ADDITIONAL_ASM_SHAPES[_Family.K14]
        )
    )
    asm, con = _asm_program(m, n, k, family, writeback_flags, compiler_store=wide)
    options = {"enable_scalar_asm_workgroup": True} if num_warps in (10, 12) else {}
    return _asm_gemm[(triton.cdiv(n, block_n), triton.cdiv(m, block_m), 1)](
        a,
        b,
        c,
        sa,
        sb,
        asm,
        con,
        PANEL_N=n if family in _PANEL_FAMILIES else 0,
        PANEL_BN=block_n if family in _PANEL_FAMILIES else 0,
        SHORT_N=n if family in _SHORT_OUTPUTS else 0,
        SHORTS=_SHORT_OUTPUTS.get(family, 0),
        K10_N=n if family == _Family.K10 else 0,
        K02_M=m if family == _Family.K02 else 0,
        K02_N=n if family == _Family.K02 else 0,
        WIDE_N=n if wide else 0,
        OUTPUT_M=m,
        OUTPUT_N=n,
        TILE_K=k,
        TILE_N=block_n,
        WS8=family in (_Family.K07, _Family.K10, _Family.K05),
        PHYSICAL=num_warps in (10, 12),
        DESC_STRIDE=_descriptor_stride(k, family),
        TILE_M=block_m,
        GROUP_ROWS=(
            triton.cdiv(m, block_m)
            if family in (_Family.K12, _Family.K02, _Family.K09, _Family.K14)
            else 0
        ),
        SMALL_M_ROWS=m if family in _SMALL_M_FAMILIES else 0,
        SMALL_M_N=n if family in _SMALL_M_FAMILIES else 0,
        SMALL_M_BLOCK_N=block_n if family in _SMALL_M_FAMILIES else 0,
        num_warps=num_warps,
        num_stages=1,
        **options,
    )


# ---- FlagTune candidates, validation and execution ----


def _validate(a, b, scale_a, scale_b):
    if not all(isinstance(x, torch.Tensor) for x in (a, b, scale_a, scale_b)):
        raise TypeError("A, B and scales must be tensors")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("expected A[M,K] and B[K,N]")
    if a.dtype not in _FP8 or b.dtype not in _FP8:
        raise TypeError("A and B must be prequantized FP8")
    if a.device.type != "cuda" or any(
        x.device != a.device for x in (b, scale_a, scale_b)
    ):
        raise ValueError("inputs and scales must be on the same Hygon device")
    m, k = a.shape
    n = b.shape[1]
    for scale, size, name in ((scale_a, m, "A"), (scale_b, n, "B")):
        if scale.numel() != 1 and scale.numel() != size:
            raise ValueError(
                f"expected scalar or per-{name} scale, got {tuple(scale.shape)}"
            )
        if scale.dtype != torch.float32:
            raise ValueError("scales must be FP32 tensors")
    return m, n, k


_KEYS = ["M", "N", "K", "SA_SCALAR", "SB_SCALAR", "DEVICE"]
_ARGS = ["A", "B", "SA", "SB", "C", *_KEYS]
_LOCK = threading.RLock()


def _use_stream(m, n, k):
    return m <= 8 and n <= 1024 and k >= 4096


def _indexer_tiled_eligible(family, a, b, sa, sb, c):
    (first_m, last_m), *_ = _INDEXER_TILED[family]
    return (
        first_m <= a.shape[0] <= last_m
        and (b.shape[1], a.shape[1]) == (4096, 1280)
        and _asm_eligible(a, b, sa, sb, c)
    )


def _pipeline(
    A,
    B,
    SA,
    SB,
    C,
    M,
    N,
    K,
    SA_SCALAR,
    SB_SCALAR,
    DEVICE,
    BLOCK_M,
    BLOCK_N,
    BLOCK_K,
    GROUP_M,
    SPLIT_K,
    num_warps,
    num_stages,
    FAMILY=0,
    **unused,
):
    if FAMILY == _Family.K11:
        _k11_launch(A, B, SA, SB, C)
        return C
    if FAMILY in _SPECS:
        spec = _SPECS[FAMILY]
        if (
            (BLOCK_M, BLOCK_N, BLOCK_K) != spec.tile
            or (GROUP_M, num_warps, SPLIT_K, num_stages)
            != (spec.group_m, spec.waves, 1, 1)
            or not _asm_family_eligible(FAMILY, A, B, SA, SB, C)
        ):
            raise ValueError(
                "unsupported FP8 assembly configuration or tensor contract"
            )
        _asm_launch(
            A,
            B,
            SA,
            SB,
            C,
            int(_Family.K14) if FAMILY == _Family.K14_CACHE else FAMILY,
            FAMILY == _Family.K14_CACHE,
        )
        return C
    kernel_options = {}
    if FAMILY in _INDEXER_TILED:
        _, *geometry = _INDEXER_TILED[FAMILY]
        if (
            (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, num_stages)
            != tuple(geometry)
            or SPLIT_K != 1
            or not _indexer_tiled_eligible(FAMILY, A, B, SA, SB, C)
        ):
            raise ValueError("unsupported FP8 indexer configuration or tensor contract")
        kernel_options.update(CHAIN_DOT=True)
        if FAMILY in (_Family.INDEX_SMALL, _Family.INDEX_SCALE, _Family.INDEX_UNROLL):
            kernel_options.update(
                LOOP_UNROLL=2, SCALE_ASM=FAMILY == _Family.INDEX_SCALE
            )
        if FAMILY in (_Family.INDEX_LARGE, _Family.INDEX_PRIORITY, _Family.INDEX_WAVE):
            kernel_options.update(
                mmac_layout_force=1,
                WAVE_PRIORITY=FAMILY in (_Family.INDEX_PRIORITY, _Family.INDEX_WAVE),
            )
        if FAMILY in (
            _Family.INDEX_UNROLL,
            _Family.INDEX_MASKED,
            _Family.INDEX_WAVE,
            _Family.INDEX_TAIL,
        ):
            kernel_options.update(
                FIXED_INDEXER_NK=True,
                PAD_M_LOAD=FAMILY in (_Family.INDEX_MASKED, _Family.INDEX_TAIL),
            )
    elif FAMILY not in (_Family.DEFAULT, _Family.TILED):
        raise ValueError("unsupported FP8 kernel family")
    # FAMILY=0 retains the existing routing; FAMILY=1 competes with it
    # using tiled GEMM in the narrow-N domain.
    stream = FAMILY == _Family.DEFAULT and _use_stream(M, N, K)
    tiles = triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N)
    params = dict(
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        GROUP_M=GROUP_M,
        EVEN_M=M % BLOCK_M == 0,
        EVEN_N=N % BLOCK_N == 0,
        EVEN_K=K % BLOCK_K == 0,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    scales = dict(
        SA_SCALAR=SA_SCALAR,
        SB_SCALAR=SB_SCALAR,
        SA_STRIDE=SA.stride(0),
        SB_STRIDE=SB.stride(0),
    )
    strides = (*A.stride(), B.stride(1), B.stride(0))
    # A launch-local workspace also has the correct lifetime for Graph replay.
    partial = (
        torch.empty((SPLIT_K, M, N), device=A.device, dtype=torch.float32)
        if SPLIT_K > 1
        else C
    )
    if stream:
        _stream_kernel[(triton.cdiv(N, BLOCK_N), SPLIT_K)](
            A,
            B,
            SA,
            SB,
            partial,
            C,
            M,
            N,
            K,
            *strides,
            *C.stride(),
            BN=BLOCK_N,
            BK=BLOCK_K,
            SK=SPLIT_K,
            **scales,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        if SPLIT_K > 1:
            _stream_reduce[(triton.cdiv(M * N, 1024),)](
                partial, C, M * N, SK=SPLIT_K, BLOCK=1024, num_warps=4
            )
    elif SPLIT_K == 1:
        _mm_w8a8_fp8_kernel[(tiles,)](
            A,
            B,
            SA,
            SB,
            C,
            M,
            N,
            K,
            *strides,
            *C.stride(),
            **params,
            **scales,
            **kernel_options,
        )
    else:
        _splitk_kernel[(tiles * SPLIT_K,)](
            A, B, partial, M, N, K, *strides, SPLIT_K=SPLIT_K, **params
        )
        _splitk_reduce[(triton.cdiv(M * N, 1024),)](
            partial,
            SA,
            SB,
            C,
            M,
            N,
            *C.stride(),
            BLOCK=1024,
            SPLIT_K=SPLIT_K,
            OUT_BF16=C.dtype == torch.bfloat16,
            **scales,
            num_warps=4,
        )
    return C


class _Pipeline:
    fn = staticmethod(_pipeline)
    arg_names = _ARGS
    run = staticmethod(_pipeline)


def _prune(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    m, n, k = (args[key] for key in ("M", "N", "K"))
    narrow = _use_stream(m, n, k)
    tensors = tuple(args.get(name) for name in ("A", "B", "SA", "SB", "C"))
    has_tensors = all(tensor is not None for tensor in tensors)
    seen_stream = set()
    legal = []
    for config in configs:
        meta = config.kwargs
        family = meta.get("FAMILY", 0)
        if family in _INDEXER_TILED:
            if has_tensors and _indexer_tiled_eligible(family, *tensors):
                legal.append(config)
            continue
        if family in _SPECS:
            if has_tensors and _asm_family_eligible(family, *tensors):
                legal.append(config)
            continue
        if family not in (_Family.DEFAULT, _Family.TILED) or (
            family == _Family.TILED and not narrow
        ):
            continue
        stream = family == _Family.DEFAULT and narrow
        bm, bn, bk, sk = (
            meta[key] for key in ("BLOCK_M", "BLOCK_N", "BLOCK_K", "SPLIT_K")
        )
        if not stream and bm * bn < 256 * config.num_warps:
            continue
        if bm > max(16, triton.next_power_of_2(m)) * 2:
            continue
        if sk > 1 and (sk > triton.cdiv(k, bk) or sk * m * n * 4 > 64 * 1024**2):
            continue
        if stream:
            # The swapped kernel has a fixed 16-row fragment and no GROUP_M.
            signature = (bn, bk, sk, config.num_warps, config.num_stages)
            if signature in seen_stream:
                continue
            seen_stream.add(signature)
        legal.append(config)
    return legal


def _asm_configs(family):
    return runtime.get_tuned_config(_ASM_CONFIG_NAMES[family]) if family else []


def _extra_configs(family):
    if family in _INDEXER_CONFIG_NAMES:
        return runtime.get_tuned_config(_INDEXER_CONFIG_NAMES[family])
    return _asm_configs(family)


class _PipelineTuner(LibTuner.get("flagtune")):
    def __init__(self, *args, asm_family=0, **kwargs):
        self.asm_family = asm_family
        super().__init__(*args, **kwargs)

    @cached_property
    def cache_key(self):
        backend = Path(__file__).parent.parent
        files = (
            Path(__file__),
            backend / "tune_configs.yaml",
            backend / "mm_w8a8_fp8_hygon_expand.yaml",
        )
        return hashlib.sha256(b"".join(path.read_bytes() for path in files)).hexdigest()

    def _flagtune_configs_for_mode(self, op_name, mode):
        configs, strategy = super()._flagtune_configs_for_mode(op_name, mode)
        if mode is runtime.TuningMode.EXPANDED:
            configs = [
                *configs,
                *_extra_configs(self.asm_family),
            ]
        return configs, strategy


@lru_cache(maxsize=len(_ASM_CONFIG_NAMES) + len(_INDEXER_CONFIG_NAMES) + 1)
def _get_tuner(asm_family=0):
    configs = [
        *runtime.get_tuned_config("mm_w8a8_fp8"),
        *_extra_configs(asm_family),
    ]
    tuner = _PipelineTuner(
        _Pipeline(),
        _ARGS,
        configs,
        _KEYS,
        None,
        None,
        strategy="default",
        prune_configs_by={"early_config_prune": _prune},
        warmup=5,
        rep=10,
        use_cuda_graph=True,
        flagtune_op_name="mm_w8a8_fp8",
        flagtune_expand_op_name="mm_w8a8_fp8_hygon",
        asm_family=asm_family,
    )
    return tuner


def _run(a, b, scale_a, scale_b, out, m, n, k):
    if m == 0 or n == 0:
        return out
    sa, sb = scale_a.reshape(-1), scale_b.reshape(-1)
    with torch_device_fn.device(a.device), _LOCK:
        family = 0
        for candidate in _ASM_CONFIG_NAMES:
            if (
                candidate == _Family.K11
                and os.getenv("FLAGGEMS_HYGON_FP8_K11_LAB", "1") != "1"
            ):
                continue
            if _asm_family_eligible(candidate, a, b, sa, sb, out):
                family = candidate
                break
        if not family:
            for candidate in _INDEXER_CONFIG_NAMES:
                if _indexer_tiled_eligible(candidate, a, b, sa, sb, out):
                    family = candidate
                    break
        tuner = _get_tuner(family)
        tuner.apply_flagtune()
        tuner.run(
            a, b, sa, sb, out, m, n, k, sa.numel() == 1, sb.numel() == 1, str(a.device)
        )
    return out


# ---- Public API ----


def mm_w8a8_fp8(a, b, scale_a, scale_b, out_dtype=torch.bfloat16):
    """Compute (A @ B) * scale_a * scale_b from prequantized FP8 inputs.

    A is [M,K] and B is [K,N] in any stride order that keeps one of them
    contiguous along K. Scales are FP32 and may be scalar or per-token ([M])
    / per-channel ([N]). Quantization is the caller's responsibility.
    """
    m, n, k = _validate(a, b, scale_a, scale_b)
    if out_dtype not in _FLOATS:
        raise TypeError("unsupported output dtype")
    out = torch.empty((m, n), device=a.device, dtype=out_dtype)
    return _run(a, b, scale_a, scale_b, out, m, n, k)


def mm_w8a8_fp8_out(a, b, scale_a, scale_b, *, out):
    """``torch._scaled_mm.out``-compatible variant with a caller-owned output."""
    m, n, k = _validate(a, b, scale_a, scale_b)
    if not isinstance(out, torch.Tensor) or out.dtype not in _FLOATS:
        raise TypeError("out must be an FP16/BF16/FP32 tensor")
    if out.shape != (m, n) or out.device != a.device or not out.is_contiguous():
        raise ValueError("out must be contiguous [M,N] on the input device")
    return _run(a, b, scale_a, scale_b, out, m, n, k)
