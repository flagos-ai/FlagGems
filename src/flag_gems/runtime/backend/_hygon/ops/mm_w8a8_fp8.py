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
eligible gfx938 tensors the tuner also compares compatible assembly schedules
and indexer specializations. YAML selects candidates, not arbitrary changes
to assembly tile sizes. FAMILY values are
persistent tuning IDs. The assembly ABI is shared by _build_asm_constraints
and _asm_gemm. Scales are applied after the K reduction."""

import hashlib
import json
import os
import re
import sys
import threading
import weakref
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from enum import IntEnum
from functools import cached_property, lru_cache
from pathlib import Path
from typing import NamedTuple

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl
import yaml
from triton.language.extra.hip import libdevice as hcu_libdevice

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._hygon import _fp8_host
from flag_gems.runtime.flagtune import _flagtune_state_key
from flag_gems.utils.libentry import (
    LibTuner,
    LibTunerRunMode,
    _hold_benchmark_value,
    _TritonOutOfResources,
    libentry,
)

_FLOATS = (torch.float16, torch.bfloat16, torch.float32)
_FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)
_OUTPUT_DTYPES = _FLOATS + _FP8


# ---- Family IDs and fixed schedule contracts ----


class _Algorithm(IntEnum):
    """Dense FlagTune wire IDs. YAML refers to names only."""

    DEFAULT = 0
    TILED = 1
    BUFFERED = 2
    INDEXER = 3
    DIRECT_LDS = 4
    DIRECT_LDS_SMALL_M = 5
    LOCAL_SPLIT_K = 6
    LOCAL_SPLIT_K_WIDE = 7
    WS_PANEL = 8
    WS_DEEP = 9
    WS_WIDE = 10
    WS_RECT = 11
    WS_TRANSPOSED = 12


def _resolve_configs(configs):
    """Do not mutate the runtime's shared YAML configuration objects."""
    result = deepcopy(configs)
    for cfg in result:
        name = cfg.kwargs["FAMILY"]
        cfg.kwargs["FAMILY"] = int(
            _Algorithm[name] if isinstance(name, str) else _Algorithm(name)
        )
    return result


def _tuned(name):
    return _resolve_configs(runtime.get_tuned_config(name))


class _Geometry(NamedTuple):
    bm: int
    bn: int
    bk: int
    group: int
    waves: int
    stages: int


def _geometry(cfg):
    p = cfg.kwargs
    return _Geometry(
        p["BLOCK_M"],
        p["BLOCK_N"],
        p["BLOCK_K"],
        p["GROUP_M"],
        cfg.num_warps,
        cfg.num_stages,
    )


class _Plan(NamedTuple):
    """Tile identity shared by tuning, eligibility checks and ISA generation.

    BK and wave counts are fixed by each assembly ABI and checked at registration.
    Generic kernels and the Indexer group their configurations by algorithm.
    """

    algorithm: _Algorithm
    bm: int = 0
    bn: int = 0
    # LONG_K is the grouped WS_WIDE addressing variant, not a runtime K threshold.
    long_k: bool = False

    @property
    def producers(self):
        return (
            4
            if self.algorithm
            in (
                _Algorithm.WS_WIDE,
                _Algorithm.WS_PANEL,
                _Algorithm.WS_RECT,
                _Algorithm.WS_DEEP,
                _Algorithm.WS_TRANSPOSED,
            )
            else 0
        )

    @property
    def consumers(self):
        if self.algorithm == _Algorithm.WS_DEEP:
            return self.bm // 16
        if self.algorithm == _Algorithm.WS_TRANSPOSED:
            return self.bn // 32
        if self.algorithm in (_Algorithm.WS_WIDE, _Algorithm.WS_RECT):
            return self.bm // 32
        # Non-assembly groups have no fixed wave count.
        return 4 if self.bm else 0

    @property
    def strips(self):
        # 32 columns per strip for BK128, 16 for BK256. Transposed swaps M/N.
        if self.algorithm == _Algorithm.WS_TRANSPOSED:
            return self.bm // 32
        return self.bn // (16 if self.algorithm == _Algorithm.WS_DEEP else 32)

    @property
    def narrow_deep(self):
        return self.algorithm == _Algorithm.WS_DEEP and self.bn == 96

    @property
    def packed_deep(self):
        return self.algorithm == _Algorithm.WS_DEEP and self.bn == 128

    @property
    def panel_output(self):
        return self.algorithm == _Algorithm.WS_RECT or self.narrow_deep

    @property
    def short_outputs(self):
        if self.packed_deep:
            return 32
        if self.algorithm == _Algorithm.DIRECT_LDS:
            return self.bm * self.bn // (4 * 64)
        return 0

    @property
    def small_m(self):
        return self.algorithm in (
            _Algorithm.LOCAL_SPLIT_K,
            _Algorithm.LOCAL_SPLIT_K_WIDE,
            _Algorithm.DIRECT_LDS_SMALL_M,
        )

    def grouped(self, k):
        a = self.algorithm
        return (
            (a == _Algorithm.WS_WIDE and (self.bm < 256 or self.long_k))
            or a == _Algorithm.WS_TRANSPOSED
            or (a == _Algorithm.WS_RECT and self.bm == 256)
            or (a == _Algorithm.WS_PANEL and self.bm == 128 and k == 8192)
        )

    def descriptor_stride(self, k):
        # For these projections one index per row removes the residual
        # byte offset from indexed loads and keeps bounds in row units.
        if k == 5120 and self.algorithm in (
            _Algorithm.WS_RECT,
            _Algorithm.WS_TRANSPOSED,
        ):
            return k
        if self.algorithm == _Algorithm.WS_DEEP and self.bm == 128:
            if (self.narrow_deep and k == 2304) or (self.packed_deep and k == 5120):
                return k
        if self.algorithm == _Algorithm.WS_WIDE and self.bm == 256:
            return k if k == 8192 and not self.long_k else 1024
        return 1 << (k.bit_length() - 1)

    def compiler_store(self, m, n, k, writeback):
        if self.algorithm != _Algorithm.WS_WIDE:
            return False
        if self.bm == 192:
            return m % 32 == 0
        if m % self.bm:
            return False
        if self.long_k:
            return writeback
        return self.bm == 128 or _in_domain("SQUARE_VECTOR_STORE", m, n, k)


def _plan(algorithm, bm, bn, long_k=0):
    a = _Algorithm(algorithm)
    if long_k not in (0, 1) or (long_k and (a != _Algorithm.WS_WIDE or bm != 256)):
        raise ValueError("LONG_K requires a 256-row WS_WIDE tile")
    if a in (
        _Algorithm.DEFAULT,
        _Algorithm.TILED,
        _Algorithm.BUFFERED,
        _Algorithm.INDEXER,
    ):
        return _Plan(a)
    return _Plan(a, bm, bn, bool(long_k))


def _config_plan(cfg):
    p = cfg.kwargs
    return _plan(p["FAMILY"], p["BLOCK_M"], p["BLOCK_N"], p.get("LONG_K", 0))


_POLICY_PATH = Path(__file__).resolve().parents[1] / "mm_w8a8_fp8_policy.yaml"


@lru_cache(maxsize=1)
def _policy():
    with _POLICY_PATH.open(encoding="utf-8") as src:
        policy = yaml.safe_load(src)
    allowed = {
        "m",
        "n",
        "k",
        "m_multiple",
        "n_multiple",
        "k_multiple",
        "m_values",
        "exclude_m",
    }
    # Bind performance windows to tile parameters, independently of ABI checks.
    tiles = {}
    for name, variants in policy["tiles"].items():
        for item in variants:
            if item.keys() - {"bm", "bn", "long_k", "shapes"}:
                raise ValueError(f"Invalid FP8 tile fields: {item}")
            plan = _plan(
                _Algorithm[name], item["bm"], item["bn"], item.get("long_k", 0)
            )
            if plan in tiles or not item["shapes"]:
                raise ValueError(f"Duplicate or empty FP8 tile policy: {plan}")
            tiles[plan] = item["shapes"]
    policy["tiles"] = tiles
    for rules in (
        *policy["domains"].values(),
        *tiles.values(),
        policy["indexer"].values(),
    ):
        for rule in rules:
            if not rule or rule.keys() - allowed:
                raise ValueError(f"Invalid FP8 dispatch rule: {rule}")
    return policy


def _matches_domain(m, n, k, rule):
    """All dimensions in a rule must match. Endpoints are inclusive."""
    for axis, value in zip("mnk", (m, n, k)):
        bound = rule.get(axis)
        if isinstance(bound, list):
            lo, hi = bound
            if value < lo or (hi is not None and value > hi):
                return False
        elif bound is not None and value != bound:
            return False
        if value % rule.get(axis + "_multiple", 1):
            return False
    return ("m_values" not in rule or m in rule["m_values"]) and m not in rule.get(
        "exclude_m", ()
    )


@lru_cache(maxsize=8192)
def _in_domain(name, m, n, k):
    return any(_matches_domain(m, n, k, rule) for rule in _policy()["domains"][name])


# Shape-specialized candidates share the validated K-contiguous BF16 contract.
# BUFFER_MODE requests a policy. A masked tile may retain two slots.
_BUFFER_MODES = {1: "sync", 2: "single", 3: "double"}


@lru_cache(maxsize=1)
def _supports_buffer_mode():
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import make_backend

    backend = make_backend(GPUTarget("hip", "gfx938", 64))
    try:
        options = backend.parse_options({"gemm_buffer_mode": "single"})
    except (AssertionError, TypeError, ValueError):
        return False
    return getattr(options, "gemm_buffer_mode", None) == "single"


def _buffer_domain(m, n, k):
    return _in_domain("BUFFERED", m, n, k)


def _indexer_sync_domain(m, n, k):
    # Older HCU backends only have a global async-copy switch.
    return _in_domain("SYNC_FALLBACK", m, n, k) and (
        _supports_buffer_mode() or not triton.knobs.hcu.use_async_copy
    )


def _buffer_candidate(m, n, k, bm, bn, bk, waves, mode):
    buffer = _policy()["buffer"]
    if n % bn or k % bk:
        return False
    if _buffer_domain(m, n, k) and _supports_buffer_mode():
        return (
            _in_domain("SMALL_BUFFER", m, n, k) == (bm == buffer["small_bm"])
        ) and not (_in_domain("SKIP_SINGLE", m, n, k) and mode == 2)
    return (
        _indexer_sync_domain(m, n, k)
        and [bm, bn, bk, waves, mode] == buffer["sync_fallback"]
    )


# ---- Generic Triton kernels ----


@triton.jit
def _buffered_gemm(
    A,
    B,
    SA,
    SB,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # Keep offsets affine so HCU can fold the lane swizzle into the source address.
    tl.static_assert(N % BN == 0 and K % BK == 0)
    pid = tl.program_id(0)
    i = pid // (N // BN) * BM + tl.arange(0, BM)
    j = pid % (N // BN) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for t in range(K // BK):
        k = tl.arange(0, BK) + BK * t
        ap = A + i[:, None] * K + k[None, :]
        if M % BM == 0:
            a = tl.load(ap)
        else:
            a = tl.load(ap, i[:, None] < M, 0.0)
        b = tl.load(B + j[None, :] * K + k[:, None])
        acc = tl.dot(a, b, acc)
    cp = C + N * i[:, None] + j[None, :]
    if M % BM == 0:
        acc = acc * tl.load(SA + i)[:, None] * tl.load(SB + j)[None, :]
        tl.store(cp, acc.to(tl.bfloat16))
    else:
        acc = acc * tl.load(SA + i, i < M, 0.0)[:, None] * tl.load(SB + j)[None, :]
        tl.store(cp, acc.to(tl.bfloat16), i[:, None] < M)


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

    if SK == 1:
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
    SINGLE_M_TILE: tl.constexpr = False,
):
    if FIXED_INDEXER_NK:
        N, K = 4096, 1280
        stride_am, stride_ak = 1280, 1
        stride_bn, stride_bk = 1280, 1
        stride_cm, stride_cn = 4096, 1
    pid = tl.program_id(axis=0)
    if SINGLE_M_TILE:
        # All CTAs cover the same rows. Only the column tile varies.
        pid_m = 0
        pid_n = pid
    else:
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


# WS_WIDE uses four producer waves and one consumer per 32 rows.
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
@ws_phases {compute_even} {compute_odd} {write_output}
"""


def _wide_schedule(plan, stride):
    return _WIDE_PIPELINE.format(
        a_flags=_stride_flags(stride),
        last_wave=plan.consumers - 1,
        phase=4 if plan.consumers == 8 else 2,
        compute_wave=".Lcompute_wave${:uid}",
        producer=_ws_producer(
            ".Lprefetch_b${:uid}", "@direct_to_lds 224 8 8", 8, 7, bounded=False
        ),
        write_output=".Lout${:uid}",
        compute_odd=".Lcompute_odd${:uid}",
        compute_even=".Lcompute_even${:uid}",
    )


# WS_TRANSPOSED gfx938 producer/consumer schedule derived from the matching hipBLASLt kernel.
_WS_TRANSPOSED_PIPELINE = (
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
s_cbranch_scc1 .Lws_transposed_compute${:uid}
"""
    + _ws_producer(".Lws_transposed_prefetch${:uid}", "@direct_to_lds 224 12 6", 12, 50)
    + """
.Lws_transposed_compute${:uid}:
@zero_vgprs 96
@indexed_panel 192 232 8
@ws_ready 8 7
s_and_b32 s70, 7, s73
s_cmp_ge_u32 s70, 4
@ws_phases .Lws_transposed_even${:uid} .Lws_transposed_odd${:uid} .Lws_transposed_store${:uid}
.Lws_transposed_store${:uid}:
"""
)


# WS_DEEP/WS_RECT/WS_RECT_LARGE/WS_PANEL/WS_DEEP_NARROW use four loader waves and indexed A loads.
# WS_DEEP_LARGE and WS_DEEP also accept five BK256 steps for the Indexer.
def _ws_inputs(plan):
    # Feed read-only addresses into the physical producer and consumer VGPRs.
    deep = plan.algorithm == _Algorithm.WS_DEEP
    strips = plan.strips
    producer, consumer = (128, 184) if deep else (224, 232)
    lds = (142, 144, 150, 149) if deep else (242, 244, 247, 249)
    count = 4 if plan.algorithm == _Algorithm.WS_PANEL and plan.bm == 64 else 8
    return (
        *lds,
        *range(producer, producer + strips),
        *range(consumer, consumer + count),
    )


def _lds_read128(dest, addr, offset=0, explicit_zero=False):
    suffix = f" offset:{offset}" if offset or explicit_zero else ""
    return f"ds_read_b128 v[{dest}:{dest + 3}], v{addr}{suffix}"


def _emit_direct_to_lds(first, descriptor, strips, m0_base=60, flags=""):
    yield f"s_mov_b32 m0, s{m0_base}"
    for strip in range(strips):
        if strip:
            yield "s_add_u32 m0, m0, 0x1000"
        yield f"buffer_load_dwordx4 v{first + strip}, s[{descriptor}:{descriptor + 3}], 0 offen{flags} lds"


def _panel_prefetch(plan, bk, k, accumulators, parts=4):
    # With aligned K, only the live descriptors are needed. B is bounded
    # in bytes (including the last N tile), A in rows plus a stride residual.
    deep = bk == 256
    waves = plan.consumers
    stride = plan.descriptor_stride(k)
    strips = plan.strips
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
@indexed_panel {96 if deep else 192} {index} 12 {parts}
@ws_ready 12 50
s_and_b32 s64, {waves - 1}, s73
s_cmp_ge_u32 s64, {waves // 2}
"""


_WS_RECT_LARGE_PIPELINE = """
@ws_phases .Lws_rect_large_even${:uid} .Lws_rect_large_odd${:uid} .Lout${:uid}
"""


# ---- Small M and workgroup-local reductions ----


# LOCAL_SPLIT_K splits K across four waves for 16x32 and 32x32 output tiles.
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


def _local_split_index_program(m, plan):
    # Reuse the local split scalar and register ABI with four output fragments.
    # Five K256 tiles. Four waves split each tile into K64 slices.
    # Each 20 KiB slot contains four B panels and a zero-padded A panel.
    code = _scalar_initialization(m, 4096, 1280, plan, False)
    code.extend(
        (
            "s_waitcnt lgkmcnt(0)",
            *_split_inputs(64),
            "v_lshrrev_b32_e32 v16, 6, v88",
            "v_readfirstlane_b32 s96, v16",
            "v_lshlrev_b32_e32 v48, 4, v88",
            "v_readfirstlane_b32 s100, v48",
            "s_lshl_b32 s64, s96, 16",
            "s_or_b32 s100, s100, s64",
        )
    )
    for i in range(1, 4):
        code.append(f"v_add_u32_e32 v{50+i}, {16*1280*i}, v50")

    def stage(tile):
        for i in range(5):
            desc, reg = (8, 50 + i) if i < 4 else (12, 50)
            offset = 20480 * (tile % 3) + 4096 * i
            yield f"s_add_u32 m0, s100, {offset}"
            yield f"buffer_load_dwordx4 v{reg}, s[{desc}:{desc+3}], 0 offen glc slc lds"
        for desc in (8, 12):
            yield from _ws_advance(desc, 7, bounded=True)

    for tile in range(3):
        code.extend(stage(tile))
    code.extend(_expand_asm_schedule("@zero_vgprs 16"))
    for tile in range(5):
        # Leave two younger slots in flight until the drain.
        code.extend((f"s_waitcnt vmcnt({5*min(4-tile,2)})", "s_barrier"))
        for i in range(5):
            code.append(_lds_read128(16 + 4 * i, 86, 20480 * (tile % 3) + 4096 * i))
        code.append("s_waitcnt lgkmcnt(0)")
        if tile < 2:
            code.append("s_barrier")
            code.extend(stage(tile + 3))
        for step in (0, 2):
            code.extend(_wo_b_emit_dot(f"@dot 4 0 {16+step} {32+step} 4 4 0"))
    # Same four-fragment reduction and accumulator ABI as LOCAL_SPLIT.
    code.extend(_small_m_asm_epilogue(32, 88))
    return _build_asm_constraints(code, plan, False)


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


def _small_m_ring(panels, phase_wave=None, extra=0):
    if extra not in (0, 2) or (extra and phase_wave is not None):
        raise ValueError("Invalid partial cycle for small-M LDS ring")
    # LOCAL_SPLIT_SMALL/LOCAL_SPLIT split K across waves. DIRECT_SMALL assigns waves to output panels,
    # with eight LDS reads but only four global loads per slot.
    split = phase_wave is not None
    reads = 2 + panels if split else 8
    loads = 2 + panels if split else 4

    def stage(slot):
        if split:
            return (f"@split_stage {panels} {slot}", "@update_a_and_b_extents")
        return (f"@direct_small_stage {slot}",)

    def read(slot):
        return (
            _split_lds_read(panels, slot) if split else (f"@direct_small_read {slot}",)
        )

    def cycle(drain=False, early=False, count=4):
        for pos in range(count):
            slot = (pos + extra) % 4 if drain else pos
            last = drain and pos == 3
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
                dot = (
                    "@direct_small_dot 36 68" if slot % 2 else "@direct_small_dot 12 60"
                )
            if not early:
                yield dot
            if not drain or pos < 2:
                pending = loads * (1 - pos if drain else 2)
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
    labels = (".Lsplit_late", ".Lsplit_early") if split else (".Ldirect_small_loop",)
    for early, name in enumerate(labels):
        label = name + "${:uid}"
        yield label + ":"
        yield from cycle(early=early)
        yield from _small_m_loop_back(label, 4, 4)
        if split and not early:
            yield "s_branch .Lsplit_drain${:uid}"
    if split:
        yield ".Lsplit_drain${:uid}:"
    # Consume the partial cycle before draining the four live slots. The
    # drain starts at the oldest slot, while waits count remaining loads.
    if extra:
        yield from cycle(count=extra)
    yield from cycle(drain=True)


def _split_32_schedule(panels):
    # LOCAL_SPLIT_SMALL/LOCAL_SPLIT use K=5120. Prime four slots, then process four groups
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


# LOCAL_SPLIT_WIDE uses four K waves and three output waves, one per 32 columns.
def _local_split_wide_schedule(k):
    # LOCAL_SPLIT_WIDE stages six B panels and one A panel through VGPRs. Preserve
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
        code.append(f"v_add_u32_e32 v{54 + panel}, {panel * 16 * k}, v54")
    code.extend(_split_inputs(96))
    code.append(f"s_mov_b32 s5, {k // 256}")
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
    code.extend(
        ("s_waitcnt lgkmcnt(0)", "s_barrier", ".Llocal_split_wide_next${:uid}:")
    )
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
            code.extend(_small_m_loop_back(".Llocal_split_wide_next${:uid}", 1, 2))
    code.extend(read)
    code.append("s_waitcnt lgkmcnt(0)")
    code.extend(dot)
    code.extend("""
v_lshrrev_b32_e32 v88, 6, v94
s_mov_b32 s76, 0x600
v_mul_lo_u32 v88, s76, v88
v_and_b32_e32 v89, 63, v94
v_lshlrev_b32_e32 v89, 2, v89
v_add_lshl_u32 v95, v89, v88, 2
""".strip().splitlines())
    code.extend(_publish_partials(95, 6))
    code.extend("""
s_cmp_eq_u32 s94, 3
s_cbranch_scc1 .Llocal_split_wide_done${:uid}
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
.Llocal_split_wide_done${:uid}:
""".strip().splitlines())
    return "\n".join(code)


# DIRECT_SMALL uses four 16 KiB slots for full K tiles. Each slot has
# three B panels followed by A. N can end with a partial tile.
def _direct_small_schedule(k):
    cycles, extra = divmod(k // 128, 4)
    return f"""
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
s_or_b32 s9, s9, {_stride_flags(k):#x}
s_mov_b64 s[12:13], s[34:35]
s_add_u32 s14, s26, 16
s_mov_b32 s15, 0x20000
s_mov_b32 s7, 0x80
s_add_u32 s96, s95, 0x3000
s_mov_b32 s5, {cycles * 4}
""" + "\n".join(_small_m_ring(3, extra=extra))


def _direct_small_stage(slot):
    yield from _expand_asm_schedule(f"@stage_direct_small {slot * 16384}")
    # B bounds count indexed rows. A bounds count bytes remaining.
    for reg in (8, 12):
        yield f"s_add_u32 s{reg}, s{reg}, s7"
        yield f"s_addc_u32 s{reg + 1}, s{reg + 1}, 0"
    yield "s_sub_u32 s14, s14, s7"


def _direct_small_read(slot):
    for half in range(2):
        offset = 16384 * slot + 64 * half
        first = 12 + 24 * (slot % 2) + 12 * half
        yield from _expand_asm_schedule(
            f"@read_lds128 3 {first} {104 + 3 * half} {offset} 4096"
        )
        addr = 105 + 3 * half
        yield _lds_read128(60 + 8 * (slot % 2) + 4 * half, addr, offset)


# ---- Panel and projection schedules ----

# WS_DEEP_NARROW uses complete K tiles and a bounded N tail.
_WS_DEEP_NARROW_PHASES = """
@ws_phases .Lws_deep_narrow_phase0${:uid} .Lws_deep_narrow_phase1${:uid} .Lws_deep_narrow_store${:uid}
.Lws_deep_narrow_store${:uid}:
@write_deep
"""


_WS_RECT_PIPELINE = """
@ws_phases .Lws_rect_even${:uid} .Lws_rect_odd${:uid} .Lws_rect_store${:uid}
.Lws_rect_store${:uid}:
@write_rect
"""


def _panel_scale_loads(n, block_n, *, ws_deep_narrow, tail_m=False):
    # Each column scale covers a 16-column group for this lane.
    if ws_deep_narrow:
        rows, row_base, col_base, addr = 4, 104, 108, 232
        wait, target = "2", "2f"
    else:
        rows, row_base, col_base, addr = 8, 108, 96, 250
        wait = target = ".Lws_rect_wait_scales${:uid}"
    if tail_m:
        yield "s_mov_b64 s[12:13], s[94:95]"
        yield "s_lshl_b32 s14, s46, 2"
    for row in range(rows):
        if tail_m:
            yield f"buffer_load_dword v{row_base + row}, v{addr + 1}, s[12:15], 0 offen offset:{16 * row}"
            continue
        yield f"global_load_dword v{row_base + row}, v{addr + 1}, s[94:95] offset:{16 * row}"
    tail_groups = (n % block_n or block_n) // 16
    for col in range(block_n // 16):
        if col == tail_groups:
            yield f"s_cmp_eq_u32 s2, {triton.cdiv(n, block_n) - 1}"
            yield f"s_cbranch_scc1 {target}"
        yield f"global_load_dword v{col_base + col}, v{addr}, s[92:93] offset:{64 * col}"
    yield f"{wait}:"
    yield "s_waitcnt vmcnt(0)"


_WS_PANEL_PHASES = """
@ws_phases .Lws_panel_even${:uid} .Lws_panel_odd${:uid} .Lws_panel_store${:uid}
.Lws_panel_store${:uid}:
@projection_scale_load
"""


_WS_DEEP_PHASES = """
@ws_phases .Lws_deep_even${:uid} .Lws_deep_odd${:uid} .Lws_deep_store${:uid}
.Lws_deep_store${:uid}:
@projection_scale_load
"""


# DIRECT_LINEAR and DIRECT_INDEXED target aligned 1792x5120 projections. Both have a four-slot
# LDS ring and two register banks. DIRECT_LINEAR uses a linear B descriptor, while
# DIRECT_INDEXED uses indexed addressing on both operands.
def _projection_ring(wide):
    bk = 64 if wide else 128
    banks = ((64, 80), (128, 144)) if wide else ((16, 80), (102, 118))

    def stage(slot):
        offset = slot * 16384
        if wide:
            yield f"@stage_direct_indexed {offset}"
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
            # DIRECT_INDEXED uses indexed descriptors. Advancing K never changes the row limits.
            for ptr in (8, 12):
                yield f"s_add_u32 s{ptr}, s{ptr}, 64"
                yield f"s_addc_u32 s{ptr + 1}, s{ptr + 1}, 0"
        else:
            # Only DIRECT_LINEAR B is byte-addressed. Its limit shrinks by BK bytes.
            for ptr in (8, 12):
                yield f"s_add_u32 s{ptr}, s{ptr}, 128"
                yield f"s_addc_u32 s{ptr + 1}, s{ptr + 1}, 0"
            yield "s_sub_u32 s10, s10, s7"

    def read(slot):
        a, b = banks[slot % 2]
        offset = slot * 16384
        if wide:
            yield f"@read_direct_indexed_tile {a} 108 109 126 127 {offset}"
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
            yield f"@direct_indexed_mmac_burst {a} {b} {a + 2} {b + 2}"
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


def _packed_scales(plan):
    # (column VGPR, row VGPR, product scratch, columns, rows) per lane.
    direct_pair = plan.algorithm == _Algorithm.DIRECT_LDS
    if direct_pair:
        col, row, tmp, cols, rows = {
            64: (34, 38, 46, 2, 8),
            128: (84, 92, 110, 4, 16),
            192: (176, 184, 208, 4, 24),
        }[plan.bm]
    elif plan.packed_deep:
        col, row, tmp, cols, rows = 208, 224, 228, 8, 4
    else:
        col, row, tmp, cols, rows = 136, 168, 180, 16, plan.bm // 16
    col_addr, row_addr = (162, 161) if direct_pair else (253, 252)
    for j in range(cols):
        if direct_pair:
            offset = 256 * (j // 2) + 64 * (j % 2)
        elif plan.packed_deep:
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
def _dd_ring():
    # Three 20 KiB slots each hold 128 B rows and 192 A rows of 64 bytes.
    # The 256 lanes move two B and three A vectors per step. v138/139
    # already include the 8 KiB displacement of A. Two register banks
    # and three LDS slots repeat every six steps (80 = 13 * 6 + 2).
    def stage(i):
        for base, ptr, count in [(70, 8, 2), (71, 12, 3)]:
            yield f"s_add_u32 m0, s{base}, {(i%3)*20480}"
            for j in range(count):
                if j:
                    yield "s_add_u32 m0, m0, 0x1000"
                yield f"buffer_load_dwordx4 v[{164+j*2}:{165+j*2}], s[{ptr}:{ptr+3}], 0 idxen offen lds"
            yield f"s_add_u32 s{ptr}, s{ptr}, 64"
            yield f"s_addc_u32 s{ptr+1}, s{ptr+1}, 0"

    def read(i):
        base = 96 if i % 2 == 0 else 176
        for j in range(10):
            idx = (136 if j < 4 else 138) + (j % 2)
            yield _lds_read128(
                base + 4 * j,
                idx,
                (i % 3) * 20480 + ((j if j < 4 else j - 4) // 2) * 4096 + (j % 2) * 256,
            )

    def dot(i):
        base = 96 if i % 2 == 0 else 176
        yield f"@mmac {base} {base+16} 0 1"
        yield "s_setprio 1"
        yield f"@mmac {base} {base+16} 1 23"
        yield f"@mmac {base+2} {base+18} 0 24"
        yield "s_setprio 0"

    yield from stage(0)
    yield from stage(1)
    yield "@setup_output_descriptors"
    yield "@zero_vgprs 96"
    yield "s_mov_b32 s5, 13"
    yield "s_waitcnt vmcnt(5)"
    yield "s_barrier"
    yield from read(0)
    yield ".Lddloop${:uid}:"
    for i in range(6):
        yield from stage(i + 2)
        yield "s_waitcnt vmcnt(5)"
        yield "s_barrier"
        yield from read(i + 1)
        yield "s_waitcnt lgkmcnt(10)"
        yield from dot(i)
    yield "s_sub_u32 s5, s5, 1"
    yield "s_cmp_eq_i32 s5, 0"
    yield "s_cbranch_scc0 .Lddloop${:uid}"
    yield "s_waitcnt vmcnt(0)"
    yield "s_barrier"
    yield from read(1)
    yield "s_waitcnt lgkmcnt(10)"
    yield from dot(0)
    yield "s_waitcnt lgkmcnt(0)"
    yield from dot(1)


def _projection_schedule(wide, direct_large=False):
    # DIRECT_INDEXED indexes both panels by row. DIRECT_LINEAR advances a byte-addressed B.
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
    code.extend(_dd_ring() if direct_large else _projection_ring(wide))
    if not wide:
        code.append("s_barrier")
    code.append("@projection_scale_load")
    if wide:
        code += ["s_waitcnt lgkmcnt(0)", "s_barrier"]
    return "\n".join(code)


_DIRECT_LINEAR_PIPELINE = _projection_schedule(False)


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


def _emit_indexed_panel(first, index, descriptor, parts=4):
    for part in range(parts):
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


def _ws_consume(plan, barrier_first, repeat, done):
    swapped = plan.algorithm == _Algorithm.WS_TRANSPOSED
    desc, step = (8, 7) if swapped else (12, 50)
    deep = plan.algorithm == _Algorithm.WS_DEEP
    strips = plan.strips
    half_panel = plan.algorithm == _Algorithm.WS_PANEL and plan.bm == 64

    for slot in range(2):
        for burst in range(2):
            if deep:
                yield from _ws_deep_reads(slot, burst, strips)
            else:
                yield from _ws_panel_reads(
                    slot,
                    burst,
                    2 * strips,
                    desc,
                    plan.algorithm == _Algorithm.WS_RECT and plan.bm == 256,
                    half_panel,
                )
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
                yield from _ws_panel_dot(
                    slot,
                    burst,
                    2 * strips,
                    swapped,
                    1 if half_panel else 2,
                )
            yield "s_setprio 0"
            if not barrier_first:
                yield "s_barrier"
        yield "s_waitcnt vmcnt(0)"
        yield "s_sub_u32 s5, s5, 1"
        yield "s_cmp_eq_i32 s5, 0"
        yield f"s_cbranch_scc0 {repeat}" if slot else f"s_cbranch_scc1 {done}"


# ---- Expand schedule directives into AMDGCN ----


def _expand_asm_schedule(schedule, plan=None):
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
        elif directive == "@direct_small_stage":
            yield from _direct_small_stage(int(args))
        elif directive == "@direct_small_read":
            yield from _direct_small_read(int(args))
        elif directive == "@direct_small_dot":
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
            even, odd, done = args.split()
            yield f"s_cbranch_scc1 {odd}"
            for phase, repeat in enumerate((even, odd)):
                yield f"{repeat}:"
                for inst in _ws_consume(plan, phase == 1, repeat, done):
                    yield from _expand_asm_schedule(inst)
                if (
                    not phase
                    or plan.narrow_deep
                    or (plan.algorithm == _Algorithm.WS_RECT and plan.bm == 128)
                ):
                    yield f"s_branch {done}"
        elif directive == "@direct_indexed_mmac_burst":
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
        elif directive in ("@stage_direct_indexed", "@stage_direct_small"):
            offset = int(args)
            immediate = f"{offset:#x}" if offset else "0"
            if directive == "@stage_direct_indexed":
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
        elif directive == "@read_direct_indexed_tile":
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


_DIRECT_INDEXED_PIPELINE = _projection_schedule(True)
_DIRECT_LARGE_PIPELINE = _projection_schedule(True, direct_large=True)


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


def _ws_panel_dot(slot, burst, fragments, swapped, rows):
    # Two K32 steps use the same accumulator grid and adjacent VGPR pairs.
    base = 192 + 16 * slot + 4 * burst
    for step in range(2):
        for tile in range(rows * fragments):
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


def _ws_panel_reads(slot, half, fragments, desc, explicit_zero, narrow):
    # The second half overlaps the next panel load with the remaining reads.
    start = (2 * slot + half) * fragments
    for frag in range(fragments):
        if half and frag == fragments // 2:
            yield f"@indexed_panel {208 - 16 * slot} 232 {desc} {2 if narrow else 4}"
        yield _ws_read(start + frag, fragments, explicit_zero)


def _bounded_row_scales(ptr):
    # s47 holds the valid row count. The buffer limit is in bytes.
    return (f"s_mov_b64 s[12:13], s[{ptr}:{ptr + 1}]", "s_lshl_b32 s14, s47, 2")


def _ws_transposed_epilogue():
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


def _ws_rect_large_epilogue(tail, n):
    code = [".Lout${:uid}:"]
    if tail:
        # Both consumer phases enter at .Lout. C is tile-relative, SA is global.
        code += [
            f"s_mul_i32 s18, s47, {2*n}",
            "s_mov_b64 s[12:13], s[98:99]",
            "s_lshl_b32 s14, s46, 2",
        ]
    for q in range(12):
        code.append(f"global_load_dword v{136+q}, v250, s[96:97] offset:{64*q}")
    for t in range(8):
        if tail:
            code.append(
                f"buffer_load_dword v{152+t}, v251, s[12:15], 0 offen offset:{16*t}"
            )
        else:
            code.append(f"global_load_dword v{152+t}, v251, s[98:99] offset:{16*t}")
    code.append("s_waitcnt vmcnt(0)")
    return "\n".join(code)


def _asm_epilogue(block_m, writeback_flags, compiler_store=False):
    code = [".Lout${:uid}:"]
    if block_m == 192:
        # All WS_WIDE_PARTIAL live waves own complete 32-row tiles.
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
            # WS_SQUARE uses the cache flags from the aligned hipBLASLt writeback.
            flags = " glc slc" if writeback_flags and (t, h) != (5, 0) else ""
            code.append(
                f"buffer_store_dwordx4 v[168:171], v252, s[16:19], 0 offen offset:{h * 256}{flags}"
            )
        if t < 7:
            code.append("v_add_u32_e32 v252, s60, v252")
    code += ["s_waitcnt vmcnt(0)", "s_endpgm"]
    return "\n".join(code)


def _direct_indexed_emit_run(line):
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


_TEMPLATE_LIMIT = 64


def _asm_program(m, n, k, plan, writeback_flags=False):
    """Build the program and its register constraints from the same tile plan."""
    if not _shape_supported(plan, m, n, k):
        raise ValueError("Unsupported FP8 assembly tile or tail")
    # Decode schedules unroll the active rows. Prefill passes M in an SGPR.
    return _asm_template(
        m if plan.small_m else None,
        n,
        k,
        plan,
        writeback_flags,
        plan.compiler_store(m, n, k, writeback_flags),
        bool(m % plan.bm),
    )


@lru_cache(maxsize=_TEMPLATE_LIMIT)
def _asm_template(static_m, n, k, plan, writeback_flags, compiler_store, tail):
    a, bm, bn, _ = plan
    if a == _Algorithm.LOCAL_SPLIT_K and bn == 64:
        return _local_split_index_program(static_m, plan)
    schedule = _select_schedule(k, plan)
    code = _scalar_initialization(static_m, n, k, plan, compiler_store)
    bounded = tail and (
        plan.short_outputs
        or a == _Algorithm.WS_PANEL
        or plan.narrow_deep
        or (a == _Algorithm.WS_RECT and bm == 128)
    )
    if bounded or (a == _Algorithm.WS_RECT and bm == 256 and tail):
        code.append("s_mov_b32 s47, s14")
    _expand_mainloop(code, schedule, plan, n, tail)
    if bounded:
        code.append(f"s_mul_i32 s18, s47, {2*n}")
    if a == _Algorithm.WS_TRANSPOSED:
        code.append(_ws_transposed_epilogue())
    elif a == _Algorithm.WS_RECT and bm == 256:
        code.append(_ws_rect_large_epilogue(tail, n))
    elif a == _Algorithm.WS_WIDE:
        cached = (bm == 256 and not plan.long_k) or writeback_flags
        code.append(_asm_epilogue(bm, cached, compiler_store))
    return _build_asm_constraints(code, plan, compiler_store)


def _select_schedule(k, plan):
    a, bm, bn, _ = plan
    if a == _Algorithm.WS_PANEL:
        return _panel_prefetch(plan, 128, k, bm, bm // 32) + _WS_PANEL_PHASES
    if a == _Algorithm.WS_DEEP:
        phases = _WS_DEEP_NARROW_PHASES if plan.narrow_deep else _WS_DEEP_PHASES
        return _panel_prefetch(plan, 256, k, bn // 4) + phases
    if a == _Algorithm.WS_WIDE:
        return _wide_schedule(plan, plan.descriptor_stride(k))
    if a == _Algorithm.WS_RECT:
        phases = _WS_RECT_LARGE_PIPELINE if bm == 256 else _WS_RECT_PIPELINE
        return _panel_prefetch(plan, 128, k, 96) + phases
    if a == _Algorithm.DIRECT_LDS:
        return {
            64: _DIRECT_LINEAR_PIPELINE,
            128: _DIRECT_INDEXED_PIPELINE,
            192: _DIRECT_LARGE_PIPELINE,
        }[bm]
    if a == _Algorithm.LOCAL_SPLIT_K:
        return _split_32_schedule(bm // 16)
    if a == _Algorithm.DIRECT_LDS_SMALL_M:
        return _direct_small_schedule(k)
    if a == _Algorithm.LOCAL_SPLIT_K_WIDE:
        return _local_split_wide_schedule(k)
    if a == _Algorithm.WS_TRANSPOSED:
        schedule = _WS_TRANSPOSED_PIPELINE
        stride = plan.descriptor_stride(k)
        for key, value in (
            ("iterations", k // 128),
            ("stride_flags", hex(_stride_flags(stride))),
        ):
            schedule = schedule.replace(f"@{key}@", str(value))

        return schedule
    raise ValueError(f"No assembly emitter for {plan}")


def _scalar_initialization(m, n, k, plan, compiler_store):
    # Triton computes the tile bases and actual tail extents.
    a = plan.algorithm
    constants = {}
    if a == _Algorithm.WS_WIDE:
        constants = {5: k // 128, 7: 128, 11: 0x20000, 15: 0x20000, 50: 128}
        if not compiler_store:
            constants[46] = n
    elif a == _Algorithm.DIRECT_LDS_SMALL_M:
        constants = {26: m * k, 46: n}
    elif plan.small_m:
        constants = {24: n * k, 26: m * k, 42: k}
    return [f"s_mov_b32 s{r}, 0x{v:x}" for r, v in constants.items()]


def _expand_mainloop(code, schedule, plan, n, tail):
    a, block_m, block_n, _ = plan
    scale_base = 96 if plan.packed_deep else 92
    for line in _expand_asm_schedule(schedule, plan):
        if line == "@scale_base":
            for desc, ptr, width in (
                (8, scale_base, block_n),
                (12, scale_base + 2, block_m),
            ):
                code.extend(
                    (
                        f"s_mov_b64 s[{desc}:{desc+1}], s[{ptr}:{ptr+1}]",
                        (
                            "s_lshl_b32 s14, s47, 2"
                            if desc == 12 and tail
                            else f"s_mov_b32 s{desc+2}, {width*4}"
                        ),
                    )
                )
        elif line in ("@load_column_scale", "@load_row_scale"):
            column = line == "@load_column_scale"
            addr = 160 if a == _Algorithm.DIRECT_LDS else (250 if column else 251)
            desc = 8 if column else 12
            code.append(
                f"buffer_load_dword v{addr}, s[{desc}:{desc+3}], 0 offen glc slc lds"
            )
        elif line == "@packed_scales":
            code.extend(_packed_scales(plan))
        elif not line.startswith("@"):
            code.append(line)
        elif a == _Algorithm.DIRECT_LDS and block_m >= 128:
            code.extend(_direct_indexed_emit_run(line))
        elif line.startswith("@dot "):
            code.extend(_wo_b_emit_dot(line))
        elif line in ("@write_deep", "@write_rect"):
            code.extend(
                _panel_scale_loads(
                    n,
                    block_n,
                    ws_deep_narrow=line == "@write_deep",
                    tail_m=tail,
                )
            )
        elif a == _Algorithm.LOCAL_SPLIT_K:
            assert line == "@reduce"
            code.extend(_small_m_asm_epilogue(block_m, 88))
        else:
            raise ValueError(f"Unknown assembly directive: {line}")


def _build_asm_constraints(code, plan, compiler_store):
    """Tie the scalar inputs to SGPR outputs, then append the per-lane ABI."""
    a, block_m, block_n, _ = plan
    large_rect = a == _Algorithm.WS_RECT and block_m == 256
    direct = a == _Algorithm.DIRECT_LDS
    ws = bool(plan.producers)
    if a in (_Algorithm.LOCAL_SPLIT_K, _Algorithm.DIRECT_LDS_SMALL_M):
        scale_regs = (88, 89, 90, 91)
    elif (
        a in (_Algorithm.WS_TRANSPOSED, _Algorithm.LOCAL_SPLIT_K_WIDE)
        or large_rect
        or plan.packed_deep
    ):
        scale_regs = (96, 97, 98, 99)
    else:
        scale_regs = (92, 93, 94, 95)
    vgpr_count = 255
    if direct:
        vgpr_count = {64: 164, 128: 168, 192: 224}[block_m]
    elif a == _Algorithm.WS_DEEP:
        vgpr_count = 241 if plan.narrow_deep else 256
    descriptors = (10, 14, 8, 9, 12, 13) if ws or direct else (30, 31, 32, 33, 34, 35)
    fixed = [0, 2, 3, 28, 29, *descriptors, *scale_regs]
    # The wide and transposed epilogues bound global scales/stores by M.
    # Other schedules can use s47 for the tile-local rows left instead.
    if a == _Algorithm.WS_TRANSPOSED or (
        a == _Algorithm.WS_WIDE and (not compiler_store or block_m == 192)
    ):
        fixed.append(47)
    elif plan.narrow_deep or a == _Algorithm.WS_RECT:
        # Global SA uses all M rows while s47 tracks rows left in this tile.
        fixed.append(46)
    # Scalar operands 0..14 carry the fixed ABI, then each schedule
    # exports its live VGPRs and optional output descriptor.
    offset_regs = scales = ()
    returned_sgprs = ()
    vector_inputs = []
    readonly = ()
    if compiler_store and a == _Algorithm.WS_WIDE:
        accumulators = 128
        offset_regs = (252,)
        scales = tuple(range(136, 160))
    elif a == _Algorithm.DIRECT_LDS_SMALL_M:
        # One lane holds four rows for each of three columns. K is aligned.
        accumulators = 12
        readonly = (104, 105, 107, 108, 94, 95, 120)
        vector_inputs = [f"{{v{r}}}" for r in readonly] + [str(len(fixed))]
        vgpr_count = 121
    elif plan.narrow_deep:
        accumulators = 24
        offset_regs = (234,)
        scales = (*range(108, 114), *range(104, 108))
        returned_sgprs = (16, 17, 18, 19)
    elif a == _Algorithm.WS_RECT:
        # WS_RECT_LARGE and WS_RECT own the same 8x12 fragment with distinct scale registers.
        accumulators = 96
        offset_regs = (252,)
        scales = (
            (*range(136, 148), *range(152, 160))
            if large_rect
            else tuple(range(96, 116))
        )
        returned_sgprs = (16, 17, 18, 19)
    elif plan.short_outputs:
        count = plan.short_outputs
        accumulators = count
        offset_regs = (254 if plan.packed_deep else 163,)
        if direct:
            # LDS offsets, global panel offsets, then scale addresses.
            panel = (
                (64, 65, 66, 67, 68, 69, 70, 140, 141)
                if block_m == 64
                else (108, 109, 126, 127, 164, 165, 166, 167)
            )
            if block_m == 192:
                panel = (136, 137, 138, 139, 164, 165, 166, 167, 168, 169)
            readonly = (*panel, 160, 161, 162)
            vector_inputs = [
                str(len(fixed)),
                *(f"{{v{r}}}" for r in readonly),
                str(len(fixed) + count),
            ]
        returned_sgprs = (16, 17, 18, 19)
    elif a == _Algorithm.WS_PANEL:
        accumulators = block_m
        offset_regs = (254,)
        returned_sgprs = (16, 17, 18, 19)
    elif a == _Algorithm.WS_TRANSPOSED:
        accumulators = 96
        offset_regs = (252,)
        scales = (136, 137, *range(144, 192))
    elif plan.small_m:
        # The ABI returns four FP32 accumulators per 16×16 output fragment.
        accumulators = 16 if block_n == 64 else block_m // 2
        vgpr_count = 97 if a == _Algorithm.LOCAL_SPLIT_K_WIDE else 90
        if a == _Algorithm.LOCAL_SPLIT_K_WIDE:
            readonly = (94, 54)
            vector_inputs = ["{v94}", "v", "v", "{v54}"]
        else:
            readonly = (88, 86, 50, 89)
            vector_inputs = [f"{{v{r}}}" for r in readonly]
    elif ws:
        # Assembly writeback keeps v0 and the offset tied to input operands.
        accumulators, offset_regs = 1, (252,)
    else:
        raise ValueError(f"Unknown assembly ABI for {plan}")

    returned = (*range(accumulators), *offset_regs, *scales)
    if ws:
        readonly = _ws_inputs(plan)
        vector_inputs = [str(len(fixed))] + [f"{{v{r}}}" for r in readonly]
        if a == _Algorithm.WS_PANEL or plan.packed_deep:
            readonly += (250, 251, 252, 253)
            vector_inputs[5:5] = [f"{{v{r}}}" for r in range(250, 254)] + [
                str(len(fixed) + returned.index(254))
            ]
        else:
            col = 232 if plan.narrow_deep else 250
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
    # Each output group determines both the operand order and the TLE result types.
    abi = (
        len(fixed),
        accumulators,
        len(offset_regs),
        len(scales),
        len(returned_sgprs),
        len(vector_inputs),
    )
    return asm, ",".join(con), abi


# ---- FlagTree writeback and TLE kernel ----


@triton.jit
def _pack_output_vector(
    values, scales, row: tl.constexpr, half: tl.constexpr, scaled: tl.constexpr
):
    # Eight BF16 outputs per 16-byte store. WS_PANEL already applied both scales.
    start: tl.constexpr = 64 * (row // 4) + row % 4 + 32 * half
    packed = ()
    for pair in tl.static_range(4):
        low = values[start + 8 * pair]
        high = values[start + 8 * pair + 4]
        if not scaled:
            low = low * (scales[8 * half + 2 * pair] * scales[16 + row])
            high = high * (scales[1 + 8 * half + 2 * pair] * scales[16 + row])
        lo = low.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        hi = high.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        packed += (lo | (hi << 16),)
    return packed


@triton.jit
def _store_panel(
    values,
    byte_offset,
    scales,
    descriptor,
    PANEL_N: tl.constexpr,
    PANEL_BN: tl.constexpr,
    pid_n,
):
    # The fixed VGPR tuple is [accumulators, byte offset, column
    # scales, row scales], followed by four descriptor SGPRs.
    # WS_DEEP_NARROW returns 4x6 values per lane, WS_RECT/WS_RECT_LARGE return 8x12. Each
    # fragment spans four rows and 16 lanes own adjacent columns.
    nr: tl.constexpr = 4 if PANEL_BN == 96 else 8
    nc: tl.constexpr = PANEL_BN // 16
    for row in tl.static_range(nr):
        for col in tl.static_range(nc):
            scale = scales[nc + row] * scales[col]
            value = (values[4 * nc * (row // 4) + 4 * col + row % 4] * scale).to(
                tl.bfloat16
            )
            offset = byte_offset + 8 * PANEL_N * row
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
                        + descriptor,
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
                    + descriptor,
                    dtype=tl.uint32,
                    is_pure=False,
                    pack=1,
                )


@triton.jit
def _store_packed(
    values, byte_offset, descriptor, SHORTS: tl.constexpr, SHORT_N: tl.constexpr
):
    for i in tl.static_range(SHORTS):
        value = values[i].to(tl.bfloat16)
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
        offset = byte_offset + 8 * SHORT_N * (i % 4) + delta
        tl.inline_asm_elementwise(
            "buffer_store_short $1, $2, s[16:19], 0 offen",
            "=v,v,v,{s16},{s17},{s18},{s19},~{memory}",
            (value.to(tl.uint16, bitcast=True).to(tl.uint32), offset) + descriptor,
            dtype=tl.uint32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _store_ws_panel(
    values, byte_offset, descriptor, WS_PANEL_N: tl.constexpr, BM: tl.constexpr
):
    for row in tl.static_range(BM // 16):
        for half in tl.static_range(2):
            packed = _pack_output_vector(values, (), row, half, True)
            offset = byte_offset + 8 * WS_PANEL_N * row + 256 * half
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
def _store_ws_transposed(
    values,
    byte_offset,
    scales,
    num_rows,
    WS_TRANSPOSED_N: tl.constexpr,
    c,
):
    # The assembly returns the first byte offset and 2 column / 48 row scales.
    for row_slot in tl.static_range(48):
        for half in tl.static_range(2):
            offset = byte_offset + 2 * (4 * row_slot * WS_TRANSPOSED_N + 16 * half)
            value = (
                (scales[2 + row_slot] * scales[half]) * values[row_slot + 48 * half]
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
                    num_rows * WS_TRANSPOSED_N * 2,
                    0x20000,
                ),
                dtype=tl.uint32,
                is_pure=False,
                pack=1,
            )


@triton.jit
def _store_wide(values, byte_offset, scales, WIDE_N: tl.constexpr, c):
    # Each compute lane owns eight rows and two groups of eight columns.
    for row in tl.static_range(8):
        for half in tl.static_range(2):
            packed = _pack_output_vector(values, scales, row, half, False)
            addr = c + byte_offset + 2 * (4 * row * WIDE_N + half * 128)
            tl.inline_asm_elementwise(
                "global_store_dwordx4 $5, v[248:251], off glc slc",
                "=v,{v248},{v249},{v250},{v251},v,~{memory}",
                packed + (addr,),
                dtype=tl.uint32,
                is_pure=False,
                pack=1,
            )


@triton.jit
def _store_direct_small(
    values, SA, SB, C, SMALL_M_ROWS: tl.constexpr, SMALL_M_N: tl.constexpr, tid
):
    # DIRECT_SMALL assigns two waves per 16 rows. Clamp scale reads for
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
            tl.store(C + offset, values[4 * j + i] * (rows[i] * cols[j]), valid)


@triton.jit
def _tile_coordinates(SHORTS: tl.constexpr, GROUP_ROWS: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    if GROUP_ROWS or SHORTS == 16 or SHORTS == 64 or SHORTS == 96:
        linear = pid_m * tl.num_programs(0) + pid_n
        pid_n = linear // tl.num_programs(1)
        pid_m = linear % tl.num_programs(1)
    return pid_m, pid_n


@triton.jit
def _descriptor_limits(
    rows_left,
    cols_left,
    TILE_K: tl.constexpr,
    DESC_STRIDE: tl.constexpr,
    TRANSPOSED: tl.constexpr,
    PANEL_N: tl.constexpr,
    WS_PANEL_N: tl.constexpr,
    SHORTS: tl.constexpr,
):
    # Indexed descriptors count rows. Byte limits include the 16-byte base bias.
    if TRANSPOSED:
        b_limit = cols_left
        a_limit = rows_left * TILE_K + 16
    elif PANEL_N or WS_PANEL_N or SHORTS:
        b_limit = (
            cols_left if (SHORTS == 64 or SHORTS == 96) else cols_left * TILE_K + 16
        )
        a_limit = rows_left
    else:
        b_limit = 256 * TILE_K + 16
        a_limit = rows_left * (TILE_K // DESC_STRIDE)
    return b_limit, a_limit


@triton.jit(do_not_specialize=["M"])
def _asm_gemm(
    A,
    B,
    SA,
    SB,
    C,
    M,
    ASM: tl.constexpr,
    CON: tl.constexpr,
    FIXED: tl.constexpr,
    ACC: tl.constexpr,
    OFFSET: tl.constexpr,
    SCALES: tl.constexpr,
    DESC: tl.constexpr,
    INPUTS: tl.constexpr,
    SMALL_M_ROWS: tl.constexpr = 0,
    SMALL_M_N: tl.constexpr = 0,
    SMALL_M_BLOCK_N: tl.constexpr = 0,
    SHORTS: tl.constexpr = 0,
    PANEL_N: tl.constexpr = 0,
    PANEL_BN: tl.constexpr = 0,
    SHORT_N: tl.constexpr = 0,
    WS_PANEL_N: tl.constexpr = 0,
    TRANSPOSED: tl.constexpr = False,
    WS_TRANSPOSED_N: tl.constexpr = 0,
    WIDE_N: tl.constexpr = 0,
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
    if SHORTS == 16 or SHORTS == 64 or SHORTS == 96:
        # DIRECT_INDEXED, DIRECT_LINEAR and DIRECT_LARGE advance the A and B panels independently.
        side: tl.constexpr = 128 if (SHORTS == 64 or SHORTS == 96) else 64
        a = a + pid_m * (TILE_M * 5120) - 16
        b = b + pid_n * (side * 5120) - 16
    elif SMALL_M_ROWS:
        a = a - 16
        b = b + pid_n * (SMALL_M_BLOCK_N * TILE_K) - 16
    elif TILE_K:
        a = a + pid_m * (TILE_M * TILE_K) - 16
        b = b + pid_n * (TILE_N * TILE_K) - 16
    if WS_PANEL_N or SHORTS:
        sa += pid_m * (TILE_M * 4)
        sb += pid_n * (TILE_N * 4)
    # WS_TRANSPOSED indexes B by row and A by byte. Other pipelines index A
    # by descriptor stride and B by byte, with a 16-byte base adjustment.
    if WS8 or PHYSICAL or SHORTS:
        rows_left = M - pid_m * TILE_M
        cols_left = OUTPUT_N - pid_n * TILE_N
        b_limit, a_limit = _descriptor_limits(
            rows_left,
            cols_left,
            TILE_K,
            DESC_STRIDE,
            TRANSPOSED,
            PANEL_N,
            WS_PANEL_N,
            SHORTS,
        )
        if PANEL_N or WS_PANEL_N or SHORTS:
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
    if FIXED == 16:
        operands += [M.to(tl.uint32)]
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
        if WS_PANEL_N or SHORTS == 32:
            # The output descriptor already includes the M tile offset.
            compute_waves: tl.constexpr = 8 if PHYSICAL else 4
            row8 = (index // 64 % compute_waves) * (
                TILE_M // compute_waves
            ) + lane // 16
            col8 = (lane % 16) * (8 if WS_PANEL_N else 1)
            pitch8: tl.constexpr = WS_PANEL_N if WS_PANEL_N else SHORT_N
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
        # Producer wave packets contain 4 KiB each. WS_TRANSPOSED exchanges A and B.
        strips: tl.constexpr = 6 if TRANSPOSED or PANEL_N else 8
        deep: tl.constexpr = SHORTS == 32 or PANEL_BN == 96
        wide: tl.constexpr = not TRANSPOSED and TILE_N == 256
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
        ws_panel_small: tl.constexpr = WS_PANEL_N != 0 and TILE_M == 64
        for j in tl.static_range(2 if ws_panel_small else 4):
            row_idx = (16 if deep or ws_panel_small else 32) * wave_id + lane % 16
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
        if not (WS_PANEL_N or SHORTS == 32):
            # WS_TRANSPOSED maps waves along N. Panel stores already include the M base.
            local_row = lane // 16 + (
                0 if TRANSPOSED else wave_id * (16 if deep else 32)
            )
            row = pid_m * TILE_M + local_row
            col = pid_n * TILE_N + (lane % 16) * (8 if wide else 1)
            if TRANSPOSED:
                col += wave_id * 32
            store_row = local_row if PANEL_N else row
            offsets = (4 * col, 4 * row, 2 * (store_row * OUTPUT_N + col))
            operands += [
                offsets[0].to(tl.uint32),
                offsets[1].to(tl.uint32),
                offsets[2].to(tl.uint32),
            ]
    if SHORTS:
        if SHORTS == 16 or SHORTS == 64 or SHORTS == 96:
            layout: tl.constexpr = tle.gpu.BlockEncoding([1], [64], [4], [0])
            tid = tle.gpu.set_layout(tl.arange(0, 256), layout)
            lane = tid % 64
            wave = tid // 64
        if SHORTS == 16:
            # DIRECT_LINEAR has two shifted LDS reads for each operand.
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
        elif SHORTS == 64 or SHORTS == 96:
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
            if SHORTS == 96:
                operands += [idx + 128, byte + 131072]
        if SHORTS == 16 or SHORTS == 64 or SHORTS == 96:
            row = (lane // 16) + (wave // 2) * 32
            col = (lane % 16) + (wave % 2) * 32
            out = 2 * (row * SHORT_N + pid_n * side + col)
            scale_tid = tid if SHORTS == 96 else tid % side
            operands += [scale_tid * 4, 4096 + row * 4, col * 4, out.to(tl.uint32)]
    elif SMALL_M_BLOCK_N == 64:
        layout: tl.constexpr = tle.gpu.BlockEncoding([1], [64], [4], [0])
        tid = tle.gpu.set_layout(tl.arange(0, 256), layout)
        wave, lane = tid // 64, tid % 64
        col = tl.program_id(0) * 64 + lane % 16
        row = lane // 16
        c, r = lane % 16, row
        base = 1040 * (c % 4) + 256 * (c // 4) + 16 * r + 64 * wave
        read = base - tl.where((wave == 3) & (c + r >= 16), 1024, 0)
        offset = (wave + 4 * r) * 1280 + 16 * (c + 1)
        partial = lane * 16 + wave * 4096
        operands += [tid, read, offset, partial]
        sc = ()
        sbv = ()
        for j in tl.static_range((SMALL_M_ROWS + 3) // 4):
            sc += (
                tl.load(
                    SA + row + 4 * j, (wave == 0) & (row + 4 * j < SMALL_M_ROWS), 0.0
                ),
            )
        for i in tl.static_range(4):
            sbv += (tl.load(SB + col + 16 * i, wave == 0, 0.0),)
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
            idx * TILE_K + byte,
            wave * 0x10400,
        )
        for j in tl.static_range(8):
            operands += [addr_args[j].to(tl.float32, bitcast=True)]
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
        for j in tl.static_range((SMALL_M_ROWS + 3) // 4):
            valid = active
            if SMALL_M_ROWS % 4:
                valid = active & (row + 4 * j < SMALL_M_ROWS)
            row_scales += (tl.load(SA + row + 4 * j, valid, 0.0),)
        wave = tid // 64
        lane = tid % 64
        if SMALL_M_BLOCK_N == 96:
            # LOCAL_SPLIT_WIDE transposes 16-byte vectors in a padded 16x16 panel.
            q, r = tid // 16, tid % 16
            operands += [
                tid,
                272 * r + 16 * q,
                272 * q + 16 * r,
                q * TILE_K + 16 * r + 16,
            ]
        else:
            c, r = lane % 16, lane // 16
            base = 1040 * (c % 4) + 256 * (c // 4) + 16 * r + 64 * wave
            read = base - tl.where((wave == 3) & (c + r >= 16), 1024, 0)
            offset = (wave + 4 * r) * 5120 + 16 * (c + 1)
            partial = lane * 16 + wave * (2048 if SMALL_M_ROWS <= 16 else 4096)
            operands += [tid, read, offset, partial]

    # The host derives all counts from the same groups used for the constraints.
    tl.static_assert(len(operands) == FIXED + INPUTS)
    result = tl.inline_asm_elementwise(
        ASM,
        CON,
        operands,
        dtype=(tl.uint32,) * FIXED
        + (tl.float32,) * ACC
        + (tl.uint32,) * OFFSET
        + (tl.float32,) * SCALES
        + (tl.uint32,) * DESC,
        is_pure=False,
        pack=1,
    )
    end: tl.constexpr = FIXED + ACC
    scale_start: tl.constexpr = end + OFFSET
    desc_start: tl.constexpr = scale_start + SCALES
    values = result[FIXED:end]
    if OFFSET:
        byte_offset = result[end]
    if SCALES:
        scales = result[scale_start:desc_start]
    if DESC:
        descriptor = result[desc_start : desc_start + DESC]

    if PANEL_N:
        _store_panel(values, byte_offset, scales, descriptor, PANEL_N, PANEL_BN, pid_n)
    elif SHORTS:
        _store_packed(values, byte_offset, descriptor, SHORTS, SHORT_N)
    elif WS_PANEL_N:
        _store_ws_panel(values, byte_offset, descriptor, WS_PANEL_N, TILE_M)
    elif TRANSPOSED:
        _store_ws_transposed(values, byte_offset, scales, M, WS_TRANSPOSED_N, c)
    elif WIDE_N:
        _store_wide(values, byte_offset, scales, WIDE_N, c)
    elif SMALL_M_BLOCK_N == 64:
        for i in tl.static_range(4):
            for j in tl.static_range((SMALL_M_ROWS + 3) // 4):
                tl.store(
                    C + (row + 4 * j) * 4096 + col + 16 * i,
                    values[4 * i + j] * (sc[j] * sbv[i]),
                    (wave == 0) & (row + 4 * j < SMALL_M_ROWS),
                )
    elif SMALL_M_BLOCK_N == 96 and SMALL_M_ROWS > 16:
        _store_direct_small(values, SA, SB, C, SMALL_M_ROWS, SMALL_M_N, tid)
    elif SMALL_M_ROWS:
        for j in tl.static_range((SMALL_M_ROWS + 3) // 4):
            valid = active
            if SMALL_M_ROWS % 4:
                valid = active & (row + 4 * j < SMALL_M_ROWS)
            offset = (row + 4 * j) * SMALL_M_N + col
            tl.store(
                C + offset,
                values[(j // 4) * 8 + j % 4] * (col_scale0 * row_scales[j]),
                valid,
            )
            tl.store(
                C + offset + 16,
                values[4 + (j // 4) * 8 + j % 4] * (col_scale1 * row_scales[j]),
                valid,
            )


# ---- Hardware and tensor eligibility, specialized launches ----


@lru_cache(maxsize=16)
def _is_gfx938(device):
    arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
    return arch.split(":")[0] == "gfx938"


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
        or not (a.device == b.device == c.device == sa.device == sb.device)
        or (a.data_ptr() | b.data_ptr() | c.data_ptr() | sa.data_ptr() | sb.data_ptr())
        % 16
    ):
        return False
    return _is_gfx938(a.device)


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


def _asm_geometry_ok(plan, g):
    """Validate the physical ABI once when registering YAML candidates."""
    a, bm, bn, _ = plan
    if (g.bm, g.bn) != (bm, bn) or g.stages != 1 or g.group != 1:
        return False
    if g.waves != plan.producers + plan.consumers:
        return False
    if a == _Algorithm.WS_WIDE:
        return bm in (128, 192, 256) and bn == 256 and g.bk == 128
    if a == _Algorithm.WS_DEEP:
        return g.bk == 256 and (
            (bn == 128 and bm in (64, 128)) or (bn == 96 and bm == 128)
        )
    if a == _Algorithm.WS_PANEL:
        return bm in (64, 128) and bn == 256 and g.bk == 128
    if a == _Algorithm.WS_RECT:
        return bm in (128, 256) and bn == 192 and g.bk == 128
    if a == _Algorithm.WS_TRANSPOSED:
        return bm == 192 and bn == 256 and g.bk == 128
    if a == _Algorithm.LOCAL_SPLIT_K:
        return g.bk == 256 and (
            (bn == 32 and bm in (16, 32)) or (bn == 64 and bm == 16)
        )
    if a == _Algorithm.LOCAL_SPLIT_K_WIDE:
        return bm == 16 and bn == 96 and g.bk == 256
    if a == _Algorithm.DIRECT_LDS_SMALL_M:
        return bm == 32 and bn == 96 and g.bk == 128
    return (
        a == _Algorithm.DIRECT_LDS
        and bn * g.bk == 8192
        and ((bm == 64 and bn == 64) or (bm in (128, 192) and bn == 128))
    )


_INDEX_OPTIONS = (
    "LOOP_UNROLL",
    "SCALE_ASM",
    "WAVE_PRIORITY",
    "FORCE_LAYOUT",
    "FIXED_INDEXER_NK",
    "PAD_M_LOAD",
    "SINGLE_M_TILE",
)


def _index_options(meta):
    return tuple(meta[key] for key in _INDEX_OPTIONS)


@lru_cache(maxsize=1)
def _catalog():
    plans = {}
    index_rules = {}
    for group in ("ws_panels", "ws_wide", "direct", "local_reduce"):
        for cfg in _tuned("mm_w8a8_fp8_" + group):
            cfg.kwargs["GROUP_M"] = 1  # Schema placeholder, never tuned for assembly.
            f = _config_plan(cfg)
            cache = cfg.kwargs.get("CACHE_WRITEBACK", 0)
            if (
                not _asm_geometry_ok(f, _geometry(cfg))
                or cfg.kwargs["SPLIT_K"] != 1
                or cache not in (0, 1)
                or (cache and not f.long_k)
            ):
                raise ValueError(f"Invalid gfx938 FP8 configuration for {f}: {cfg}")
            plans.setdefault(f, []).append(cfg)
    for name, rule in _policy()["indexer"].items():
        configs = _tuned("mm_w8a8_fp8_indexer_" + name)
        if not configs:
            raise ValueError(f"Missing Indexer configurations for {name}")
        for cfg in configs:
            g = _geometry(cfg)
            if (
                cfg.kwargs["FAMILY"] != _Algorithm.INDEXER
                or cfg.kwargs["SPLIT_K"] != 1
                or min(g) <= 0
                or 4096 % g.bn
                or 1280 % g.bk
            ):
                raise ValueError(f"Invalid Indexer geometry: {cfg}")
            index_rules.setdefault((g, _index_options(cfg.kwargs)), []).append(rule)
            plans.setdefault(_Plan(_Algorithm.INDEXER), []).append(cfg)
    if plans.keys() - {_Plan(_Algorithm.INDEXER)} != _policy()["tiles"].keys():
        raise ValueError("FP8 assembly configurations and policy tiles disagree")
    return plans, index_rules


def _specializations():
    return _catalog()[0]


def _shape_supported(plan, m, n, k):
    """Safety bounds for descriptor arithmetic, fixed K loops and stores."""
    if not (0 < m <= 1024 and 0 < n <= 32768 and 0 < k <= 8192):
        return False
    a, bm, bn, _ = plan
    if plan.small_m:
        if bn == 64:
            return m <= 16 and (n, k) == (4096, 1280)
        # BN32 has a fixed K loop. BN96 needs complete 256-byte panels
        # or pairs of 128-byte panels, with at least one refill and drain.
        valid_k = k == 5120 if bn == 32 else k >= 1024 and k % 256 == 0
        # BM16 local split masks the final group of four output rows.
        rows_ok = m % 4 == 0 or (bm == 16 and m in (1, 2))
        return n % 32 == 0 and rows_ok and bm - 16 < m <= bm and valid_k
    if k % 256:
        return False
    if a == _Algorithm.WS_RECT and bm == 256:
        return n % bn == 0 and k == 5120
    if n % 256:
        return False
    if a == _Algorithm.WS_RECT:
        return k in (5120, 8192)
    if a == _Algorithm.WS_DEEP:
        return k in ((2304, 5120, 8192) if plan.narrow_deep else (1280, 5120))
    if a == _Algorithm.WS_WIDE:
        return bm != 192 or m % 32 == 0
    if a == _Algorithm.WS_PANEL:
        return k == 5120 or (bm == 128 and k == 8192)
    if a == _Algorithm.DIRECT_LDS:
        return k == 5120
    return a == _Algorithm.WS_TRANSPOSED


@lru_cache(maxsize=8192)
def _matches_shape(plan, m, n, k):
    if plan.algorithm == _Algorithm.INDEXER:
        return (n, k) == (4096, 1280) and _in_domain("INDEXER", m, n, k)
    return _shape_supported(plan, m, n, k) and any(
        _matches_domain(m, n, k, rule) for rule in _policy()["tiles"].get(plan, ())
    )


def _can_launch(waves):
    return waves not in (10, 12) or _supports_asm_launch(waves)


def _eligible_variants(f, m, n, k):
    return tuple(c for c in _matching_variants(f, m, n, k) if _can_launch(c.num_warps))


@lru_cache(maxsize=8192)
def _matching_variants(f, m, n, k):
    if not _matches_shape(f, m, n, k):
        return ()
    return tuple(
        cfg
        for cfg in _specializations().get(f, ())
        if (
            f.algorithm != _Algorithm.INDEXER
            or _index_allowed(m, n, k, _geometry(cfg), _index_options(cfg.kwargs))
        )
    )


def _index_allowed(m, n, k, g, options):
    if options[_INDEX_OPTIONS.index("SINGLE_M_TILE")] and m > g.bm:
        return False
    rules = _catalog()[1].get((g, options), ())
    return any(_matches_domain(m, n, k, r) for r in rules)


def _asm_plan_eligible(plan, a, b, sa, sb, c):
    return _asm_eligible(a, b, sa, sb, c) and bool(
        _eligible_variants(plan, a.shape[0], b.shape[1], a.shape[1])
    )


def _asm_launch(a, b, sa, sb, c, plan, writeback_flags, record=None):
    m, k = a.shape
    n = b.shape[1]
    algorithm, block_m, block_n, _ = plan
    num_warps = plan.producers + plan.consumers
    wide = plan.compiler_store(m, n, k, writeback_flags)
    asm, con, abi = _asm_program(m, n, k, plan, writeback_flags)
    short_outputs = plan.short_outputs
    options = {"enable_scalar_asm_workgroup": True} if num_warps in (10, 12) else {}
    grid = (triton.cdiv(n, block_n), triton.cdiv(m, block_m), 1)
    args = (m, asm, con, *abi)
    kwargs = dict(
        PANEL_N=n if plan.panel_output else 0,
        PANEL_BN=block_n if plan.panel_output else 0,
        SHORT_N=n if short_outputs else 0,
        SHORTS=short_outputs,
        WS_PANEL_N=(n if algorithm == _Algorithm.WS_PANEL else 0),
        TRANSPOSED=algorithm == _Algorithm.WS_TRANSPOSED,
        WS_TRANSPOSED_N=n if algorithm == _Algorithm.WS_TRANSPOSED else 0,
        WIDE_N=n if wide else 0,
        OUTPUT_N=n,
        TILE_K=k,
        TILE_N=block_n,
        WS8=num_warps == 8,
        PHYSICAL=num_warps in (10, 12),
        DESC_STRIDE=plan.descriptor_stride(k),
        TILE_M=block_m,
        GROUP_ROWS=plan.grouped(k),
        SMALL_M_ROWS=m if plan.small_m else 0,
        SMALL_M_N=n if plan.small_m else 0,
        SMALL_M_BLOCK_N=block_n if plan.small_m else 0,
        num_warps=num_warps,
        num_stages=1,
        **options,
    )
    kernel = _asm_gemm[grid](a, b, sa, sb, c, *args, **kwargs)
    if record is not None:
        record.launch = (_asm_gemm, grid, args, kwargs)
    return kernel


# ---- FlagTune candidates, validation and execution ----


def _validate(a, b, scale_a, scale_b):
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError("mm_w8a8_fp8 requires FP8 inputs")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("mm_w8a8_fp8 expects compatible two-dimensional inputs")
    if a.dtype not in _FP8 or b.dtype not in _FP8:
        raise TypeError("mm_w8a8_fp8 requires FP8 inputs")
    if not a.is_cuda or b.device != a.device:
        raise ValueError("inputs must be on the same Hygon device")
    for scale, size, axis, name in (
        (scale_a, a.shape[0], 0, "scale_a"),
        (scale_b, b.shape[1], 1, "scale_b"),
    ):
        if not isinstance(scale, torch.Tensor) or scale.dtype != torch.float32:
            raise TypeError(f"{name} must be a float32 tensor")
        if scale.device != a.device:
            raise ValueError(f"{name} must be on the same device as the inputs")
        if scale.numel() == 1 and scale.ndim <= 2:
            continue
        shape = (size, 1) if axis == 0 else (1, size)
        if scale.shape not in ((size,), shape):
            raise ValueError(f"{name} must be a scalar, ({size},), or {shape}")
    return a.shape[0], b.shape[1], a.shape[1]


_KEYS = ["M", "N", "K", "SA_SCALAR", "SB_SCALAR", "DEVICE"]
_ARGS = ["A", "B", "SA", "SB", "C", *_KEYS]
_LOCK = threading.RLock()


def _use_stream(m, n, k):
    return _in_domain("STREAM", m, n, k)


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
    BUFFER_MODE=0,
    CACHE_WRITEBACK=0,
    LONG_K=0,
    _record=None,
    **options,
):
    if FAMILY == _Algorithm.BUFFERED:
        if not (
            _buffer_candidate(
                M, N, K, BLOCK_M, BLOCK_N, BLOCK_K, num_warps, BUFFER_MODE
            )
            and _asm_eligible(A, B, SA, SB, C)
            and (GROUP_M, SPLIT_K, num_stages) == (1, 1, 2)
            and BUFFER_MODE in _BUFFER_MODES
        ):
            raise ValueError("unsupported FP8 staging configuration or tensor contract")
        grid = (triton.cdiv(M, BLOCK_M) * (N // BLOCK_N),)
        options = {}
        if _supports_buffer_mode():
            options["gemm_buffer_mode"] = _BUFFER_MODES[BUFFER_MODE]
        _buffered_gemm[grid](
            A,
            B,
            SA,
            SB,
            C,
            M,
            N,
            K,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
            num_warps=num_warps,
            num_stages=num_stages,
            kpack=2,
            **options,
        )
        return C
    kernel_options = {}
    if FAMILY not in (_Algorithm.DEFAULT, _Algorithm.TILED):
        geometry = _Geometry(BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, num_stages)
        plan = _plan(FAMILY, BLOCK_M, BLOCK_N, LONG_K)
        if SPLIT_K != 1 or not _registered_geometry(plan, geometry):
            raise ValueError("Invalid FP8 plan geometry")
        if not (
            _asm_eligible(A, B, SA, SB, C)
            and _matches_shape(plan, M, N, K)
            and _can_launch(num_warps)
        ):
            raise ValueError("Unsupported FP8 tensor, shape or device")
        if plan.algorithm != _Algorithm.INDEXER:
            if CACHE_WRITEBACK not in (0, 1) or (CACHE_WRITEBACK and not plan.long_k):
                raise ValueError("Unsupported writeback policy")
            _asm_launch(A, B, SA, SB, C, plan, bool(CACHE_WRITEBACK), _record)
            return C
        if not _index_allowed(M, N, K, geometry, _index_options(options)):
            raise ValueError("Unsupported Indexer configuration")
        kernel_options.update(CHAIN_DOT=True)
        if options["LOOP_UNROLL"]:
            kernel_options["LOOP_UNROLL"] = options["LOOP_UNROLL"]
        if options["FORCE_LAYOUT"]:
            kernel_options["mmac_layout_force"] = 1
        for key in ("SCALE_ASM", "WAVE_PRIORITY", "FIXED_INDEXER_NK", "SINGLE_M_TILE"):
            if options[key]:
                kernel_options[key] = True
        if options["PAD_M_LOAD"]:
            kernel_options["PAD_M_LOAD"] = not options["SINGLE_M_TILE"] or M < BLOCK_M

    # DEFAULT retains the existing routing; TILED competes with it
    # using tiled GEMM in the narrow-N domain.
    stream = FAMILY == _Algorithm.DEFAULT and _use_stream(M, N, K)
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
    elif SPLIT_K == 1:
        grid = (tiles,)
        # These are runtime scalar arguments, fixed for the plan's exact
        # dimensions and layout. Never capture tensors or workspace.
        scalars = (M, N, K, *strides, *C.stride())
        options = {**params, **scales, **kernel_options}
        _mm_w8a8_fp8_kernel[grid](A, B, SA, SB, C, *scalars, **options)
        if _record is not None and FAMILY == _Algorithm.DEFAULT:
            _record.launch = (_mm_w8a8_fp8_kernel, grid, scalars, options)
    else:
        _splitk_kernel[(tiles * SPLIT_K,)](
            A, B, partial, M, N, K, *strides, SPLIT_K=SPLIT_K, **params
        )
    if SPLIT_K > 1:
        # Both layouts store unscaled FP32 partials. Scaling them before
        # cancellation can overflow even when the final dot product is zero.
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
    launch = None

    def run(self, *args, **kwargs):
        # A resource retry may choose another algorithm. Record only the
        # final successful launch, never the inputs or an autotune workspace.
        self.launch = None
        return _pipeline(*args, **kwargs, _record=self)


def _variant_key(cfg):
    meta = cfg.kwargs
    return (
        _geometry(cfg),
        meta.get("CACHE_WRITEBACK", 0),
        _index_options(meta) if meta["FAMILY"] == _Algorithm.INDEXER else (),
    )


def _prune(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    m, n, k = (args[key] for key in ("M", "N", "K"))
    narrow = _use_stream(m, n, k)
    tensors = tuple(args.get(name) for name in ("A", "B", "SA", "SB", "C"))
    has_tensors = all(tensor is not None for tensor in tensors)
    seen_stream = set()
    policy = _policy()["pruning"]
    compatible = has_tensors and _asm_eligible(*tensors)
    eligible = {}
    legal = []
    inefficient = []
    cus = (
        torch.cuda.get_device_properties(tensors[0].device).multi_processor_count
        if compatible
        else 0
    )
    for config in configs:
        meta = config.kwargs
        family = meta.get("FAMILY", 0)
        if family == _Algorithm.BUFFERED:
            if compatible and _buffer_candidate(
                m,
                n,
                k,
                meta["BLOCK_M"],
                meta["BLOCK_N"],
                meta["BLOCK_K"],
                config.num_warps,
                meta["BUFFER_MODE"],
            ):
                legal.append(config)
            continue
        if family not in (_Algorithm.DEFAULT, _Algorithm.TILED):
            plan = _config_plan(config)
            if not compatible or meta.get("SPLIT_K") != 1:
                continue
            if plan not in eligible:
                eligible[plan] = {
                    _variant_key(z) for z in _eligible_variants(plan, m, n, k)
                }
            if _variant_key(config) in eligible[plan]:
                legal.append(config)
            continue

        if family == _Algorithm.TILED and not narrow:
            continue
        stream = family == _Algorithm.DEFAULT and narrow
        bm, bn, bk, sk = (
            meta[key] for key in ("BLOCK_M", "BLOCK_N", "BLOCK_K", "SPLIT_K")
        )
        if (
            not stream
            and bm * bn < policy["min_elements_per_lane"] * 64 * config.num_warps
        ):
            continue
        if (
            bm
            > max(policy["min_m_tile"], triton.next_power_of_2(m))
            * policy["max_m_tile_factor"]
        ):
            continue
        if sk > 1 and (
            sk > triton.cdiv(k, bk)
            or sk * m * n * 4 > policy["workspace_mib"] * 1024**2
        ):
            continue
        if stream:
            # The swapped kernel has a fixed 16-row fragment and no GROUP_M.
            signature = (bn, bk, sk, config.num_warps, config.num_stages)
            if signature in seen_stream:
                continue
            seen_stream.add(signature)
        else:
            rows, cols = triton.cdiv(m, bm), triton.cdiv(n, bn)
            tiles = rows * cols
            if (
                tiles * sk < cus * policy["min_grid_coverage"]
                and m * n < tiles * bm * bn * policy["min_tile_efficiency"]
            ):
                inefficient.append(config)
                continue
        legal.append(config)
    if inefficient and not any(
        c.kwargs.get("FAMILY", 0) in (_Algorithm.DEFAULT, _Algorithm.TILED)
        for c in legal
    ):
        legal.extend(inefficient)
    return legal


@lru_cache(maxsize=128)
def _registered_geometry(plan, geometry):
    return any(_geometry(cfg) == geometry for cfg in _specializations().get(plan, ()))


def _extra_configs(families, buffered=False):
    catalog = _specializations()
    configs = [
        cfg for f in families for cfg in catalog[f] if _can_launch(cfg.num_warps)
    ]
    if buffered:
        configs.extend(_tuned("mm_w8a8_fp8_buffered"))
    return configs


def _shortlist(configs, m, n, k, cus):
    """Rank generic tiles on a cache miss. Keep every legal specialization."""
    limit = _policy()["pruning"]["generic_top_k"]
    if limit <= 0 or not _in_domain("SHORTLIST", m, n, k):
        return configs
    generic = [c for c in configs if c.kwargs["FAMILY"] == _Algorithm.DEFAULT]
    if len(generic) <= limit or len(generic) == len(configs):
        return configs

    def cost(cfg):
        bm, bn, bk, group, waves, stages = _geometry(cfg)
        sk = cfg.kwargs["SPLIT_K"]
        tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
        # Approximate padded FP8 traffic and FP32 partial writes + reads.
        depth = triton.cdiv(k, bk * sk) * bk
        traffic = (bm + bn) * depth + (8 * bm * bn if sk > 1 else 0)
        # Penalize underfilled grids. Prefer shallow pipelines on equal traffic.
        return (max(tiles * sk, cus) * traffic, stages, waves, -group, -bk)

    selected = set(sorted(generic, key=cost)[:limit])
    return [
        c for c in configs if c.kwargs["FAMILY"] != _Algorithm.DEFAULT or c in selected
    ]


# Optional external overrides are immutable for the process lifetime.
# Use a new file name when deploying another version.
@lru_cache(maxsize=4)
def _offline_profile(path):
    profile = json.loads(Path(path).read_text())
    buckets = {key: [cfg] for key, cfg in profile["buckets"].items()}
    for key, configs in profile.get("bucket_fallbacks", {}).items():
        buckets.setdefault(key, []).extend(configs)
    return profile["exact"], buckets, profile.get("device_exact", {})


def _signature(meta):
    # Different search spaces pad optional fields with zero.
    return tuple(sorted((key, value) for key, value in meta.items() if value))


@lru_cache(maxsize=1)
def _gfx938_rules():
    """Measured FP8 preferences. Only a matching entry in _prune may launch."""
    alg = _Algorithm

    def tile(family, bm, bn, bk, warps, *, group=1, split=1, stages=1, **options):
        return _signature(
            dict(
                FAMILY=int(family),
                BLOCK_M=bm,
                BLOCK_N=bn,
                BLOCK_K=bk,
                GROUP_M=group,
                SPLIT_K=split,
                num_warps=warps,
                num_stages=stages,
                num_ctas=1,
                **options,
            )
        )

    direct64 = tile(alg.DIRECT_LDS, 64, 64, 128, 4)
    direct128 = tile(alg.DIRECT_LDS, 128, 128, 64, 4)
    direct192 = tile(alg.DIRECT_LDS, 192, 128, 64, 4)
    panel64 = tile(alg.WS_PANEL, 64, 256, 128, 8)
    panel128 = tile(alg.WS_PANEL, 128, 256, 128, 8)
    deep64 = tile(alg.WS_DEEP, 64, 128, 256, 8)
    deep128 = tile(alg.WS_DEEP, 128, 128, 256, 12)
    narrow = tile(alg.WS_DEEP, 128, 96, 256, 12)
    rect128 = tile(alg.WS_RECT, 128, 192, 128, 8)
    rect256 = tile(alg.WS_RECT, 256, 192, 128, 12)
    wide128 = tile(alg.WS_WIDE, 128, 256, 128, 8)
    wide256 = tile(alg.WS_WIDE, 256, 256, 128, 12)
    long_k = tile(alg.WS_WIDE, 256, 256, 128, 12, LONG_K=1)
    writeback = tile(alg.WS_WIDE, 256, 256, 128, 12, LONG_K=1, CACHE_WRITEBACK=1)
    transposed = tile(alg.WS_TRANSPOSED, 192, 256, 128, 12)
    generic64 = tile(alg.DEFAULT, 64, 64, 256, 4, group=8)
    split32 = tile(alg.DEFAULT, 32, 64, 256, 4, group=8, split=4)
    generic128 = tile(alg.DEFAULT, 128, 128, 128, 4, group=8)

    # Each row gives an inclusive upper M bound, the preferred signature and
    # optional alternatives in order. Adjacent identical buckets are merged.
    ranges = {
        (1792, 5120): (
            (64, split32),
            (128, direct64),
            (256, deep64),
            (384, narrow),
            (512, direct128),
            (576, panel64, panel128),
            (768, direct192, panel128),
            (1024, panel128),
        ),
        (4096, 1280): (
            (64, tile(alg.DEFAULT, 32, 64, 256, 8)),
            (128, deep64),
            (192, generic64),
            (256, deep128, wide128),
            (512, wide128),
            (1024, wide256),
        ),
        (4608, 5120): (
            (64, split32),
            (128, panel64),
            (384, panel128),
            (768, wide256),
            (896, panel128),
            (960, transposed),
            (1024, transposed, generic128),
        ),
        (5120, 2304): (
            (64, tile(alg.DEFAULT, 32, 32, 256, 2, group=8)),
            (384, wide128),
            (768, wide256),
            (1024, transposed),
        ),
        (5120, 8192): (
            (64, tile(alg.DEFAULT, 128, 128, 128, 4, group=8, split=4)),
            (128, narrow),
            (192, transposed),
            (256, rect128, transposed),
            (384, panel128, transposed),
            (576, transposed),
            (768, wide256),
            (1024, transposed),
        ),
        (25600, 6144): (
            (64, generic64),
            (128, wide128),
            (1024, writeback),
        ),
        (32768, 1280): (
            (64, tile(alg.DEFAULT, 64, 128, 128, 4, group=8)),
            (128, wide128),
            (1024, wide256),
        ),
    }

    # Keep the small-M winners and only those prefill winners that differ
    # from their first interval choice. An illegal exception still tries the interval.
    exact = {}

    def prefer(n, k, rows, choice):
        for m in rows:
            exact[m, n, k] = choice

    prefer(1792, 5120, (8, 16), tile(alg.LOCAL_SPLIT_K, 16, 32, 256, 4))
    prefer(1792, 5120, (24, 32), tile(alg.LOCAL_SPLIT_K, 32, 32, 256, 4))
    prefer(4096, 1280, (8, 16), tile(alg.LOCAL_SPLIT_K, 16, 64, 256, 4))
    indexer = tile(
        alg.INDEXER,
        32,
        64,
        128,
        4,
        group=8,
        stages=2,
        FIXED_INDEXER_NK=1,
        LOOP_UNROLL=5,
        PAD_M_LOAD=1,
        SINGLE_M_TILE=1,
    )
    prefer(4096, 1280, (24,), indexer)
    prefer(
        4096, 1280, (32,), tile(alg.BUFFERED, 16, 32, 256, 1, stages=2, BUFFER_MODE=1)
    )
    local_wide = tile(alg.LOCAL_SPLIT_K_WIDE, 16, 96, 256, 4)
    direct_small = tile(alg.DIRECT_LDS_SMALL_M, 32, 96, 128, 4)
    for n, k in ((4608, 5120), (5120, 2304), (5120, 8192)):
        prefer(n, k, (8, 16), local_wide)
        prefer(n, k, (24, 32), direct_small)
    prefer(25600, 6144, (8, 12, 16), tile(alg.DEFAULT, 16, 32, 256, 2, group=8))
    prefer(25600, 6144, (24, 32), tile(alg.DEFAULT, 32, 64, 256, 4, group=8))
    prefer(32768, 1280, (8, 12, 16), tile(alg.DEFAULT, 16, 32, 256, 1, group=8))
    prefer(32768, 1280, (24, 32), tile(alg.DEFAULT, 32, 64, 256, 4))

    prefer(1792, 5120, (432, 488, 504), deep128)
    prefer(4608, 5120, (120, 128), narrow)
    prefer(4608, 5120, (232, 240, 248, 256), rect128)
    prefer(4608, 5120, (432, 488, 496, 504, 512), rect256)
    prefer(4608, 5120, (560,), transposed)
    prefer(5120, 2304, (120, 128), narrow)
    prefer(25600, 6144, (376, 504, 888), long_k)
    return exact, ranges


def _inference_targets(m, n, k, path, device):
    if path:
        # Explicit profiles replace the built-ins, including on a partial miss.
        exact, buckets, reference = _offline_profile(path)
        shape = f"{m},{n},{k}"
        if shape in reference:
            target = reference[shape].get(str(device))
            if target is None:
                raise ValueError(f"No FP8 reference for {shape} on {device}")
            yield "reference", _signature(target)
        if exact.get(shape) is not None:
            yield "exact", _signature(exact[shape])
        if m > 32:
            bucket = triton.cdiv(m, 64)
            for rank, cfg in enumerate(buckets.get(f"{bucket},{n},{k}", ())):
                if cfg is not None:
                    yield "bucket" if rank == 0 else "bucket_fallback", _signature(cfg)
        return

    exact, ranges = _gfx938_rules()
    if (m, n, k) in exact:
        yield "exact", exact[m, n, k]
    if m > 32:
        for row in ranges.get((n, k), ()):
            if m <= row[0]:
                yield "bucket", row[1]
                for alt in row[2:]:
                    yield "bucket_fallback", alt
                return


def _generic_cost(cfg, m, n, k, cus):
    bm, bn, bk, group, waves, stages = _geometry(cfg)
    sk = cfg.kwargs["SPLIT_K"]
    if _use_stream(m, n, k):
        bm = 16
    tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    depth = triton.cdiv(k, bk * sk) * bk
    # Score padded work and traffic in byte equivalents, including the
    # last partially occupied grid wave and FP32 partial writes + reads.
    programs = triton.cdiv(tiles * sk, cus) * cus
    score = programs * depth * (bm + bn + bm * bn / 64)
    if sk > 1:
        score += 8 * sk * m * n + cus * 16384
    return score, stages, waves, -group, -bk


def _inference_config(legal, m, n, k, compatible, cus, path, device):
    if compatible:
        for source, want in _inference_targets(m, n, k, path, device):
            for cfg in legal:
                if _signature(cfg.all_kwargs()) == want:
                    return cfg, source
            if source == "reference":
                raise ValueError(f"Illegal FP8 reference for {m},{n},{k} on {device}")
        if m in (1, 2, 4, 8, 12):
            for cfg in legal:
                if cfg.kwargs["FAMILY"] in (
                    _Algorithm.LOCAL_SPLIT_K,
                    _Algorithm.LOCAL_SPLIT_K_WIDE,
                ):
                    return cfg, "local_split"
    generic = [c for c in legal if c.kwargs["FAMILY"] == _Algorithm.DEFAULT]
    if not generic:
        raise RuntimeError("No legal generic FP8 GEMM configuration")
    return min(generic, key=lambda c: _generic_cost(c, m, n, k, cus)), "generic"


def _infer(tuner, args, compatible, path):
    a, _, _, _, _, m, n, k, *_ = args
    # Do not retain the input tensors or share selections with ConfigCache.
    if tuner._inference_space is not tuner.configs:
        tuner._inference_space = tuner.configs
        tuner._selections.clear()
    key = (a.device, m, n, k, compatible, path)
    entry = tuner._selections.get(key)
    if entry is None:
        legal = _prune(tuner.configs, dict(zip(_ARGS, args)))
        cus = torch.cuda.get_device_properties(a.device).multi_processor_count
        entry = _inference_config(legal, m, n, k, compatible, cus, path, a.device)
        tuner._selections[key] = entry
        if len(tuner._selections) > 512:
            tuner._selections.popitem(last=False)
    config, tuner.inference_source = entry
    tuner.best_config = config
    tuner.benchmark_success_count = tuner.benchmark_cache_hit_count = 0
    tuner._last_benchmark_args = _hold_benchmark_value(args)
    tuner._last_benchmark_meta = {}

    def launch(cfg):
        meta = cfg.all_kwargs()
        if cfg.pre_hook is not None:
            cfg.pre_hook({**dict(zip(_ARGS, args)), **meta})
        tuner.fn.run(*args, **meta)

    try:
        launch(config)
    except _TritonOutOfResources:
        # Only a launch rejected before submission can be retried.
        tuner._selections.pop(key, None)
        if tuner.inference_source == "reference":
            raise
        legal = _prune(tuner.configs, dict(zip(_ARGS, args)))
        for alt in sorted(
            legal, key=lambda c: c.kwargs["BLOCK_M"] * c.kwargs["BLOCK_N"]
        ):
            if alt is config or alt.kwargs["FAMILY"] != _Algorithm.DEFAULT:
                continue
            try:
                launch(alt)
            except _TritonOutOfResources:
                continue
            tuner.best_config = alt
            tuner.inference_source = "resource_fallback"
            tuner._selections[key] = alt, tuner.inference_source
            return
        raise


class _PipelineTuner(LibTuner.get("flagtune")):
    def __init__(self, *args, families=(), buffered=False, **kwargs):
        self._selections = OrderedDict()
        self._inference_space = None
        self.buffered = buffered
        self.families = families
        super().__init__(*args, **kwargs)

    def _make_config_table_name(self):
        # Winner domains differ even when both loaders return identical configs.
        # Exact per-config benchmark timings remain reusable across modes.
        return f"{super()._make_config_table_name()}_{self._flagtune_mode.value}"

    def prune_configs(self, kwargs):
        legal = super().prune_configs(kwargs)
        if (
            self._flagtune_mode != runtime.TuningMode.DEFAULT
            or self._run_mode == LibTunerRunMode.EXHAUSTIVE_COLLECTION
            or not (self.families or self.buffered)
        ):
            return legal
        args = {**self.nargs, **kwargs}
        cus = torch.cuda.get_device_properties(args["A"].device).multi_processor_count
        return _shortlist(legal, args["M"], args["N"], args["K"], cus)

    @cached_property
    def cache_key(self):
        backend = Path(__file__).parent.parent
        files = (
            Path(__file__),
            _POLICY_PATH,
            backend / "tune_configs.yaml",
        )
        return hashlib.sha256(b"".join(path.read_bytes() for path in files)).hexdigest()

    def _flagtune_configs_for_mode(self, op_name, mode):
        configs, strategy = super()._flagtune_configs_for_mode(op_name, mode)
        if mode is runtime.TuningMode.EXPANDED:
            configs = [
                *configs,
                *_extra_configs(self.families, self.buffered),
            ]
        # ConfigCache stores a fixed set of columns for each search space.
        fields = sorted(set().union(*(cfg.kwargs for cfg in configs)))
        defaults = dict.fromkeys(fields, 0)
        defaults["GROUP_M"] = 1
        configs = _resolve_configs(configs)
        for cfg in configs:
            cfg.kwargs = {**defaults, **cfg.kwargs}

        return configs, strategy


@lru_cache(maxsize=64)
def _get_tuner(families=(), buffered=False):
    configs = [
        *_tuned("mm_w8a8_fp8"),
        *_extra_configs(families, buffered),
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
        families=families,
        buffered=buffered,
    )
    return tuner


# FlagTune owns selection, pruning, retries and persistence. Only replay exact
# single-kernel recipes. A pipeline may otherwise allocate a split-K workspace
# or launch a separate reduction and cannot itself be wrapped by LibEntry.
# Exact plans are cheap and share binaries. Keep a working set of 16 row
# counts across seven projections without evicting the recurring tail tiles.
_PLAN_LIMIT = 128
_LAUNCHES = OrderedDict()


def _wide_enabled():
    value = os.environ.get("FLAGGEMS_HYGON_FP8_WS_WIDE")
    if value is None:
        value = os.environ.get("FLAGGEMS_HYGON_FP8_K11_LAB", "1")
    return value == "1"


def _launch_key(a, b, sa, sb, out, m, n, k):
    if torch.cuda.is_current_stream_capturing():
        return None
    knobs = getattr(triton, "knobs", None)
    if knobs is None or not hasattr(knobs, "hcu"):
        return None
    if (
        knobs.runtime.debug
        or knobs.compilation.instrumentation_mode
        or os.environ.get("FLAGTREE_LITE_DIST")
    ):
        return None
    prism = sys.modules.get("flagtree._flagprism")
    if prism is not None and getattr(prism, "_components", True):
        return None
    # Use JIT binding for nonstandard extensions. HCU specializes on the
    # size of the underlying allocation, not just the visible tensor shape.
    if knobs.hcu.use_buffer_ops:
        sizes = (
            a.untyped_storage().nbytes() < 2**31,
            b.untyped_storage().nbytes() < 2**31,
            out.untyped_storage().nbytes() < 2**31,
            sa.untyped_storage().nbytes() < 2**31,
            sb.untyped_storage().nbytes() < 2**31,
        )
    else:
        sizes = ()
    return (
        os.getpid(),
        a.device.index,
        m,
        n,
        k,
        sizes,
        # Only singleton dimensions permit noncanonical contiguous strides.
        (out.stride(), sa.stride(0), sb.stride(0)) if m == 1 or n == 1 else (),
        _asm_gemm,
        _mm_w8a8_fp8_kernel,
        _wide_enabled(),
        _flagtune_state_key(),
        os.environ.get("FLAGGEMS_HYGON_FP8_DISPATCH"),
        os.environ.get("FLAGGEMS_HYGON_FP8_PROFILE"),
    )


@dataclass
class _LaunchPlan:
    tuner: object
    cache: object
    configs: object
    config: object
    jit: object
    grid: tuple
    static_args: tuple
    options: dict
    device_name: str
    entry: object = None

    def valid(self):
        t = self.tuner
        return (
            not getattr(self.jit, "pre_run_hooks", True)
            and not getattr(self.jit, "debug", False)
            and _get_tuner(t.families, t.buffered) is t
            and not getattr(t, "strict_early_config_prune", False)
            and t.cache is self.cache
            and t.configs is self.configs
            and t._run_mode is LibTunerRunMode.NORMAL
            and t._flagtune_mode is runtime.TuningMode.DEFAULT
            and self.config.pre_hook is None
            and getattr(t, "shared_config_pre_hook", None) is None
            and not getattr(t, "_flagtune_op_id", None)
        )

    def submit(self, a, b, sa, sb, out, m, n, k):
        # Mirror LibTuner's per-call benchmark bookkeeping on a warm hit.
        t = self.tuner
        t.best_config = self.config
        t.benchmark_success_count = t.benchmark_cache_hit_count = 0
        t._last_benchmark_args = (
            weakref.ref(a),
            weakref.ref(b),
            weakref.ref(sa),
            weakref.ref(sb),
            weakref.ref(out),
            m,
            n,
            k,
            m == 1,
            n == 1,
            self.device_name,
        )
        t._last_benchmark_meta = {}
        if self.entry is None:
            self.entry = libentry(cache_binding=True)(self.jit)
        self.entry.run(
            a,
            b,
            sa,
            sb,
            out,
            *self.static_args,
            grid=self.grid,
            warmup=False,
            **self.options,
        )


def _remember_launch(key, tuner, device):
    recorded = tuner.fn.launch
    tuner.fn.launch = None
    config = tuner.best_config
    if recorded is None or config.kwargs.get("SPLIT_K") != 1:
        return
    jit, grid, static_args, opts = recorded
    family = config.kwargs.get("FAMILY", _Algorithm.DEFAULT)
    if jit is _mm_w8a8_fp8_kernel:
        if family != _Algorithm.DEFAULT:
            return
    elif jit is not _asm_gemm or family not in (
        # Local reductions complete within a CTA and use the same one-kernel ABI.
        _Algorithm.LOCAL_SPLIT_K,
        _Algorithm.LOCAL_SPLIT_K_WIDE,
        _Algorithm.DIRECT_LDS,
        _Algorithm.WS_PANEL,
        _Algorithm.WS_DEEP,
        _Algorithm.WS_WIDE,
        _Algorithm.WS_RECT,
        _Algorithm.WS_TRANSPOSED,
    ):
        return
    plan = _LaunchPlan(
        tuner,
        tuner.cache,
        tuner.configs,
        config,
        jit,
        grid,
        static_args,
        opts,
        str(device),
    )
    if plan.valid():
        _LAUNCHES[key] = plan
        if len(_LAUNCHES) > _PLAN_LIMIT:
            _LAUNCHES.popitem(last=False)


def _candidate_groups(a, b, sa, sb, out):
    m, k = a.shape
    n = b.shape[1]
    if not _asm_eligible(a, b, sa, sb, out):
        return (), False
    return _shape_groups(m, n, k)


def _shape_groups(m, n, k):
    groups = [
        f
        for f in _specializations()
        if _eligible_variants(f, m, n, k)
        and (f.algorithm != _Algorithm.WS_WIDE or f.bm != 128 or _wide_enabled())
    ]

    return tuple(groups), _indexer_sync_domain(m, n, k) or (
        _buffer_domain(m, n, k) and _supports_buffer_mode()
    )


def _run(a, b, scale_a, scale_b, out, m, n, k):
    if m == 0 or n == 0:
        return out
    if k == 0:
        return out.zero_()
    sa, sb = scale_a.reshape(-1), scale_b.reshape(-1)
    eligible = _asm_eligible(a, b, sa, sb, out)
    if not all(type(x) in _PLAIN_TENSORS for x in (a, b, out, sa, sb)):
        with torch_device_fn.device(a.device):
            return _dispatch(a, b, sa, sb, out, m, n, k, eligible, cacheable=False)
    if a.device.index == torch.cuda.current_device():
        return _dispatch(a, b, sa, sb, out, m, n, k, eligible)
    with torch_device_fn.device(a.device):
        return _dispatch(a, b, sa, sb, out, m, n, k, eligible)


def _dispatch(a, b, sa, sb, out, m, n, k, eligible, cacheable=True):
    with _LOCK:
        key = (
            _launch_key(a, b, sa, sb, out, m, n, k) if eligible and cacheable else None
        )
        if key is not None:
            plan = _LAUNCHES.get(key)
            if plan is not None:
                if plan.valid():
                    _LAUNCHES.move_to_end(key)
                    plan.submit(a, b, sa, sb, out, m, n, k)
                    return out
                del _LAUNCHES[key]
        families, buffered = _shape_groups(m, n, k) if eligible else ((), False)
        tuner = _get_tuner(families, buffered)
        tuner.apply_flagtune()
        args = (
            a,
            b,
            sa,
            sb,
            out,
            m,
            n,
            k,
            sa.numel() == 1,
            sb.numel() == 1,
            str(a.device),
        )
        if (
            os.getenv("FLAGGEMS_HYGON_FP8_DISPATCH") == "heuristic"
            and tuner._run_mode is LibTunerRunMode.NORMAL
            and tuner._flagtune_mode is runtime.TuningMode.DEFAULT
            and not tuner.strict_early_config_prune
            and getattr(tuner, "shared_config_pre_hook", None) is None
        ):
            _infer(tuner, args, eligible, os.getenv("FLAGGEMS_HYGON_FP8_PROFILE"))
        else:
            tuner.run(*args)
        if key is not None:
            _remember_launch(key, tuner, a.device)
        else:
            tuner.fn.launch = None
    return out


# ---- Optional preloaded inference path ----

_PLAIN_TENSORS = (torch.Tensor, torch.nn.Parameter)


def _instrumented():
    return (
        _fp8_host.hooks_active()
        or triton.knobs.runtime.debug
        or triton.knobs.compilation.instrumentation_mode
        or getattr(sys.modules.get("flagtree._flagprism"), "_components", False)
    )


def _native_inputs(a, b, sa, sb):
    return (
        type(a) in _PLAIN_TENSORS
        and type(b) in _PLAIN_TENSORS
        and type(sa) in _PLAIN_TENSORS
        and type(sb) in _PLAIN_TENSORS
        and not _instrumented()
    )


def _fallback(a, b, sa, sb, out):
    # Called only after C++ validation and before any device submission.
    _run(a, b, sa, sb, out, a.shape[0], b.shape[1], a.shape[1])


_fp8_host.register_fallback(_fallback)


# ---- Public API ----


def prepare_jit():
    """Prepare the built-in gfx938 inference policy on the current worker.

    Call after selecting the device and before graph capture. Returns the
    unique signature count. Requires matching Python and HCU C++ wheels.
    Cold caches require a working compiler. Publish only after complete success.
    """
    ext = _fp8_host._extension()
    if not hasattr(ext, "require_wheels") or not hasattr(ext, "prepare_jit"):
        raise RuntimeError(_fp8_host._WHEEL_ERROR)
    ext.require_wheels()
    if _instrumented():
        raise RuntimeError("Cannot prepare HCU FP8 while instrumentation is active")
    from flag_gems import config

    with _LOCK:
        count = ext.prepare_jit(torch.cuda.current_device())
        if count <= 0:
            raise RuntimeError("HCU FP8 preload returned no signatures")
        _fp8_host.operators = config.c_operators
        return count


def prepare_aot():
    """Compatibility entry point for workers that previously loaded embedded kernels."""
    return prepare_jit()


def _options(bias, scale_result, out_dtype, use_fast_accum):
    # Older HCU callers passed out_dtype as the fifth positional argument.
    if isinstance(bias, torch.dtype) and out_dtype is None:
        out_dtype, bias = bias, None
    if bias is not None or scale_result is not None:
        raise NotImplementedError(
            "Hygon mm_w8a8_fp8 does not support bias or scale_result"
        )
    if not isinstance(use_fast_accum, bool):
        raise TypeError("use_fast_accum must be a bool")
    if out_dtype is not None and out_dtype not in _OUTPUT_DTYPES:
        raise TypeError("unsupported output dtype")
    return out_dtype


def mm_w8a8_fp8(
    input,
    mat2,
    scale_a,
    scale_b,
    bias=None,
    scale_result=None,
    out_dtype=None,
    use_fast_accum=False,
    *,
    out=None,
):
    """Multiply prequantized FP8 matrices with FP32 accumulation and scales.

    HCU defaults to BF16 when no output is supplied. A scale is scalar,
    [M] or [M,1]. B scale is scalar, [N] or [1,N]. Both accumulation
    settings retain FP32. Bias and result scaling are unsupported.
    """
    if out is not None:
        return mm_w8a8_fp8_out(
            input,
            mat2,
            scale_a,
            scale_b,
            bias,
            scale_result,
            out_dtype,
            use_fast_accum,
            out=out,
        )
    dtype = _options(bias, scale_result, out_dtype, use_fast_accum)
    ops = _fp8_host.operators
    if ops is not None and _native_inputs(input, mat2, scale_a, scale_b):
        return ops.mm_w8a8_fp8(
            input,
            mat2,
            scale_a,
            scale_b,
            out_dtype=dtype,
            use_fast_accum=use_fast_accum,
        )
    m, n, k = _validate(input, mat2, scale_a, scale_b)
    result = torch.empty((m, n), device=input.device, dtype=dtype or torch.bfloat16)
    return _run(input, mat2, scale_a, scale_b, result, m, n, k)


def mm_w8a8_fp8_out(
    input,
    mat2,
    scale_a,
    scale_b,
    bias=None,
    scale_result=None,
    out_dtype=None,
    use_fast_accum=False,
    *,
    out,
):
    """Write into a contiguous [M,N] tensor, resizing an empty out in place."""
    dtype = _options(bias, scale_result, out_dtype, use_fast_accum)
    if not isinstance(out, torch.Tensor) or out.dtype not in _OUTPUT_DTYPES:
        raise TypeError("unsupported output dtype")
    if dtype is not None and dtype != out.dtype:
        raise ValueError("out_dtype must match out.dtype")
    ops = _fp8_host.operators
    if (
        ops is not None
        and type(out) in _PLAIN_TENSORS
        and _native_inputs(input, mat2, scale_a, scale_b)
    ):
        return ops.mm_w8a8_fp8_out(
            input, mat2, scale_a, scale_b, out=out, use_fast_accum=use_fast_accum
        )
    m, n, k = _validate(input, mat2, scale_a, scale_b)
    if out.device != input.device or not out.is_contiguous():
        raise ValueError("out must be contiguous on the input device")
    if out.shape != (m, n):
        if out.numel():
            raise ValueError("out must have shape [M,N] or be empty")
        out.resize_(m, n)
    return _run(input, mat2, scale_a, scale_b, out, m, n, k)
