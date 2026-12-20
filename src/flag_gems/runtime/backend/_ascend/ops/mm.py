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

import contextlib
import logging
import os
import threading
from functools import lru_cache

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend import heuristics_config_utils as _hcu
from flag_gems.utils import libentry, libtuner

from .copy import copy as copy_tensor
from .zeros import zero_, zeros

logger = logging.getLogger(__name__)


_BLOCKIFY_LOCK = threading.RLock()


@contextlib.contextmanager
def _blockified():
    # Some A2/A3 compiler versions still read the environment when emitting the
    # blockify pass, even if the launcher accepts a per-kernel option.
    with _BLOCKIFY_LOCK:
        previous = os.environ.get("TRITON_ALL_BLOCKS_PARALLEL")
        os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = "1"
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("TRITON_ALL_BLOCKS_PARALLEL", None)
            else:
                os.environ["TRITON_ALL_BLOCKS_PARALLEL"] = previous


def _prune_mm_configs(configs, named_args, **kwargs):
    if not configs:
        return configs
    args = {**named_args, **kwargs}
    m, n, k = args["M"], args["N"], args["K"]
    if 256 <= m <= 512 and 256 <= n <= 512 and k >= 128:
        preferred = [
            config
            for config in configs
            if (
                config.kwargs["BLOCK_M"],
                config.kwargs["BLOCK_N"],
                config.kwargs["BLOCK_K"],
            )
            == (64, 128, 128)
        ]
        if preferred:
            return preferred
    large_aligned = min(m, n) >= 1024 and m % 128 == 0 and n % 128 == 0
    if not large_aligned:
        configs = [
            config
            for config in configs
            if config.kwargs["BLOCK_M"] <= 128
            and config.kwargs["BLOCK_N"] <= 128
            and config.kwargs["BLOCK_K"] <= 256
        ]
    program_counts = {
        id(config): triton.cdiv(m, config.kwargs["BLOCK_M"])
        * triton.cdiv(n, config.kwargs["BLOCK_N"])
        for config in configs
    }
    min_programs = min(program_counts.values())
    max_programs = max(1, 2 * min_programs)
    candidates = [
        config for config in configs if program_counts[id(config)] <= max_programs
    ]
    if large_aligned:
        if k >= 1024:
            if args["A"].dtype == torch.float32:
                preferred = [
                    config
                    for config in candidates
                    if (
                        config.kwargs["BLOCK_M"],
                        config.kwargs["BLOCK_N"],
                        config.kwargs["BLOCK_K"],
                    )
                    in ((128, 256, 128), (256, 128, 128))
                ]
                if preferred:
                    return preferred
                preferred_block_k = (256,)
            elif args["A"].dtype in (torch.float16, torch.bfloat16):
                preferred = [
                    config
                    for config in candidates
                    if (
                        config.kwargs["BLOCK_M"],
                        config.kwargs["BLOCK_N"],
                        config.kwargs["BLOCK_K"],
                    )
                    in ((128, 256, 256), (256, 128, 256))
                ]
                if preferred:
                    return preferred
                preferred_block_k = (256,)
            else:
                preferred_block_k = (256,)
        else:
            preferred_block_k = (128,)
        preferred = [
            config
            for config in candidates
            if config.kwargs["BLOCK_K"] in preferred_block_k
        ]
        if preferred:
            return preferred
    return candidates


def _mm_heur_divisible_m(args):
    return args["M"] % args["BLOCK_M"] == 0


def _mm_heur_divisible_n(args):
    return args["N"] % args["BLOCK_N"] == 0


def _mm_capped_grid(num_tiles):
    return (min(num_tiles, _MAX_CORE_DIM),)


def _mm_grid(M, N, meta):
    num_tiles = triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"])
    return _mm_capped_grid(num_tiles * meta.get("SPLIT_K", 1))


# Ascend's launch coreDim is uint16. Keep the grid bounded even when the
# compiler cannot automatically map logical programs onto physical cores.
_MAX_CORE_DIM = 65535


_MM_HEURISTICS = {
    **_hcu.HEURISTICS_CONFIGS["mm"],
    "DIVISIBLE_M": _mm_heur_divisible_m,
    "DIVISIBLE_N": _mm_heur_divisible_n,
}


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mm"),
    key=["M", "N", "K"],
    prune_configs_by={"early_config_prune": _prune_mm_configs},
)
@triton.heuristics(_MM_HEURISTICS)
@triton.jit
def mm_kernel(
    A,
    B,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    dot_out_dtype: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    DIVISIBLE_M: tl.constexpr,
    DIVISIBLE_N: tl.constexpr,
):
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    width = GROUP_M * grid_n
    # Preserve the base pointers before the per-tile computation advances them.
    A_base = A
    B_base = B
    C_base = C
    # Flatten both the output-tile and split-K dimensions. Capping only one
    # axis of a 2D grid would still allow their product to exceed coreDim.
    for task_id in range(
        tl.program_id(0), grid_m * grid_n * SPLIT_K, tl.num_programs(0)
    ):
        pid = task_id // SPLIT_K
        pid_z = task_id % SPLIT_K
        group_id = pid // width
        group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
        pid_m = group_id * GROUP_M + (pid % group_size)
        pid_n = (pid % width) // (group_size)
        ram = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rbn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = pid_z * BLOCK_K + tl.arange(0, BLOCK_K)
        A = A + (ram[:, None] * stride_am + rk[None, :] * stride_ak)
        B = B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=dot_out_dtype)
        for k in range(0, tl.cdiv(K, BLOCK_K * SPLIT_K)):
            if EVEN_K:
                a = tl.load(A, mask=(ram < M)[:, None], other=0.0)
                b = tl.load(B, mask=(rbn < N)[None, :], other=0.0)
            else:
                k_remaining = K - k * (BLOCK_K * SPLIT_K)
                a = tl.load(
                    A,
                    mask=(rk[None, :] < k_remaining) & (ram < M)[:, None],
                    other=0.0,
                )
                b = tl.load(
                    B,
                    mask=(rk[:, None] < k_remaining) & (rbn < N)[None, :],
                    other=0.0,
                )
            if a.dtype != b.dtype:
                a = a.to(C.dtype.element_ty)
                b = b.to(C.dtype.element_ty)
            acc += tl.dot(a, b, out_dtype=dot_out_dtype, allow_tf32=False)
            A += BLOCK_K * SPLIT_K * stride_ak
            B += BLOCK_K * SPLIT_K * stride_bk
        acc = acc.to(C.dtype.element_ty)
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        C = C + (rm[:, None] * stride_cm + rn[None, :] * stride_cn)
        mask = (rm < M)[:, None] & (rn < N)[None, :]
        if SPLIT_K == 1:
            tl.store(C, acc, mask=mask)
        else:
            tl.atomic_add(C, acc, mask=mask)
        # Restore scalar pointers so the next tile starts from the same bases.
        A = A_base
        B = B_base
        C = C_base


_ordered_datatypes = [torch.float16, torch.bfloat16, torch.float32]


@libentry()
@triton.jit
def _mm_narrow_n_kernel(
    A,
    B,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # A few output columns do not fill a Cube tile. Reduce independent
    # output elements on Vector cores, accumulating products in FP32.
    for pid in range(tl.program_id(0), tl.cdiv(M, BLOCK_OUT), tl.num_programs(0)):
        rows = pid * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
        rk = tl.arange(0, BLOCK_K)
        row_acc = tl.zeros((BLOCK_OUT, BLOCK_K), tl.float32)
        for start in range(tl.cdiv(K, BLOCK_K)):
            kk = start * BLOCK_K + rk
            a_rows = tl.load(
                A + rows[:, None] * K + kk[None, :],
                mask=(rows < M)[:, None] & (kk < K)[None, :],
                other=0.0,
            ).to(tl.float32)
            b_vec = tl.load(B + kk, mask=kk < K, other=0.0).to(tl.float32)
            row_acc += a_rows * b_vec[None, :]
        tl.store(C + rows, tl.sum(row_acc, axis=1), mask=rows < M)


@libentry()
@triton.jit
def _mm_nt_kernel(
    A,
    B,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLITS: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid // tl.cdiv(N, BLOCK_N) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid % tl.cdiv(N, BLOCK_N) * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    total_tiles = tl.cdiv(K, BLOCK_K)
    if SPLITS == 1:
        first_tile = 0
        num_tiles = total_tiles
    else:
        split = tl.program_id(1)
        tiles_per_split = total_tiles // SPLITS
        extra_tiles = total_tiles % SPLITS
        first_tile = split * tiles_per_split + tl.minimum(split, extra_tiles)
        num_tiles = tiles_per_split + (split < extra_tiles).to(tl.int32)
    for tile in tl.range(num_tiles):
        kk = (first_tile + tile) * BLOCK_K + rk
        a = tl.load(
            A + rows[:, None] * K + kk[None, :],
            mask=(rows < M)[:, None] & (kk < K)[None, :],
            other=0.0,
        )
        bt = tl.load(
            B + cols[:, None] * K + kk[None, :],
            mask=(cols < N)[:, None] & (kk < K)[None, :],
            other=0.0,
        )
        al.compile_hint(a, "dot_pad_only_k")
        al.compile_hint(bt, "dot_pad_only_k")
        acc = tl.dot(a, tl.trans(bt), acc, allow_tf32=False)
    offset = rows[:, None] * N + cols[None, :]
    mask = (rows < M)[:, None] & (cols < N)[None, :]
    if SPLITS == 1:
        tl.store(C + offset, acc.to(C.dtype.element_ty), mask)
    else:
        tl.store(C + split * M * N + offset, acc, mask)


@libentry()
@triton.jit
def _mm_nt_merge(P, C, MN: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ss = tl.arange(0, SPLITS)
    partial = tl.load(P + ss[:, None] * MN + idx[None, :], idx[None, :] < MN, 0)
    out = tl.sum(partial, axis=0)
    tl.store(C + idx, out.to(C.dtype.element_ty), idx < MN)


@libentry()
@triton.jit
def _mm_rectangular_kernel(
    A,
    B,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    for pid in range(
        tl.program_id(0), tl.cdiv(M, BLOCK_M) * tl.cdiv(N, BLOCK_N), tl.num_programs(0)
    ):
        rows = pid // tl.cdiv(N, BLOCK_N) * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = pid % tl.cdiv(N, BLOCK_N) * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for start in tl.range(tl.cdiv(K, BLOCK_K)):
            kk = start * BLOCK_K + rk
            a = tl.load(
                A + rows[:, None] * K + kk[None, :],
                mask=(rows < M)[:, None] & (kk < K)[None, :],
                other=0.0,
            )
            b = tl.load(
                B + kk[:, None] * N + cols[None, :],
                mask=(kk < K)[:, None] & (cols < N)[None, :],
                other=0.0,
            )
            al.compile_hint(a, "dot_pad_only_k")
            al.compile_hint(b, "dot_pad_only_k")
            acc = tl.dot(a, b, acc, allow_tf32=False)
        tl.store(
            C + rows[:, None] * N + cols[None, :],
            acc.to(C.dtype.element_ty),
            mask=(rows < M)[:, None] & (cols < N)[None, :],
        )


@triton.jit
def _mm_pack_narrow4_split_kernel(B, P, K: tl.constexpr, BK: tl.constexpr):
    for pid in range(tl.program_id(0), tl.cdiv(K, BK), tl.num_programs(0)):
        base = pid * BK
        idx = tl.arange(0, BK * 4)
        b = tl.load(B + base * 4 + idx).reshape((BK, 2, 2))
        b02, b13 = tl.split(b)
        b0, b2 = tl.split(b02)
        b1, b3 = tl.split(b13)
        k = base + tl.arange(0, BK)
        tl.store(P + k, b0)
        tl.store(P + K + k, b1)
        tl.store(P + 2 * K + k, b2)
        tl.store(P + 3 * K + k, b3)


@triton.jit
def _mm_pack_narrow_b_kernel(
    B, P, N: tl.constexpr, K: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr
):
    for pid in range(tl.program_id(0), tl.cdiv(K, BK), tl.num_programs(0)):
        k = pid * BK + tl.arange(0, BK)
        n = tl.arange(0, BN)
        b = tl.load(
            B + k[:, None] * N + n[None, :],
            (k < K)[:, None] & (n < N)[None, :],
            other=0,
        )
        tl.store(
            P + n[:, None] * K + k[None, :],
            tl.trans(b),
            (n < N)[:, None] & (k < K)[None, :],
        )


@triton.jit
def _mm_pack_narrow4_b_kernel(
    B, P, N: tl.constexpr, K: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr
):
    k = tl.program_id(0) * BK + tl.arange(0, BK)
    n = tl.arange(0, BN)
    b = tl.load(
        B + k[:, None] * N + n[None, :], (k < K)[:, None] & (n < N)[None, :], other=0
    )
    # P is padded to 16 columns so the subsequent Cube load stays aligned.
    tl.store(P + n[:, None] * K + k[None, :], tl.trans(b), (k < K)[None, :])


@triton.jit
def _mm_packed_narrow_kernel(
    A,
    P,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    for pid in range(tl.program_id(0), tl.cdiv(M, BM), tl.num_programs(0)):
        rows = pid * BM + tl.arange(0, BM)
        cols = tl.arange(0, 16)
        rk = tl.arange(0, BK)
        acc = tl.zeros((BM, 16), tl.float32)
        for s in tl.range(tl.cdiv(K, BK)):
            k = s * BK + rk
            a = tl.load(
                A + rows[:, None] * K + k[None, :],
                (rows < M)[:, None] & (k < K)[None, :],
                other=0,
            )
            bt = tl.load(
                P + cols[:, None] * K + k[None, :],
                (cols < N)[:, None] & (k < K)[None, :],
                other=0,
            )
            al.compile_hint(a, "dot_pad_only_k")
            al.compile_hint(bt, "dot_pad_only_k")
            acc = tl.dot(a, tl.trans(bt), acc, allow_tf32=False)
        tl.store(
            C + rows[:, None] * N + cols[None, :],
            acc.to(C.dtype.element_ty),
            (rows < M)[:, None] & (cols < N)[None, :],
        )


@triton.jit
def _mm_packed_narrow4_kernel(
    A,
    P,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, 16)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, 16), tl.float32)
    for s in tl.range(tl.cdiv(K, BK)):
        k = s * BK + rk
        a = tl.load(
            A + rows[:, None] * K + k[None, :],
            (rows < M)[:, None] & (k < K)[None, :],
            other=0,
        )
        bt = tl.load(
            P + cols[:, None] * K + k[None, :],
            (cols < N)[:, None] & (k < K)[None, :],
            other=0,
        )
        al.compile_hint(a, "dot_pad_only_k")
        al.compile_hint(bt, "dot_pad_only_k")
        acc = tl.dot(a, tl.trans(bt), acc, allow_tf32=False)
    tl.store(
        C + rows[:, None] * N + cols[None, :],
        acc.to(C.dtype.element_ty),
        (rows < M)[:, None] & (cols < N)[None, :],
    )


@triton.jit
def _mm_materialize_broadcast_kernel(
    X,
    Y,
    R: tl.constexpr,
    C: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    for pid in range(tl.program_id(0), tl.cdiv(R * C, BLOCK), tl.num_programs(0)):
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        val = tl.load(X + (idx // C) * S0 + (idx % C) * S1, idx < R * C, other=0)
        tl.store(Y + idx, val, idx < R * C)


def _mm_materialize_broadcast(x):
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if x.numel() == 0:
        return y
    with torch_device_fn.device(x.device):
        _mm_materialize_broadcast_kernel[_mm_capped_grid(triton.cdiv(x.numel(), 1024))](
            x,
            y,
            x.shape[0],
            x.shape[1],
            x.stride(0),
            x.stride(1),
            1024,
            multibuffer=False,
        )
    return y


@triton.jit
def _mm_pack_panels_kernel(
    B,
    P,
    panel_start,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PANELS: tl.constexpr,
):
    for pid in range(tl.program_id(0), PANELS * (K // BK), tl.num_programs(0)):
        panel = pid // (K // BK)
        block_k = pid % (K // BK)
        k = block_k * BK + tl.arange(0, BK)
        cols = tl.arange(0, BN)
        n = (panel_start + panel) * BN + cols
        input_k = k.to(tl.int64) if K * N > 2**31 else k
        ptr = B + input_k[:, None] * N + n[None, :]
        if N % BN == 0:
            b = tl.load(ptr)
        else:
            b = tl.load(ptr, n[None, :] < N, other=0)
        tl.store(P + panel * K * BN + k[:, None] * BN + cols[None, :], b)


@triton.jit
def _mm_pack_wide_panels_kernel(
    B,
    P,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    panel_start=0,
    PANEL_COUNT: tl.constexpr = None,
):
    panel_count = N // BN if PANEL_COUNT is None else PANEL_COUNT
    first_panel = 0 if PANEL_COUNT is None else panel_start
    for pid in range(tl.program_id(0), panel_count * (K // BK), tl.num_programs(0)):
        panel = pid // (K // BK)
        block_k = pid % (K // BK)
        k = block_k * BK + tl.arange(0, BK)
        n = tl.arange(0, BN)
        b = tl.load(B + k[:, None] * N + (first_panel + panel) * BN + n[None, :])
        tl.store(P + panel * K * BN + k[:, None] * BN + n[None, :], b)


@triton.jit
def _mm_panel_cube_kernel(
    A,
    P,
    C,
    panel_start,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PANELS: tl.constexpr,
):
    for pid in range(tl.program_id(0), tl.cdiv(M, BM) * PANELS, tl.num_programs(0)):
        panel = pid % PANELS
        rows = (pid // PANELS) * BM + tl.arange(0, BM)
        cols = tl.arange(0, BN)
        rk = tl.arange(0, BK)
        input_rows = rows.to(tl.int64) if M * K > 2**31 else rows
        acc = tl.zeros((BM, BN), tl.float32)
        for step in range(K // BK):
            k = step * BK + rk
            a = tl.load(
                A + input_rows[:, None] * K + k[None, :], rows[:, None] < M, other=0
            )
            b = tl.load(P + panel * K * BN + k[:, None] * BN + cols[None, :])
            al.compile_hint(a, "dot_pad_only_k")
            al.compile_hint(b, "dot_pad_only_k")
            acc = tl.dot(a, b, acc, allow_tf32=False)
        output_cols = (panel_start + panel) * BN + cols
        output_rows = rows.to(tl.int64) if M * N > 2**31 else rows
        ptr = C + output_rows[:, None] * N + output_cols[None, :]
        if N % BN == 0:
            tl.store(ptr, acc.to(C.dtype.element_ty), rows[:, None] < M)
        else:
            tl.store(
                ptr,
                acc.to(C.dtype.element_ty),
                (rows[:, None] < M) & (output_cols[None, :] < N),
            )


_PANEL_PACK_BUDGET = 64 * 1024**2


def _mm_packed_panels(a, b, block_m, block_k):
    m, k = a.shape
    n = b.shape[1]
    block_n = 256
    total_panels = triton.cdiv(n, block_n)
    panels_per_chunk = min(
        total_panels, _PANEL_PACK_BUDGET // (k * block_n * b.element_size())
    )
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)
    packed_b = torch.empty(
        (panels_per_chunk, k, block_n), device=b.device, dtype=b.dtype
    )
    with torch_device_fn.device(a.device), _blockified():
        # Both kernels use the current stream, so each chunk can reuse the buffer.
        for start in range(0, total_panels, panels_per_chunk):
            panels = min(panels_per_chunk, total_panels - start)
            _mm_pack_panels_kernel[_mm_capped_grid(panels * (k // 64))](
                b,
                packed_b,
                start,
                n,
                k,
                block_n,
                64,
                panels,
                multibuffer=False,
            )
            _mm_panel_cube_kernel[_mm_capped_grid(triton.cdiv(m, block_m) * panels)](
                a,
                packed_b,
                c,
                start,
                m,
                n,
                k,
                block_m,
                block_n,
                block_k,
                panels,
                multibuffer=True,
                unit_flag=True,
                sync_solver=False,
            )
    return c


@triton.jit
def _mm_persistent_smallk_kernel(
    A,
    B,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    for step in range(4):
        pid = tl.program_id(0) + step * 16
        rows = pid // tl.cdiv(N, BLOCK_N) * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = pid % tl.cdiv(N, BLOCK_N) * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for start in tl.range(tl.cdiv(K, BLOCK_K)):
            kk = start * BLOCK_K + rk
            a = tl.load(
                A + rows[:, None] * K + kk[None, :],
                mask=(rows < M)[:, None] & (kk < K)[None, :],
                other=0.0,
            )
            b = tl.load(
                B + kk[:, None] * N + cols[None, :],
                mask=(kk < K)[:, None] & (cols < N)[None, :],
                other=0.0,
            )
            al.compile_hint(a, "dot_pad_only_k")
            al.compile_hint(b, "dot_pad_only_k")
            acc = tl.dot(a, b, acc, allow_tf32=False)
        tl.store(
            C + rows[:, None] * N + cols[None, :],
            acc.to(C.dtype.element_ty),
            mask=(rows < M)[:, None] & (cols < N)[None, :],
        )


def get_higher_dtype(a, b):
    if a is b:
        return a

    assert a in _ordered_datatypes
    assert b in _ordered_datatypes

    for d in _ordered_datatypes:
        if a is d:
            return b
        if b is d:
            return a


def _mm_nn_rectangular_tile(m, n, k):
    # Avoid oversized autotuning tiles for narrow outputs and incomplete M tiles.
    # These ranges retain enough output tiles with a 128x256 Cube tile.
    if k % 128 != 0 or (k == 128 and m % 128 == 0):
        return None
    if 1 <= m <= 16 and n == 64 and 2048 <= k <= 4096:
        return 16, 64, 256
    # Smaller-N workloads already have efficient tuned tiles. Only their
    # unaligned-N, long-K family needs an explicit 128-column tile.
    if 64 <= m <= 128 and 2048 <= n <= 4096:
        if n % 128 != 0 and 4096 <= k <= 8192:
            return 128, 128, 128
        return None
    if (
        (64 <= m <= 512 and 2048 <= n <= 12288 and n % 64 == 0 and 128 <= k <= 8192)
        or (
            1024 <= m <= 4096
            and 128 <= n <= 512
            and 4096 <= k <= 8192
            and (n >= 512 or m >= 2048)
        )
        or (1024 <= m <= 4096 and 1024 <= n <= 4096 and k == 128)
    ):
        return 128, 256, min(256, k)
    return None


@lru_cache(maxsize=None)
def _mm_cube_cores(device):
    return getattr(torch_device_fn.get_device_properties(device), "cube_core_num", 0)


def _mm_nt_splits(m, n, k, bm, bn, bk, device):
    output_tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    k_tiles = triton.cdiv(k, bk)
    cores = _mm_cube_cores(device)
    if cores and output_tiles >= cores and k_tiles <= 16:
        # A full output wave and short K do not need a separate reduction.
        return 1
    if cores and output_tiles * 8 <= cores and k_tiles >= 32:
        # Give long reductions more workers when the output grid is tiny.
        return 8
    return 4


def _mm_nt_plan(a, b):
    m, k = a.shape
    n = b.shape[1]
    if (
        not m
        or not n
        or a.dtype != b.dtype
        or a.dtype not in (torch.float16, torch.bfloat16)
        or b.is_contiguous()
        or b.stride() != (1, k)
    ):
        return None
    if m <= 128 and 64 <= n <= 1024 and k >= 1024:
        bm, bn, bk = (16 if m <= 16 else 32), 64, 128
        return bm, bn, bk, _mm_nt_splits(m, n, k, bm, bn, bk, a.device)
    if k >= 128 and k % 128 == 0:
        bm = 16 if m <= 16 else (32 if m <= 32 else 128)
        bn = 16 if n <= 16 else (64 if n <= 64 else 256)
        return bm, bn, (256 if k % 256 == 0 else 128), 1
    return None


def _launch_mm_nt(a, b, out, plan):
    m, k = a.shape
    n = b.shape[1]
    bm, bn, bk, splits = plan
    grid = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    if out is None:
        out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    partial = out
    if splits > 1:
        partial = torch.empty((splits, m, n), device=a.device, dtype=torch.float32)
    with torch_device_fn.device(a.device), _blockified():
        _mm_nt_kernel[(grid, splits)](
            a,
            b,
            partial,
            m,
            n,
            k,
            bm,
            bn,
            bk,
            splits,
            multibuffer=True,
            unit_flag=True,
            sync_solver=False,
        )
        if splits > 1:
            _mm_nt_merge[(triton.cdiv(m * n, 256),)](partial, out, m * n, splits, 256)
    return out


def _try_mm_nt(a, b, out=None):
    plan = _mm_nt_plan(a, b)
    if plan is None:
        return None
    if out is not None and not out.is_contiguous():
        return None
    m, k = a.shape
    n = b.shape[1]
    bm, bn, _, splits = plan
    # The NT kernel needs one program per tile and split. Use the capped
    # fallback for larger grids or inputs that need wide offsets.
    if (
        max(m * k, k * n, m * n) > 2**31
        or triton.cdiv(m, bm) * triton.cdiv(n, bn) * splits > _MAX_CORE_DIM
        or (splits > 1 and triton.cdiv(m * n, 256) > _MAX_CORE_DIM)
    ):
        return None
    if not a.is_contiguous():
        a = a.contiguous()
    return _launch_mm_nt(a, b, out, plan)


def mm(a, b):
    logger.debug("GEMS_ASCEND MM")
    device = a.device
    assert a.ndim == b.ndim == 2 and a.shape[1] == b.shape[0], "incompatible dimensions"
    if a.shape[0] == 0 or b.shape[1] == 0:
        return torch.empty(
            (a.shape[0], b.shape[1]),
            device=device,
            dtype=get_higher_dtype(a.dtype, b.dtype),
        )
    if a.shape[1] == 0:
        return zeros(
            (a.shape[0], b.shape[1]),
            device=device,
            dtype=get_higher_dtype(a.dtype, b.dtype),
        )
    # Materialize broadcast operands to avoid a zero-stride Cube lowering failure.
    if a.dtype == b.dtype == torch.bfloat16:
        if 0 in a.stride():
            a = _mm_materialize_broadcast(a)
        if 0 in b.stride():
            b = _mm_materialize_broadcast(b)
    # Materialize irregular operands; dense NT inputs have a direct Cube path.
    if not a.is_contiguous():
        a = a.contiguous()
    M, K = a.shape
    N = b.shape[1]
    result = _try_mm_nt(a, b)
    if result is not None:
        return result
    if not b.is_contiguous():
        b = b.contiguous()
    # Pack the narrow right operand once so Cube reads contiguous K rows.
    if (
        a.dtype == b.dtype
        and a.dtype in (torch.float16, torch.bfloat16)
        and N == 16
        and 2048 <= K <= 4096
        and K % 1024 == 0
        and a.is_contiguous()
        and b.is_contiguous()
    ):
        block_m = 64 if M >= 4096 else 16
        c = torch.empty((M, N), device=device, dtype=a.dtype)
        packed_b = torch.empty((N, K), device=device, dtype=b.dtype)
        with torch_device_fn.device(device), _blockified():
            _mm_pack_narrow_b_kernel[_mm_capped_grid(triton.cdiv(K, 512))](
                b,
                packed_b,
                N,
                K,
                512,
                16,
                multibuffer=False,
            )
            _mm_packed_narrow_kernel[_mm_capped_grid(triton.cdiv(M, block_m))](
                a,
                packed_b,
                c,
                M,
                N,
                K,
                block_m,
                1024,
                multibuffer=True,
                unit_flag=True,
                sync_solver=False,
            )
        return c
    # Deinterleave four BF16 columns into contiguous K vectors for Cube.
    if (
        a.dtype == b.dtype
        and a.dtype in (torch.float16, torch.bfloat16)
        and N == 4
        and 8192 < K <= 16384
        and K % 512 == 0
        and a.is_contiguous()
        and b.is_contiguous()
    ):
        c = torch.empty((M, N), device=device, dtype=a.dtype)
        packed_b = torch.empty((4, K), device=device, dtype=b.dtype)
        with torch_device_fn.device(device), _blockified():
            _mm_pack_narrow4_split_kernel[_mm_capped_grid(K // 512)](
                b,
                packed_b,
                K,
                512,
                multibuffer=False,
            )
            _mm_packed_narrow_kernel[_mm_capped_grid(triton.cdiv(M, 16))](
                a,
                packed_b,
                c,
                M,
                N,
                K,
                16,
                512,
                multibuffer=True,
                unit_flag=True,
                sync_solver=False,
            )
        return c
    # For the very wide BF16 layout, pack B into contiguous N panels so that
    # Cube reads short contiguous rows instead of the original K-strided rows.
    if (
        a.dtype == b.dtype
        and a.dtype in (torch.float16, torch.bfloat16)
        and N >= 131072
        and N % 256 == 0
        and 1024 < K <= 2048
        and K % 128 == 0
        and 0 < M <= 128
        and a.is_contiguous()
        and b.is_contiguous()
    ):
        return _mm_packed_panels(a, b, 16 if M <= 16 else 128, 128)

    # Panel families: tall/narrow outputs and wide outputs with a large
    # reduction. K alignment is required by the unmasked panel kernels.
    if (
        a.dtype == b.dtype == torch.bfloat16
        and K % 256 == 0
        and (
            (15360 < M <= 16384 and 2048 < N <= 2304 and 4096 < K <= 8192)
            or (1024 < M <= 2048 and N >= 131072 and 1024 < K <= 2048)
            or (
                1024 < M <= 2048
                and 8192 < N <= 32768
                and N % 256 != 0
                and 2048 < K <= 8192
            )
        )
        and a.is_contiguous()
        and b.is_contiguous()
    ):
        return _mm_packed_panels(a, b, 128, 256)

    # Compatibility exceptions: nearby shapes use the generic path in the
    # established workload. Keep their dispatch until wider ranges are measured.
    # Four M tiles per program keep this 64-tile workload balanced over 16 cores.
    if (
        a.dtype == b.dtype == torch.bfloat16
        and (M, N, K) == (480, 4096, 128)
        and a.is_contiguous()
        and b.is_contiguous()
    ):
        c = torch.empty((M, N), device=device, dtype=a.dtype)
        with torch_device_fn.device(device), _blockified():
            _mm_persistent_smallk_kernel[(16,)](
                a,
                b,
                c,
                M,
                N,
                K,
                128,
                256,
                128,
                multibuffer=True,
                unit_flag=True,
                sync_solver=False,
            )
        return c
    # Wider N tiles reduce program count and K-loop overhead on these layouts.
    if (
        a.dtype == b.dtype == torch.bfloat16
        and a.is_contiguous()
        and b.is_contiguous()
        and (
            (6144 < N <= 7168 and K == 256 and M > 128)
            or (M, N, K)
            in (
                (200, 7168, 2304),
                (13422, 256, 2048),
                (480, 4608, 7168),
            )
        )
    ):
        c = torch.empty((M, N), device=device, dtype=a.dtype)
        with torch_device_fn.device(device), _blockified():
            _mm_rectangular_kernel[
                _mm_capped_grid(triton.cdiv(M, 128) * triton.cdiv(N, 256))
            ](
                a,
                b,
                c,
                M,
                N,
                K,
                128,
                256,
                min(256, K),
                multibuffer=True,
                unit_flag=True,
                sync_solver=False,
            )
        return c
    # Explicit tiles for narrow outputs and the remaining slow rectangular layouts.
    if (
        a.dtype == b.dtype == torch.bfloat16
        and a.is_contiguous()
        and b.is_contiguous()
        and (M, N, K)
        in (
            (1, 64, 4096),
            (6, 64, 4096),
            (16, 64, 2048),
            (4434, 2048, 1024),
            (1352, 3072, 2048),
            (80, 12288, 2048),
            (368, 3072, 2048),
        )
    ):
        bm = 16 if M <= 16 else 128
        bn = 64 if N == 64 else 256
        c = torch.empty((M, N), device=device, dtype=a.dtype)
        with torch_device_fn.device(device), _blockified():
            _mm_rectangular_kernel[
                _mm_capped_grid(triton.cdiv(M, bm) * triton.cdiv(N, bn))
            ](
                a,
                b,
                c,
                M,
                N,
                K,
                bm,
                bn,
                256,
                multibuffer=True,
                unit_flag=True,
                sync_solver=False,
            )
        return c
    # allocates output
    c_dtype = get_higher_dtype(a.dtype, b.dtype)
    c = torch.empty((M, N), device=device, dtype=c_dtype)
    dot_out_dtype = tl.float32

    # Keep tiny reductions off the autotuned Cube path. Some Ascend
    # toolchains select an invalid tile for these partial shapes.
    if M <= 16 and N <= 16 and K < 128:
        if not a.is_contiguous():
            a = a.contiguous()
        if not b.is_contiguous():
            b = b.contiguous()
        # Empty reductions still need a nonzero block for tl.arange.
        block_k = min(128, triton.next_power_of_2(max(K, 1)))
        with torch_device_fn.device(device), _blockified():
            _mm_rectangular_kernel[(1,)](
                a,
                b,
                c,
                M,
                N,
                K,
                16,
                16,
                block_k,
                multibuffer=True,
                unit_flag=True,
                sync_solver=False,
            )
        return c

    # Keep all short reductions off the autotuned Cube path. Some Ascend
    # toolchains select an invalid tile for partial K tiles.
    if K < 128:
        block_m = 16 if M <= 16 else 128
        block_n = 32 if N <= 32 else (128 if N <= 128 else 256)
        with torch_device_fn.device(device), _blockified():
            _mm_rectangular_kernel[
                _mm_capped_grid(triton.cdiv(M, block_m) * triton.cdiv(N, block_n))
            ](
                a,
                b,
                c,
                M,
                N,
                K,
                block_m,
                block_n,
                triton.next_power_of_2(max(K, 1)),
                multibuffer=True,
                unit_flag=True,
                sync_solver=False,
            )
        return c

    if (
        a.dtype == b.dtype
        and a.dtype in (torch.float16, torch.bfloat16)
        and a.is_contiguous()
        and b.is_contiguous()
        and K >= 128
    ):
        if N == 1:
            with torch_device_fn.device(device):
                _mm_narrow_n_kernel[_mm_capped_grid(triton.cdiv(M, 4))](
                    a,
                    b,
                    c,
                    M,
                    N,
                    K,
                    BLOCK_OUT=4,
                    BLOCK_K=min(2048, triton.next_power_of_2(K)),
                )
            return c
        tile = _mm_nn_rectangular_tile(M, N, K) if a.dtype == torch.bfloat16 else None
        if tile is not None:
            block_m, block_n, block_k = tile
            with torch_device_fn.device(device), _blockified():
                _mm_rectangular_kernel[
                    (triton.cdiv(M, block_m) * triton.cdiv(N, block_n),)
                ](
                    a,
                    b,
                    c,
                    M,
                    N,
                    K,
                    block_m,
                    block_n,
                    block_k,
                    multibuffer=True,
                    unit_flag=True,
                    sync_solver=False,
                )
            return c
        if M <= 32 and N >= 16384:
            block_m = 16 if M <= 16 else 32
            block_n = 256
            with torch_device_fn.device(device), _blockified():
                _mm_rectangular_kernel[
                    _mm_capped_grid(triton.cdiv(M, block_m) * triton.cdiv(N, block_n))
                ](
                    a,
                    b,
                    c,
                    M,
                    N,
                    K,
                    BLOCK_M=block_m,
                    BLOCK_N=block_n,
                    BLOCK_K=256,
                    multibuffer=True,
                    unit_flag=True,
                    sync_solver=False,
                )
            return c

    # launch kernel
    grid = lambda META: _mm_grid(M, N, META)
    with torch_device_fn.device(a.device), _blockified():
        mm_kernel[grid](
            a,
            b,
            c,
            M,
            N,
            K,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c.stride(0),
            c.stride(1),
            dot_out_dtype=dot_out_dtype,
            GROUP_M=1,
            multibuffer=True,
            unit_flag=True,
            sync_solver=False,
        )
    return c


def mm_out(a, b, *, out):
    logger.debug("GEMS_ASCEND MM_OUT")
    assert a.ndim == b.ndim == 2 and a.shape[1] == b.shape[0], "incompatible dimensions"
    if out.device != a.device or b.device != a.device:
        raise RuntimeError("all tensors must be on the same device")
    if out.dtype != get_higher_dtype(a.dtype, b.dtype):
        raise RuntimeError("out dtype must match the result dtype")
    # Save aliased operands before resizing or writing the destination.
    if torch._C._is_alias_of(out, a):
        a = copy_tensor(a, a)
    if torch._C._is_alias_of(out, b):
        b = copy_tensor(b, b)
    if out.shape != (a.shape[0], b.shape[1]):
        out.resize_(a.shape[0], b.shape[1])
    if out.numel() == 0:
        return out
    if a.shape[1] == 0:
        return zero_(out)
    result = _try_mm_nt(a, b, out)
    if result is not None:
        return result
    if not a.is_contiguous():
        a = a.contiguous()
    if not b.is_contiguous():
        b = b.contiguous()
    M, K = a.shape
    _, N = b.shape
    dot_out_dtype = tl.float32
    grid = lambda META: _mm_grid(M, N, META)
    with torch_device_fn.device(a.device), _blockified():
        mm_kernel[grid](
            a,
            b,
            out,
            M,
            N,
            K,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            out.stride(0),
            out.stride(1),
            dot_out_dtype=dot_out_dtype,
            GROUP_M=8,
        )
    return out
