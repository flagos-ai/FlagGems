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
from pathlib import Path

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend import heuristics_config_utils as _hcu
from flag_gems.utils import libentry, libtuner
from flag_gems.utils.gemm_contract import matrix_contract
from flag_gems.utils.libentry import LibTuner

from .bmm import (
    _blockified,
    _launch_tiled_gemm,
    _make_tiled_gemm_tuner,
    _prune_direct_nt_configs,
    _select_direct_nt_tile,
    cube_tile_fits_910b,
    gemm_default_config,
    is_ascend_910b,
    is_ascend_910c,
    prune_cube_tiles_910b,
    vector_tile_fits_910b,
)
from .copy import copy as copy_tensor

logger = logging.getLogger(__name__)
EXPAND_CONFIG_FILENAME = str(
    Path(__file__).resolve().parent.parent / "mm_ascend_expand.yaml"
)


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
        compact = [
            config
            for config in configs
            if config.kwargs["BLOCK_M"] <= 128
            and config.kwargs["BLOCK_N"] <= 128
            and config.kwargs["BLOCK_K"] <= 256
        ]
        configs = compact or configs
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


class _MMFlagTuneTuner(LibTuner.get("flagtune")):
    def __init__(self, *args, **kwargs):
        kwargs["prune_configs_by"] = {"early_config_prune": self._prune_candidates}
        super().__init__(*args, **kwargs)

    def _prune_candidates(self, configs, named_args, **kwargs):
        args = {**named_args, **kwargs}
        if is_ascend_910b():
            # The kernel iterates over logical tiles with a capped launch grid.
            valid = prune_cube_tiles_910b(
                (c for c in configs if c.kwargs.get("SPLIT_K", 1) == 1),
                args["A"].dtype,
                ("BLOCK_M", "BLOCK_N", "BLOCK_K"),
            )
            if self._flagtune_mode is runtime.TuningMode.DEFAULT:
                return _prune_mm_configs(valid, named_args, **kwargs)
            return valid
        if self._flagtune_mode is runtime.TuningMode.DEFAULT:
            return _prune_mm_configs(configs, named_args, **kwargs)

        m, n = args["M"], args["N"]
        is_910c = is_ascend_910c()
        valid = []
        for config in configs:
            bm = config.kwargs["BLOCK_M"]
            bn = config.kwargs["BLOCK_N"]
            # The public kernel writes directly to the output. Split-K needs
            # a separately initialized accumulator before it can be enabled.
            if config.kwargs.get("SPLIT_K", 1) != 1:
                continue
            if triton.cdiv(m, bm) * triton.cdiv(n, bn) > 65535:
                continue
            # A single Cube tile holds a full FP32 accumulator. On 910C
            # its 128 KiB C buffer can hold at most 32768 FP32 values.
            if is_910c and bm * bn > 32768:
                continue
            valid.append(config)
        return valid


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
    use_cuda_graph=True,
    policy=_MMFlagTuneTuner,
    flagtune_op_name="mm",
    flagtune_expand_op_name="mm_ascend",
    flagtune_op_id="flaggems/mm",
    flagtune_variant="ascend_gemm",
    flagtune_yaml_path=EXPAND_CONFIG_FILENAME,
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


def _launch_mm_gemm(a, b, out, *, group_m, **launch_options):
    m, k = a.shape
    n = b.shape[1]
    grid = lambda meta: _mm_grid(m, n, meta)
    with torch_device_fn.device(a.device), _blockified():
        mm_kernel[grid](
            a,
            b,
            out,
            m,
            n,
            k,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            out.stride(0),
            out.stride(1),
            dot_out_dtype=tl.float32,
            GROUP_M=group_m,
            **launch_options,
        )
    return out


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
    Out=None,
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
        output = C if Out is None else Out
        tl.store(output + offset, acc.to(output.dtype.element_ty), mask)
    else:
        tl.store(C + split * M * N + offset, acc, mask)


@libentry()
@triton.jit
def _mm_nt_merge(P, C, MN: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    for pid in range(tl.program_id(0), tl.cdiv(MN, BLOCK), tl.num_programs(0)):
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        ss = tl.arange(0, SPLITS)
        partial = tl.load(P + ss[:, None] * MN + idx[None, :], idx[None, :] < MN, 0)
        out = tl.sum(partial, axis=0)
        tl.store(C + idx, out.to(C.dtype.element_ty), idx < MN)


def _finish_mm_nt_split(partial, out, m, n, splits):
    _mm_nt_merge[_mm_capped_grid(triton.cdiv(m * n, 256))](
        partial, out, m * n, splits, 256
    )


def _prune_mm_nt_split(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    m, n, k = (args[key] for key in ("M", "N", "K"))
    valid = []
    for config in configs:
        bm, bn, bk, splits = (
            config.kwargs[key] for key in ("BLOCK_M", "BLOCK_N", "BLOCK_K", "SPLITS")
        )
        if bm > max(16, triton.next_power_of_2(m)):
            continue
        if bn > max(64, triton.next_power_of_2(n)):
            continue
        if triton.cdiv(m, bm) * triton.cdiv(n, bn) * splits > _MAX_CORE_DIM:
            continue
        if splits == 8 and (k % (bk * splits) or bn > 64 or bm > 32):
            continue
        if k % 128 and (bn > 64 or bk > 128 or bm > 32):
            continue
        valid.append(config)
    if is_ascend_910b():
        return prune_cube_tiles_910b(
            valid, args["A"].dtype, ("BLOCK_M", "BLOCK_N", "BLOCK_K")
        )
    return valid


def _bench_mm_nt_split_merge(args, *, exception):
    if exception is None and args["SPLITS"] > 1:
        _finish_mm_nt_split(
            args["C"], args["Out"], args["M"], args["N"], args["SPLITS"]
        )


mm_nt_split_tuned = libentry()(
    libtuner(
        configs=[
            triton.Config(
                dict(BLOCK_M=bm, BLOCK_N=64, BLOCK_K=128, SPLITS=4),
                num_warps=32,
                num_stages=2,
            )
            for bm in (16, 32)
        ],
        key=["M", "N", "K"],
        prune_configs_by={"early_config_prune": _prune_mm_nt_split},
        post_hook=_bench_mm_nt_split_merge,
        use_cuda_graph=True,
        rep=20,
        policy="flagtune",
        flagtune_op_name="mm",
        flagtune_op_id="flaggems/mm",
        flagtune_variant="nt_split",
        flagtune_expand_op_name="nt_split_ascend",
        flagtune_yaml_path=EXPAND_CONFIG_FILENAME,
        flagtune_dtype_resolver=lambda args: tuple(
            args[name].dtype for name in ("A", "B", "Out")
        ),
        disable_aabs=True,
    )(_mm_nt_kernel.jit_function)
)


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
    rhs_stride_k: tl.constexpr = 0,
    rhs_stride_n: tl.constexpr = 0,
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


def _prune_mm_rectangular(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    m, n = args["M"], args["N"]
    if m <= 16 and n <= 64:
        # A larger tile only increases padding for a single small output tile.
        configs = [
            cfg
            for cfg in configs
            if cfg.kwargs["BLOCK_M"] <= 16 and cfg.kwargs["BLOCK_N"] <= 64
        ]
    if is_ascend_910b():
        return prune_cube_tiles_910b(
            configs, args["A"].dtype, ("BLOCK_M", "BLOCK_N", "BLOCK_K")
        )
    return [
        cfg
        for cfg in configs
        if triton.cdiv(m, cfg.kwargs["BLOCK_M"]) * triton.cdiv(n, cfg.kwargs["BLOCK_N"])
        <= 65535
    ]


def _prune_mm_packed_narrow(configs, named_args, **kwargs):
    if is_ascend_910b():
        args = {**named_args, **kwargs}
        return [
            cfg
            for cfg in configs
            if cube_tile_fits_910b(
                cfg.kwargs["BM"],
                16,
                cfg.kwargs["BK"],
                args["A"].dtype.itemsize,
                cfg.num_stages,
            )
        ]
    m = named_args["M"]
    return [cfg for cfg in configs if triton.cdiv(m, cfg.kwargs["BM"]) <= 65535]


def _prune_mm_narrow_gemv(configs, named_args, **kwargs):
    if is_ascend_910b():
        args = {**named_args, **kwargs}
        return [
            cfg
            for cfg in configs
            if vector_tile_fits_910b(
                cfg.kwargs["BLOCK_OUT"],
                cfg.kwargs["BLOCK_K"],
                args["A"].dtype.itemsize,
                cfg.num_stages,
            )
        ]
    m = named_args["M"]
    return [cfg for cfg in configs if triton.cdiv(m, cfg.kwargs["BLOCK_OUT"]) <= 65535]


def prune_panel_gemm(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    m, n, k, bn = (args[key] for key in ("M", "N", "K", "BN"))
    panels = args.get("PANELS", triton.cdiv(n, bn))
    is_910b = is_ascend_910b()
    return [
        cfg
        for cfg in configs
        if (m > 16 or cfg.kwargs["BM"] <= 16)
        and k % cfg.kwargs["BK"] == 0
        and (
            cube_tile_fits_910b(
                cfg.kwargs["BM"],
                bn,
                cfg.kwargs["BK"],
                args["A"].dtype.itemsize,
                cfg.num_stages,
            )
            if is_910b
            else triton.cdiv(m, cfg.kwargs["BM"]) * panels <= _MAX_CORE_DIM
        )
    ]


def launch_panel_gemm(kernel, tuner, operands, shape, bm, bk, *, panel_count=None):
    # BN is part of the packed layout and must agree with the pack kernel.
    m, n, _ = shape
    bn = 256
    panels = triton.cdiv(n, bn) if panel_count is None else panel_count
    options = dict(multibuffer=True, unit_flag=True, sync_solver=False)
    if panel_count is not None:
        options["PANELS"] = panel_count
    if triton.cdiv(m, bm) * panels <= _MAX_CORE_DIM:

        def panel_grid(meta):
            return _mm_capped_grid(triton.cdiv(m, meta["BM"]) * panels)

        # The panel search uses M tiles of at least 16 rows.
        grid = _mm_capped_grid(panels) if m <= 16 else panel_grid
        tuner[grid](
            *operands,
            *shape,
            BN=bn,
            default_config=gemm_default_config(BM=bm, BK=bk),
            **options,
        )
    else:
        grid = _mm_capped_grid(triton.cdiv(m, bm) * panels)
        kernel[grid](*operands, *shape, bm, bn, bk, **options)


def _make_mm_fixed_tuner(kernel, variant, key, presets, prune, space):
    return libentry()(
        libtuner(
            configs=[
                triton.Config(preset, num_warps=32, num_stages=2) for preset in presets
            ],
            key=key,
            prune_configs_by={"early_config_prune": prune},
            use_cuda_graph=True,
            policy="flagtune",
            flagtune_op_name="mm",
            flagtune_op_id="flaggems/mm",
            flagtune_variant=variant,
            flagtune_expand_op_name=f"{space}_ascend",
            flagtune_yaml_path=EXPAND_CONFIG_FILENAME,
            disable_aabs=True,
        )(kernel)
    )


mm_rectangular_kernel = _make_mm_fixed_tuner(
    _mm_rectangular_kernel.fn,
    "rectangular",
    ["M", "N", "K"],
    [
        dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk)
        for bm, bn, bk in (
            (16, 64, 256),
            (16, 256, 256),
            (32, 256, 256),
            (128, 128, 128),
            (128, 256, 128),
            (128, 256, 256),
        )
    ],
    _prune_mm_rectangular,
    "mm_rectangular",
)
mm_narrow_gemv_kernel = _make_mm_fixed_tuner(
    _mm_narrow_n_kernel.fn,
    "narrow_gemv",
    ["M", "K"],
    [dict(BLOCK_OUT=4, BLOCK_K=bk) for bk in (128, 256, 512, 1024, 2048)],
    _prune_mm_narrow_gemv,
    "mm_narrow_gemv",
)
_PACKED_NARROW_KEY = ["M", "N", "K", "rhs_stride_k", "rhs_stride_n"]
mm_packed_narrow_kernel = _make_mm_fixed_tuner(
    _mm_packed_narrow_kernel,
    "packed_narrow",
    _PACKED_NARROW_KEY,
    [dict(BM=bm, BK=bk) for bm, bk in ((16, 512), (16, 1024), (64, 1024))],
    _prune_mm_packed_narrow,
    "mm_packed_narrow",
)
mm_packed_narrow_nt_kernel = _make_mm_fixed_tuner(
    _mm_packed_narrow_kernel,
    "packed_narrow_nt",
    _PACKED_NARROW_KEY,
    [dict(BM=bm, BK=bk) for bm, bk in ((16, 512), (16, 1024), (64, 1024))],
    _prune_mm_packed_narrow,
    "mm_packed_narrow",
)
mm_direct_nt_kernel = _make_tiled_gemm_tuner(
    "mm", "direct_nt_tiled", _prune_direct_nt_configs, yaml_path=EXPAND_CONFIG_FILENAME
)
mm_wide_panel_kernel = _make_mm_fixed_tuner(
    _mm_panel_cube_kernel,
    "wide_panels",
    # Tune on the first full chunk and reuse the selected tile for the short tail.
    ["M", "N", "K"],
    [dict(BM=bm, BK=128) for bm in (16, 128)],
    prune_panel_gemm,
    "panel_gemm",
)


def _launch_mm_packed_narrow(
    a, packed, out, bm, bk, *, rhs_strides, tuner=mm_packed_narrow_kernel
):
    m, k = a.shape
    n = out.shape[1]
    options = dict(multibuffer=True, unit_flag=True, sync_solver=False)
    if triton.cdiv(m, bm) <= _MAX_CORE_DIM:
        tuner[lambda meta: _mm_capped_grid(triton.cdiv(m, meta["BM"]))](
            a,
            packed,
            out,
            m,
            n,
            k,
            rhs_stride_k=rhs_strides[0],
            rhs_stride_n=rhs_strides[1],
            default_config=gemm_default_config(BM=bm, BK=bk),
            **options,
        )
    else:
        _mm_packed_narrow_kernel[_mm_capped_grid(triton.cdiv(m, bm))](
            a, packed, out, m, n, k, bm, bk, **options
        )


def _launch_mm_rectangular(a, b, out, bm, bn, bk):
    m, k = a.shape
    n = b.shape[1]
    options = dict(multibuffer=True, unit_flag=True, sync_solver=False)
    with torch_device_fn.device(a.device), _blockified():
        if triton.cdiv(m, bm) * triton.cdiv(n, bn) <= _MAX_CORE_DIM:

            def grid(meta):
                return _mm_capped_grid(
                    triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"])
                )

            mm_rectangular_kernel[grid](
                a,
                b,
                out,
                m,
                n,
                k,
                default_config=gemm_default_config(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk),
                **options,
            )
        else:
            _mm_rectangular_kernel[
                _mm_capped_grid(triton.cdiv(m, bm) * triton.cdiv(n, bn))
            ](a, b, out, m, n, k, bm, bn, bk, **options)
    return out


def _launch_mm_packed_rhs(a, b, out):
    m, k = a.shape
    n = b.shape[1]
    # Preserve the layout in the tuning key before packing makes it identical.
    rhs_strides = b.stride()
    if not b.is_contiguous():
        b = b.contiguous()
    packed = torch.empty((n, k), device=a.device, dtype=b.dtype)
    with torch_device_fn.device(a.device), _blockified():
        if n == 16:
            _mm_pack_narrow_b_kernel[_mm_capped_grid(triton.cdiv(k, 512))](
                b, packed, n, k, 512, 16, multibuffer=False
            )
            _launch_mm_packed_narrow(
                a, packed, out, 64 if m >= 4096 else 16, 1024, rhs_strides=rhs_strides
            )
        else:
            _mm_pack_narrow4_split_kernel[_mm_capped_grid(k // 512)](
                b, packed, k, 512, multibuffer=False
            )
            _launch_mm_packed_narrow(a, packed, out, 16, 512, rhs_strides=rhs_strides)
    return out


def _launch_mm_panels(a, b, out, *, wide):
    m, _ = a.shape
    bm = 16 if wide and m <= 16 else 128
    bk = 128 if wide else 256
    return _mm_packed_panels(a, b, bm, bk, out=out, wide=wide)


def _mm_packed_panels(a, b, block_m, block_k, *, out=None, wide=False):
    m, k = a.shape
    n = b.shape[1]
    if out is None:
        out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    bn = 256
    total_panels = triton.cdiv(n, bn)
    panels_per_chunk = min(
        total_panels, _PANEL_PACK_BUDGET // (k * bn * b.element_size())
    )
    packed = torch.empty((panels_per_chunk, k, bn), device=b.device, dtype=b.dtype)
    with torch_device_fn.device(a.device), _blockified():
        # Packing and GEMM use the same stream, so chunks can reuse the buffer.
        for start in range(0, total_panels, panels_per_chunk):
            panels = min(panels_per_chunk, total_panels - start)
            _mm_pack_panels_kernel[_mm_capped_grid(panels * (k // 64))](
                b,
                packed,
                start,
                n,
                k,
                bn,
                64,
                panels,
                multibuffer=False,
            )
            if wide:
                launch_panel_gemm(
                    _mm_panel_cube_kernel,
                    mm_wide_panel_kernel,
                    (a, packed, out, start),
                    (m, n, k),
                    block_m,
                    block_k,
                    panel_count=panels,
                )
            else:
                grid = _mm_capped_grid(triton.cdiv(m, block_m) * panels)
                _mm_panel_cube_kernel[grid](
                    a,
                    packed,
                    out,
                    start,
                    m,
                    n,
                    k,
                    block_m,
                    bn,
                    block_k,
                    panels,
                    num_stages=2,
                    num_warps=4,
                    multibuffer=True,
                    unit_flag=True,
                    sync_solver=False,
                )
    return out


def _launch_mm_short_reduction(a, b, out, *, tiny):
    m, k = a.shape
    n = b.shape[1]
    # Empty reductions still need a nonzero block for tl.arange.
    bk = triton.next_power_of_2(max(k, 1))
    if tiny:
        bm, bn = 16, 16
        grid = (1,)
    else:
        bm = 16 if m <= 16 else 128
        bn = 32 if n <= 32 else (128 if n <= 128 else 256)
        grid = _mm_capped_grid(triton.cdiv(m, bm) * triton.cdiv(n, bn))
    with torch_device_fn.device(a.device), _blockified():
        _mm_rectangular_kernel[grid](
            a,
            b,
            out,
            m,
            n,
            k,
            bm,
            bn,
            bk,
            multibuffer=True,
            unit_flag=True,
            sync_solver=False,
        )
    return out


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


def _select_mm_nt_route(a, b):
    m, k = a.shape
    n = b.shape[1]
    if (
        a.dtype != b.dtype
        or a.dtype not in (torch.float16, torch.bfloat16)
        or b.is_contiguous()
        or b.stride() != (1, k)
        or min(m, n) == 0
        or max(m * k, n * k, m * n) >= 2**31
    ):
        return None
    if m <= 128 and 64 <= n <= 1024 and k >= 1024:
        return "nt_split"
    if _select_direct_nt_tile(a, b) is not None:
        return "direct_nt_tiled"
    if k >= 128 and k % 128 == 0:
        return "nt_dense"
    return None


@lru_cache(maxsize=None)
def _mm_cube_cores(device):
    return getattr(torch_device_fn.get_device_properties(device), "cube_core_num", 0)


def _mm_nt_splits(m, n, k, bm, bn, bk, device):
    output_tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    k_tiles = triton.cdiv(k, bk)
    cores = _mm_cube_cores(device)
    if cores and output_tiles >= cores and k_tiles <= 16:
        return 1
    if cores and output_tiles * 8 <= cores and k_tiles >= 32:
        return 8
    return 4


def _try_mm_nt(a, b, out=None, *, route=None):
    if out is not None and not out.is_contiguous():
        return None
    if route is None:
        route = _select_mm_nt_route(a, b)
    if route is None:
        return None

    m, k = a.shape
    n = b.shape[1]
    if route == "direct_nt_tiled":
        a = a.contiguous()
        if out is None:
            out = torch.empty((m, n), device=a.device, dtype=a.dtype)
        return _launch_tiled_gemm(
            a, b, out, _select_direct_nt_tile(a, b), tuner=mm_direct_nt_kernel
        )

    if route == "nt_split":
        bm, bn, bk = (16 if m <= 16 else 32), 64, 128
        splits = _mm_nt_splits(m, n, k, bm, bn, bk, a.device)
    else:
        bm = 16 if m <= 16 else (32 if m <= 32 else 128)
        bn = 16 if n <= 16 else (64 if n <= 64 else 256)
        bk = 256 if k % 256 == 0 else 128
        splits = 1

    tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    if tiles * splits > _MAX_CORE_DIM or (
        splits > 1 and triton.cdiv(m * n, 256) > _MAX_CORE_DIM
    ):
        return None

    a = a.contiguous()
    if out is None:
        out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    tune = (
        route == "nt_split"
        and a.dtype == torch.bfloat16
        and mm_nt_split_tuned.fn.requested_tuning_mode()
        is not runtime.TuningMode.DEFAULT
    )
    partial = (
        torch.empty((8 if tune else splits, m, n), device=a.device, dtype=torch.float32)
        if tune or splits > 1
        else out
    )
    options = dict(multibuffer=True, unit_flag=True, sync_solver=False)
    with torch_device_fn.device(a.device), _blockified():
        if tune:

            def grid(meta):
                tiles = triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(
                    n, meta["BLOCK_N"]
                )
                return (tiles, meta["SPLITS"])

            _, selected = mm_nt_split_tuned[grid](
                a,
                b,
                partial,
                m,
                n,
                k,
                Out=out,
                default_config=gemm_default_config(
                    BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, SPLITS=splits
                ),
                **options,
            )
            splits = selected["SPLITS"]
        else:
            _mm_nt_kernel[(tiles, splits)](
                a, b, partial, m, n, k, bm, bn, bk, splits, **options
            )
        if splits > 1:
            _finish_mm_nt_split(partial, out, m, n, splits)
    return out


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


def _select_mm_route(a, b):
    """Select the public MM route for the operand shapes and RHS layout."""
    M, K = a.shape
    N = b.shape[1]
    if (
        a.dtype == b.dtype
        and a.dtype in (torch.float16, torch.bfloat16)
        and N == 16
        and 2048 <= K <= 4096
        and K % 1024 == 0
    ):
        return "packed_narrow_nt" if b.T.is_contiguous() else "packed_narrow16"
    if (
        a.dtype == b.dtype
        and a.dtype in (torch.float16, torch.bfloat16)
        and N == 4
        and 8192 < K <= 16384
        and K % 512 == 0
    ):
        return "packed_narrow_nt" if b.T.is_contiguous() else "packed_narrow4"
    nt_route = _select_mm_nt_route(a, b)
    if nt_route is not None:
        return nt_route
    if (
        a.dtype == b.dtype
        and a.dtype in (torch.float16, torch.bfloat16)
        and N >= 131072
        and N % 256 == 0
        and 1024 < K <= 2048
        and K % 128 == 0
        and 0 < M <= 128
    ):
        return "wide_panels"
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
    ):
        return "large_panels"
    if a.dtype == b.dtype == torch.bfloat16 and (M, N, K) == (480, 4096, 128):
        return "persistent_smallk"
    if a.dtype == b.dtype == torch.bfloat16 and (
        (6144 < N <= 7168 and K == 256 and M > 128)
        or (M, N, K)
        in (
            (200, 7168, 2304),
            (13422, 256, 2048),
            (480, 4608, 7168),
        )
    ):
        return "rectangular_bf16"
    if a.dtype == b.dtype == torch.bfloat16 and (M, N, K) in (
        (1, 64, 4096),
        (6, 64, 4096),
        (16, 64, 2048),
        (4434, 2048, 1024),
        (1352, 3072, 2048),
        (80, 12288, 2048),
        (368, 3072, 2048),
    ):
        return "rectangular_fixed"
    if (
        a.dtype == b.dtype == torch.bfloat16
        and b.is_contiguous()
        and _mm_nn_rectangular_tile(M, N, K) is not None
    ):
        return "rectangular_fixed"
    if M <= 16 and N <= 16 and K < 128:
        return "tiny_reduction"
    if K < 128:
        return "short_reduction"
    if a.dtype == b.dtype and a.dtype in (torch.float16, torch.bfloat16) and K >= 128:
        if N == 1:
            return "narrow_gemv"
        if M <= 32 and N >= 16384:
            return "rectangular_wide"
    return "ascend_gemm"


@matrix_contract(2)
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
    # Materialize broadcast operands to avoid a zero-stride Cube lowering failure.
    if a.dtype == b.dtype == torch.bfloat16:
        if 0 in a.stride():
            a = _mm_materialize_broadcast(a)
        if 0 in b.stride():
            b = _mm_materialize_broadcast(b)
    if not a.is_contiguous():
        a = a.contiguous()
    M, K = a.shape
    _, N = b.shape
    route = _select_mm_route(a, b)
    if route in ("nt_split", "nt_dense", "direct_nt_tiled"):
        result = _try_mm_nt(a, b, route=route)
        if result is not None:
            return result
    if route == "packed_narrow_nt":
        # The NT operand is already stored in the format used by the Cube kernel.
        bm = 64 if N == 16 and M >= 4096 else 16
        bk = 1024 if N == 16 else 512
        c = torch.empty((M, N), device=device, dtype=a.dtype)
        with torch_device_fn.device(device), _blockified():
            _launch_mm_packed_narrow(
                a,
                b.T,
                c,
                bm,
                bk,
                rhs_strides=b.stride(),
                tuner=mm_packed_narrow_nt_kernel,
            )
        return c
    if route in ("packed_narrow16", "packed_narrow4"):
        c = torch.empty((M, N), device=device, dtype=get_higher_dtype(a.dtype, b.dtype))
        return _launch_mm_packed_rhs(a, b, c)
    # The remaining kernels require row-major or explicitly packed operands.
    if not b.is_contiguous():
        b = b.contiguous()
    c = torch.empty((M, N), device=device, dtype=get_higher_dtype(a.dtype, b.dtype))
    if route in ("wide_panels", "large_panels"):
        return _launch_mm_panels(a, b, c, wide=route == "wide_panels")
    if route == "persistent_smallk":
        # Four M tiles per program balance this 64-tile workload over 16 cores.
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
    if route == "rectangular_bf16":
        return _launch_mm_rectangular(a, b, c, 128, 256, min(256, K))
    if route == "rectangular_fixed":
        tile = _mm_nn_rectangular_tile(M, N, K)
        if tile is None:
            tile = (16 if M <= 16 else 128, 64 if N == 64 else 256, 256)
        return _launch_mm_rectangular(a, b, c, *tile)
    if route == "rectangular_wide":
        return _launch_mm_rectangular(a, b, c, 16 if M <= 16 else 32, 256, 256)
    # Keep partial K tiles off the autotuned Cube path.
    if route in ("tiny_reduction", "short_reduction"):
        return _launch_mm_short_reduction(a, b, c, tiny=route == "tiny_reduction")
    if route == "narrow_gemv":
        with torch_device_fn.device(device):
            block_k = min(2048, triton.next_power_of_2(K))
            if triton.cdiv(M, 4) <= _MAX_CORE_DIM:
                mm_narrow_gemv_kernel[
                    lambda meta: _mm_capped_grid(triton.cdiv(M, meta["BLOCK_OUT"]))
                ](
                    a,
                    b,
                    c,
                    M,
                    N,
                    K,
                    default_config=gemm_default_config(BLOCK_OUT=4, BLOCK_K=block_k),
                )
            else:
                _mm_narrow_n_kernel[_mm_capped_grid(triton.cdiv(M, 4))](
                    a,
                    b,
                    c,
                    M,
                    N,
                    K,
                    BLOCK_OUT=4,
                    BLOCK_K=block_k,
                )
        return c

    return _launch_mm_gemm(
        a, b, c, group_m=1, multibuffer=True, unit_flag=True, sync_solver=False
    )


@matrix_contract(2, out=True, contiguous_out=True)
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
    result = _try_mm_nt(a, b, out)
    if result is not None:
        return result
    if not a.is_contiguous():
        a = a.contiguous()
    if not b.is_contiguous():
        b = b.contiguous()
    assert a.shape[1] == b.shape[0], "incompatible dimensions"
    return _launch_mm_gemm(a, b, out, group_m=8)
