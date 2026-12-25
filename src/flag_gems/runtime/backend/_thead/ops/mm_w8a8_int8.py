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

"""Scaled INT8 matrix multiplication on THead/PPU.

A[M,K] and B[K,N] are already quantized. Caller-provided FP32 scales
are per tensor, per A row, or per B column. Bias is added in FP32 before
output conversion. AIU requires FlagTree #1026 with correct INT8 .b8 lowering.
"""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

try:
    from triton.experimental.tle import language as tle_async

    HAS_TLE = True
except ImportError:
    tle_async = None
    HAS_TLE = False

from flag_gems.runtime import get_tuned_config, torch_device_fn
from flag_gems.utils import libentry, libtuner

logger = logging.getLogger(__name__)

_SUPPORTED_FLOAT = {torch.bfloat16, torch.float16, torch.float32}


@triton.jit
def _grouped_pids(
    pid,
    m: tl.constexpr,
    n: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    group_m: tl.constexpr,
):
    grid_m = tl.cdiv(m, block_m)
    grid_n = tl.cdiv(n, block_n)
    if grid_m <= group_m:
        return pid % grid_m, pid // grid_m
    width = group_m * grid_n
    group_id = pid // width
    if grid_m % group_m == 0:
        return group_id * group_m + pid % group_m, (pid % width) // group_m
    group_size = tl.minimum(grid_m - group_id * group_m, group_m)
    pid_m = group_id * group_m + (pid % group_size)
    pid_n = (pid % width) // group_size
    return pid_m, pid_n


def _prune_mm_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    m, n, k = args["M"], args["N"], args["K"]
    max_m = max(16, triton.next_power_of_2(m))
    if 8 < m <= 32 and n <= 512 and k > 4096:
        max_m = 32
    max_n = max(16, triton.next_power_of_2(n))
    max_k = max(32, triton.next_power_of_2(k))
    pruned = [
        config
        for config in configs
        if config.kwargs["BLOCK_M"] <= max_m
        and config.kwargs["BLOCK_N"] <= max_n
        and config.kwargs["BLOCK_K"] <= max_k
        and (k < 256 or config.kwargs["BLOCK_K"] >= 128)
        and (n <= 512 or config.kwargs["BLOCK_N"] >= 64)
        and (m <= 256 or config.kwargs["BLOCK_M"] >= 32)
        and (m <= 32 or n <= 512 or config.kwargs["BLOCK_M"] >= 32)
        and (m <= 512 or n <= 512 or k < 256 or config.kwargs["BLOCK_M"] >= 64)
    ]
    if max(m, n, k) <= 512:
        # Bound tile area to keep small grids busy. A single reduction
        # step needs no extra pipeline stages.
        max_tile = 1024 if max(m, n) <= 256 else 4096
        stages = (2,) if k <= 128 else (3, 4)
        pruned = [
            config
            for config in pruned
            if config.kwargs["BLOCK_M"] * config.kwargs["BLOCK_N"] <= max_tile
            and config.kwargs["BLOCK_K"] >= min(max_k, 128)
            and config.num_stages in stages
        ]
    elif k == 128 and n >= 2048 and m > 16:
        # The reduction fits in one step; deeper pipelines only add overhead.
        pruned = [
            config
            for config in pruned
            if config.kwargs["BLOCK_K"] == k and config.num_stages <= 2
        ]
    elif args["TRANSPOSE_OUT"] and n >= 2048 and k > 4096:
        # Tall, narrow products reuse more rows through the transposed output.
        pruned = [
            config
            for config in pruned
            if config.kwargs["BLOCK_M"] >= 64 and config.kwargs["BLOCK_N"] >= 128
        ]
    elif m >= 1024 and n >= 1024 and k >= 4096:
        pruned = [config for config in pruned if config.kwargs["BLOCK_M"] >= 64]
    elif n <= 512 and 4096 < k <= 8192:
        if 8 < m <= 256:
            pruned = [
                config
                for config in pruned
                if config.kwargs["BLOCK_K"] >= 256
                and 32 <= config.kwargs["BLOCK_N"] <= 64
            ]
        elif m > 256:
            pruned = [
                config
                for config in pruned
                if config.kwargs["BLOCK_M"] >= 64 and config.kwargs["BLOCK_N"] >= 64
            ]
    if k < 2048 or not ("BATCH" in args or args.get("HAS_BIAS", False)):
        return pruned

    # Tall products can fill wide eight-warp tiles. For short grids,
    # spend the tile budget on the reduction instead of padding rows.
    if m > 512 and n >= 128:
        candidates = [config for config in pruned if config.num_warps == 8]
    elif n < 1024:
        return pruned
    elif m <= 32:
        candidates = [config for config in pruned if config.kwargs["BLOCK_K"] == 256]
    elif m <= 256:
        # Narrow row tiles need a deeper pipeline to hide load latency.
        candidates = [
            config
            for config in pruned
            if config.num_warps == 4
            and (
                config.num_stages == 4
                if config.kwargs["BLOCK_M"] == 32
                else config.num_stages >= 3 and config.kwargs["BLOCK_N"] == 64
            )
        ]
    else:
        candidates = [config for config in pruned if config.num_stages == 3]
    return candidates or pruned


@libentry()
@libtuner(
    configs=get_tuned_config("mm_w8a8_int8"),
    key=[
        "M",
        "N",
        "K",
        "TRANSPOSE_OUT",
        "A_SCALAR",
        "B_SCALAR",
        "HAS_BIAS",
        "STORE_CACHE",
    ],
    prune_configs_by={"early_config_prune": _prune_mm_configs},
    use_cuda_graph=True,
    rep=30,
)
@triton.heuristics(
    {
        "BOUNDARY": lambda args: args["M"] % args["BLOCK_M"] != 0
        or args["N"] % args["BLOCK_N"] != 0
        or args["K"] % args["BLOCK_K"] != 0,
        "STORE_MASK": lambda args: args["M"] % args["BLOCK_M"] != 0
        or args["N"] % args["BLOCK_N"] != 0
        or args["K"] % args["BLOCK_K"] != 0,
        "NUM_WARPS": lambda args: args["num_warps"],
        "FAST_TAIL": lambda args: args["BLOCK_M"] >= 128
        and args["N"] >= 1024
        and args["K"] >= 2048,
    }
)
@triton.jit
def _mm_w8a8_aiu_kernel(
    A_Q,
    B_Q,
    A_SCALE,
    B_SCALE,
    OUT,
    BIAS,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    OUT_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    BOUNDARY: tl.constexpr,
    STORE_MASK: tl.constexpr,
    NUM_WARPS: tl.constexpr,
    A_SCALAR: tl.constexpr,
    B_SCALAR: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    TRANSPOSE_OUT: tl.constexpr = False,
    FAST_TAIL: tl.constexpr = False,
    STORE_CACHE: tl.constexpr = "",
):
    pid = tl.program_id(0)
    pid_m, pid_n = _grouped_pids(pid, M, N, BLOCK_M, BLOCK_N, GROUP_M)
    a_block_ptr = tl.make_block_ptr(
        A_Q,
        shape=(M, K),
        strides=(K, 1),
        offsets=(pid_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, BLOCK_K),
        order=(1, 0),
    )
    # B is physically contiguous [N, K], logically column-major [K, N].
    # N may be padded to BLOCK_N so skinny GEMM can skip load boundary checks.
    b_block_ptr = tl.make_block_ptr(
        B_Q,
        shape=(K, N),
        strides=(1, K),
        offsets=(0, pid_n * BLOCK_N),
        block_shape=(BLOCK_K, BLOCK_N),
        order=(0, 1),
    )
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    A_CHECK: tl.constexpr = ((0,) if M % BLOCK_M else ()) + (
        (1,) if K % BLOCK_K else ()
    )
    B_CHECK: tl.constexpr = ((0,) if K % BLOCK_K else ()) + (
        (1,) if N % BLOCK_N else ()
    )
    if FAST_TAIL:
        full_tile = (
            K % BLOCK_K == 0
            and (pid_m + 1) * BLOCK_M <= M
            and (pid_n + 1) * BLOCK_N <= N
        )
    else:
        full_tile = not BOUNDARY
    if full_tile:
        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            a = tle_async.load(a_block_ptr, is_async=True)
            b = tle_async.load(b_block_ptr, is_async=True)
            acc = tl.dot(a, b, acc=acc, out_dtype=tl.int32)
            a_block_ptr = tl.advance(a_block_ptr, (0, BLOCK_K))
            b_block_ptr = tl.advance(b_block_ptr, (BLOCK_K, 0))
    else:
        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            a = tle_async.load(
                a_block_ptr,
                boundary_check=A_CHECK,
                padding_option="zero",
                is_async=True,
            )
            b = tle_async.load(
                b_block_ptr,
                boundary_check=B_CHECK,
                padding_option="zero",
                is_async=True,
            )
            acc = tl.dot(a, b, acc=acc, out_dtype=tl.int32)
            a_block_ptr = tl.advance(a_block_ptr, (0, BLOCK_K))
            b_block_ptr = tl.advance(b_block_ptr, (BLOCK_K, 0))

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if STORE_MASK:
        a_scale = tl.load(
            A_SCALE + tl.where(A_SCALAR, 0, offs_m), mask=offs_m < M, other=0.0
        ).to(tl.float32)
        b_scale = tl.load(
            B_SCALE + tl.where(B_SCALAR, 0, offs_n), mask=offs_n < N, other=0.0
        ).to(tl.float32)
    else:
        a_scale = tl.load(A_SCALE + tl.where(A_SCALAR, 0, offs_m)).to(tl.float32)
        b_scale = tl.load(B_SCALE + tl.where(B_SCALAR, 0, offs_n)).to(tl.float32)
    if TRANSPOSE_OUT:
        # The swapped GEMM is W @ A.T. Keep activation scaling first and
        # write its transpose directly into the caller's contiguous output.
        out = acc.to(tl.float32) * b_scale[None, :] * a_scale[:, None]
        if HAS_BIAS:
            out += tl.load(BIAS + offs_m, offs_m < M, other=0).to(tl.float32)[:, None]
        offsets = offs_m[:, None] + offs_n[None, :] * M
    else:
        out = acc.to(tl.float32) * a_scale[:, None] * b_scale[None, :]
        if HAS_BIAS:
            out += tl.load(BIAS + offs_n, offs_n < OUT_N, other=0).to(tl.float32)[
                None, :
            ]
        offsets = offs_m[:, None] * OUT_N + offs_n[None, :]
    if STORE_MASK:
        tl.store(
            OUT + offsets,
            out,
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < OUT_N),
            cache_modifier=STORE_CACHE,
        )
    else:
        tl.store(OUT + offsets, out, cache_modifier=STORE_CACHE)


@libentry()
@triton.jit
def _mm_w8a8_vector_kernel(
    A,
    B,
    SCALE_A,
    SCALE_B,
    OUT,
    BIAS,
    LENGTH: tl.constexpr,
    K: tl.constexpr,
    M_ONE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
    A_SCALAR: tl.constexpr,
    B_SCALAR: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    # A GEMV has no second matrix dimension to amortize padded MMA work.
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    k = tl.arange(0, BLOCK_K)
    if M_ONE:
        a = tl.load(A + k[None, :], k[None, :] < K, other=0).to(tl.int32)
        b = tl.load(
            B + r[:, None] * K + k[None, :],
            (r[:, None] < LENGTH) & (k[None, :] < K),
            other=0,
        ).to(tl.int32)
        sa = tl.load(SCALE_A)
        sb = tl.load(SCALE_B + tl.where(B_SCALAR, 0, r), r < LENGTH, other=0)
    else:
        a = tl.load(
            A + r[:, None] * K + k[None, :],
            (r[:, None] < LENGTH) & (k[None, :] < K),
            other=0,
        ).to(tl.int32)
        b = tl.load(B + k[None, :], k[None, :] < K, other=0).to(tl.int32)
        sa = tl.load(SCALE_A + tl.where(A_SCALAR, 0, r), r < LENGTH, other=0)
        sb = tl.load(SCALE_B)
    value = tl.sum(a * b, 1).to(tl.float32) * sa * sb
    if HAS_BIAS:
        value += tl.load(BIAS + tl.where(M_ONE, r, 0), r < LENGTH, other=0).to(
            tl.float32
        )
    tl.store(OUT + r, value, r < LENGTH)


@libentry()
@triton.jit
def _zero_output_kernel(
    OUT,
    BIAS,
    SIZE: tl.constexpr,
    N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.full((BLOCK,), 0, tl.float32)
    if HAS_BIAS:
        value = tl.load(BIAS + offsets % N, offsets < SIZE, other=0).to(tl.float32)
    tl.store(OUT + offsets, value, offsets < SIZE)


def _validate_mm_inputs(a, b, scale_a, scale_b):
    if not all(isinstance(x, torch.Tensor) for x in (a, b, scale_a, scale_b)):
        raise TypeError("mm_w8a8_int8 expects Tensor inputs and scales")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("expected A[M,K] and B[K,N]")
    if a.dtype != torch.int8 or b.dtype != torch.int8:
        raise TypeError("A and B must be prequantized torch.int8 tensors")
    if a.device.type != "cuda" or any(
        x.device != a.device for x in (b, scale_a, scale_b)
    ):
        raise ValueError("inputs and scales must be on the same PPU device")
    m, k = a.shape
    n = b.shape[1]
    if (scale_a.numel() != 1 and scale_a.shape not in ((m,), (m, 1))) or (
        scale_b.numel() != 1 and scale_b.shape not in ((n,), (1, n))
    ):
        raise ValueError("expected scalar scales or scale_a[M]/[M,1], scale_b[N]/[1,N]")
    if any(
        x.dtype != torch.float32 or not x.is_contiguous() for x in (scale_a, scale_b)
    ):
        raise ValueError("scales must be contiguous FP32 tensors")
    return m, n, k


def _launch(
    a_q: torch.Tensor,
    a_scale: torch.Tensor,
    b_q: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
    m: int,
    n: int,
    k: int,
    bias=None,
) -> torch.Tensor:
    if not HAS_TLE:
        raise RuntimeError(
            "THead mm_w8a8_int8 AIU path is unavailable: requires "
            "triton.experimental.tle."
        )
    long_narrow_transpose = (
        m >= 1024 and n <= 512 and 4096 < k <= 8192 and (n > 128 or m >= 8192)
    )
    short_transpose = k == 128 and n >= 2048 and 1024 < m <= 8192 and m % 128 != 0
    store_cache = (
        ".cs"
        if k == 128 and n >= 2048 and m > 16
        else (".cg" if 256 < m <= 512 and n >= 1024 and k >= 2048 else "")
    )
    transpose_out = (
        (m == 256 and n >= 16384 and 2048 <= k <= 4096)
        or (m >= 1024 and n <= 1024 and 2048 <= k <= 4096)
        or long_narrow_transpose
        or short_transpose
    )
    if transpose_out:
        # Both operands are already in the required physical layout.
        # Swapping them lets one tile reuse more activation rows.
        a_q, b_q = b_q, a_q
        a_scale, b_scale = b_scale, a_scale
        m, n = n, m
    logger.debug("GEMS_THEAD MM_W8A8_AIU m=%s n=%s k=%s", m, n, k)
    with torch_device_fn.device(a_q.device):
        grid = lambda meta: (
            triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),
        )
        _mm_w8a8_aiu_kernel[grid](
            a_q,
            b_q,
            a_scale,
            b_scale,
            out,
            bias,
            m,
            n,
            k,
            n,
            TRANSPOSE_OUT=transpose_out,
            STORE_CACHE=store_cache,
            A_SCALAR=a_scale.numel() == 1,
            B_SCALAR=b_scale.numel() == 1,
            HAS_BIAS=bias is not None,
        )
    return out


def _run_mm(a, b, scale_a, scale_b, out, m, n, k, bias=None):
    if m == 0 or n == 0:
        return out
    if k == 0:
        with torch_device_fn.device(a.device):
            _zero_output_kernel[(triton.cdiv(m * n, 1024),)](
                out, bias, m * n, n, bias is not None, BLOCK=1024
            )
        return out
    # The column stride is irrelevant when B has only one column.
    b_column_major = b.stride(0) == 1 and (n == 1 or b.stride(1) == k)
    small_long_k = m <= 8 and n <= 512 and 4096 < k <= 8192
    # Four or fewer columns underfill AIU tiles even beyond the first 64 rows.
    # Bound the DP4A grid to limit repeated reads on taller products.
    narrow_long_k = m <= 512 and n <= 4 and 8192 < k <= 16384
    vector_dp4a = m == 1 and 512 <= n <= 16384 and 512 <= k <= 2048
    if (
        (
            (1 < m <= 8 and n <= 512 and k <= 4096)
            or small_long_k
            or narrow_long_k
            or vector_dp4a
        )
        and k % 4 == 0
        and a.is_contiguous()
        and b_column_major
        and a.data_ptr() % 4 == 0
        and b.data_ptr() % 4 == 0
    ):
        if narrow_long_k:
            # One output per CTA avoids underfilled AIU tiles and long-K spills.
            r, warps = 1, 8
        elif small_long_k:
            # Limit live DP4A values to avoid spills during long reductions.
            r, warps = (1 if m == 1 else 2), 4
        elif vector_dp4a:
            r, warps = (4 if k <= 768 else 2), 1
        else:
            r, warps = (1, 1) if m > 4 else (2, 4)
        with torch_device_fn.device(a.device):
            _small_rows[(triton.cdiv(n, r), m)](
                a,
                b,
                scale_a,
                scale_b,
                out,
                bias,
                n,
                k,
                R=r,
                BK=triton.next_power_of_2(k),
                A_SCALAR=scale_a.numel() == 1,
                B_SCALAR=scale_b.numel() == 1,
                HAS_BIAS=bias is not None,
                num_warps=warps,
            )
        return out
    if (
        min(m, n) == 1
        and k <= 4096
        and n <= 16384
        and a.stride() == (k, 1)
        and b_column_major
    ):
        length = max(m, n)
        with torch_device_fn.device(a.device):
            _mm_w8a8_vector_kernel[(triton.cdiv(length, 2),)](
                a,
                b,
                scale_a,
                scale_b,
                out,
                bias,
                length,
                k,
                m == 1,
                BLOCK_R=2,
                BLOCK_K=triton.next_power_of_2(k),
                A_SCALAR=scale_a.numel() == 1,
                B_SCALAR=scale_b.numel() == 1,
                HAS_BIAS=bias is not None,
                num_warps=1 if k <= 512 else 4,
            )
        return out
    if (
        m == 1
        and n >= 32768
        and 1024 <= k <= 4096
        and k % 4 == 0
        and a.is_contiguous()
        and b_column_major
        and a.data_ptr() % 4 == 0
        and b.data_ptr() % 4 == 0
    ):
        with torch_device_fn.device(a.device):
            _small_rows[(triton.cdiv(n, 4), 1)](
                a,
                b,
                scale_a,
                scale_b,
                out,
                bias,
                n,
                k,
                R=4,
                BK=triton.next_power_of_2(k),
                A_SCALAR=scale_a.numel() == 1,
                B_SCALAR=scale_b.numel() == 1,
                HAS_BIAS=bias is not None,
                num_warps=4,
            )
        return out
    # Normalize inputs for the required async AIU loader.
    a = a.contiguous()
    b = b.t().contiguous().t()
    if HAS_TLE and m >= 8192 and 64 <= n <= 128 and 4096 <= k <= 8192 and k % 256 == 0:
        props = torch.cuda.get_device_properties(a.device)
        tile_count = triton.cdiv(n, 64) * triton.cdiv(m, 256)
        wave_capacity = (
            triton.cdiv(tile_count, props.multi_processor_count)
            * props.multi_processor_count
        )
        if m * k > props.L2_cache_size and 4 * tile_count < 3 * wave_capacity:
            # Use more row tiles when activation traffic exceeds L2 and waves are underfilled.
            with torch_device_fn.device(a.device):
                _mm_w8a8_rows192_kernel[
                    lambda meta: (triton.cdiv(m, 192) * triton.cdiv(n, meta["BN"]),)
                ](
                    a,
                    b,
                    scale_a,
                    scale_b,
                    out,
                    bias,
                    m,
                    n,
                    k,
                    A_SCALAR=scale_a.numel() == 1,
                    B_SCALAR=scale_b.numel() == 1,
                    HAS_BIAS=bias is not None,
                )
            return out
    return _launch(a, scale_a, b, scale_b, out, m, n, k, bias)


@triton.jit
def _small_rows(
    A,
    B,
    SA,
    SB,
    OUT,
    BIAS,
    N: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    BK: tl.constexpr,
    A_SCALAR: tl.constexpr,
    B_SCALAR: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    m = tl.program_id(1)
    r = tl.program_id(0) * R + tl.arange(0, R)
    k = tl.arange(0, BK // 4)
    a = tl.load(A.to(tl.pointer_type(tl.int32)) + m * (K // 4) + k, k < K // 4, other=0)
    b = tl.load(
        B.to(tl.pointer_type(tl.int32)) + r[:, None] * (K // 4) + k[None, :],
        (r[:, None] < N) & (k[None, :] < K // 4),
        other=0,
    )
    partial = tl.inline_asm_elementwise(
        "dp4a.s32.s32 $0, $1, $2, 0;",
        constraints="=r,r,r",
        args=[a[None, :], b],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    acc = tl.sum(partial, 1)
    sa = tl.load(SA + tl.where(A_SCALAR, 0, m))
    sb = tl.load(SB + tl.where(B_SCALAR, 0, r), r < N, other=0)
    value = acc.to(tl.float32) * sa * sb
    if HAS_BIAS:
        value += tl.load(BIAS + r, r < N, other=0).to(tl.float32)
    tl.store(OUT + m * N + r, value, r < N)


def _validate_output_dtype_and_bias(a, n, out_dtype, bias):
    if out_dtype not in _SUPPORTED_FLOAT:
        raise TypeError("out_dtype must be BF16, FP16 or FP32")
    if bias is not None:
        if not isinstance(bias, torch.Tensor):
            raise TypeError("bias must be a Tensor")
        if bias.shape != (n,) or bias.device != a.device or not bias.is_contiguous():
            raise ValueError("bias must be contiguous [N] on the input device")
        if bias.dtype != out_dtype:
            raise TypeError("bias dtype must match the output dtype")


def mm_w8a8_int8(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype=torch.bfloat16,
    bias=None,
) -> torch.Tensor:
    """Return (A_int8 @ B_int8) * scale_a * scale_b + bias.

    Inputs have shapes [M,K] and [K,N]. Contiguous FP32 scales may contain
    one value, M activation values ([M] or [M,1]), or N weight values
    ([N] or [1,N]). Optional bias is [N] with the output dtype.
    Quantization is the caller's responsibility. No input values are cached.
    """
    logger.debug("GEMS_THEAD MM_W8A8_INT8")
    m, n, k = _validate_mm_inputs(a, b, scale_a, scale_b)
    _validate_output_dtype_and_bias(a, n, out_dtype, bias)
    out = torch.empty((m, n), device=a.device, dtype=out_dtype)
    return _run_mm(a, b, scale_a, scale_b, out, m, n, k, bias)


def mm_w8a8_int8_out(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    *,
    out: torch.Tensor,
    bias=None,
) -> torch.Tensor:
    """Write scaled INT8 GEMM into a contiguous caller-owned [M,N] output."""
    logger.debug("GEMS_THEAD MM_W8A8_INT8_OUT")
    m, n, k = _validate_mm_inputs(a, b, scale_a, scale_b)
    if not isinstance(out, torch.Tensor):
        raise TypeError("out must be a Tensor")
    if out.shape != (m, n) or out.device != a.device or not out.is_contiguous():
        raise ValueError("out must be contiguous [M,N] on the input device")
    _validate_output_dtype_and_bias(a, n, out.dtype, bias)
    return _run_mm(a, b, scale_a, scale_b, out, m, n, k, bias)


@libentry()
@libtuner(configs=get_tuned_config("mm_w8a8_int8_rows192"), key=["M", "N", "K"])
@triton.jit
def _mm_w8a8_rows192_kernel(
    A,
    B,
    SA,
    SB,
    OUT,
    BIAS,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
    A_SCALAR: tl.constexpr,
    B_SCALAR: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    CACHE: tl.constexpr,
):
    """Accumulate a logical 192-row tile using 128-row and 64-row integer dots."""
    GM: tl.constexpr = (M + 191) // 192
    pm, pn = _grouped_pids(tl.program_id(0), GM * 128, N, 128, BN, GROUP)
    base = pm * 192
    ap0 = tl.make_block_ptr(
        A,
        shape=(M, K),
        strides=(K, 1),
        offsets=(base, 0),
        block_shape=(128, BK),
        order=(1, 0),
    )
    ap1 = tl.make_block_ptr(
        A,
        shape=(M, K),
        strides=(K, 1),
        offsets=(base + 128, 0),
        block_shape=(64, BK),
        order=(1, 0),
    )
    bp = tl.make_block_ptr(
        B,
        shape=(K, N),
        strides=(1, K),
        offsets=(0, pn * BN),
        block_shape=(BK, BN),
        order=(0, 1),
    )
    c0 = tl.zeros((128, BN), tl.int32)
    c1 = tl.zeros((64, BN), tl.int32)
    AC0: tl.constexpr = (0,) if M % 192 and M % 192 < 128 else ()
    AC1: tl.constexpr = (0,) if M % 192 else ()
    BC: tl.constexpr = (1,) if N % BN else ()
    for _ in range(K // BK):
        a0 = tle_async.load(
            ap0, boundary_check=AC0, padding_option="zero", is_async=True
        )
        b0 = tle_async.load(bp, boundary_check=BC, padding_option="zero", is_async=True)
        c0 = tl.dot(a0, b0, acc=c0, out_dtype=tl.int32)
        a1 = tle_async.load(
            ap1, boundary_check=AC1, padding_option="zero", is_async=True
        )
        c1 = tl.dot(a1, b0, acc=c1, out_dtype=tl.int32)
        ap0 = tl.advance(ap0, (0, BK))
        ap1 = tl.advance(ap1, (0, BK))
        bp = tl.advance(bp, (BK, 0))
    rm0 = base + tl.arange(0, 128)
    rm1 = base + 128 + tl.arange(0, 64)
    rn = pn * BN + tl.arange(0, BN)
    sa0 = tl.load(SA + tl.where(A_SCALAR, 0, rm0), rm0 < M, other=0)
    sa1 = tl.load(SA + tl.where(A_SCALAR, 0, rm1), rm1 < M, other=0)
    sb = tl.load(SB + tl.where(B_SCALAR, 0, rn), rn < N, other=0)
    y0 = c0.to(tl.float32) * sa0[:, None] * sb[None, :]
    y1 = c1.to(tl.float32) * sa1[:, None] * sb[None, :]
    if HAS_BIAS:
        bias = tl.load(BIAS + rn, rn < N, other=0).to(tl.float32)
        y0 += bias[None, :]
        y1 += bias[None, :]
    tl.store(
        OUT + rm0[:, None] * N + rn[None, :],
        y0,
        (rm0[:, None] < M) & (rn[None, :] < N),
        cache_modifier=CACHE,
    )
    tl.store(
        OUT + rm1[:, None] * N + rn[None, :],
        y1,
        (rm1[:, None] < M) & (rn[None, :] < N),
        cache_modifier=CACHE,
    )
