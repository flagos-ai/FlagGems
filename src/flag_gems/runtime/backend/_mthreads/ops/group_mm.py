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

"""Jagged (grouped) matrix multiplication implemented with Triton kernels.

Semantics implemented (matching the reference grouped-mm op):

    A: (M, K)               row-major (strides passed explicitly)
    B: (G, K, N)            group matrices
    offs: (G,) int32        cumulative END offsets; group g owns rows
                            [offs[g-1], offs[g]) with offs[-1] == M
    out: (M, N)             out[r, n] = sum_k A[r, k] * B[gid(r), k, n] (+bias)

The ragged layout is handled entirely inside the kernel: the launch grid is a
fixed number of persistent programs (SM_count * CTAS_PER_SM) and each program
walks the cumulative group table to claim a strided subset of the
(group, m-tile, n-tile) work items.  No host-side read of ``offs`` and no
host-side data movement is required, so no synchronization is introduced.
"""

import functools
import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.group_gemm import group_mm as default_group_mm
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:
    TensorDescriptor = None

logger = logging.getLogger(
    f'flag_gems.runtime.backend._mthreads.ops.{__name__.split(".")[-1]}'
)

# MUSA's fp32 pointer configurations can exceed per-program resources.
_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16}


_CTAS_PER_SM = 4
_DEFAULT_SMS = 60

# Default pointer tiles use autotuning below; descriptor tiles target MUSA bulk copies.
_BLOCK_M = 128
_BLOCK_N = 128
_BLOCK_K = 64
_GROUP_M = 8
_NUM_WARPS = 8
_NUM_STAGES = 3

# Pointer-kernel fallback configurations for non-descriptor layouts.
_CONFIGS = [
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
        num_warps=8,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
        num_warps=8,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
        num_warps=4,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 256, "BLOCK_K": 64, "GROUP_M": 8},
        num_warps=8,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 64, "GROUP_M": 8},
        num_warps=8,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
        num_warps=4,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
        num_warps=4,
        num_stages=4,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8},
        num_warps=4,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8},
        num_warps=4,
        num_stages=3,
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_M": 8},
        num_warps=4,
        num_stages=2,
    ),
]


@functools.lru_cache(maxsize=None)
def _sm_count(device_index):
    """Number of SMs of the active device (device query only, cached)."""
    index = 0 if device_index is None else int(device_index)
    for backend in ("musa", "cuda"):
        module = getattr(torch, backend, None)
        if module is None:
            continue
        try:
            return int(module.get_device_properties(index).multi_processor_count)
        except Exception:
            continue
    return _DEFAULT_SMS


@triton.jit
def _swizzle(
    pid, m, n, block_m: tl.constexpr, block_n: tl.constexpr, group_m: tl.constexpr
):
    """Classic grouped tile ordering: a band of ``group_m`` row tiles reuses
    the same column tiles of B, which improves L2 locality."""
    grid_m = tl.cdiv(m, block_m)
    grid_n = tl.cdiv(n, block_n)
    width = group_m * grid_n
    group_id = pid // width
    group_size = tl.minimum(grid_m - group_id * group_m, group_m)
    pid_m = group_id * group_m + (pid % group_size)
    pid_n = (pid % width) // group_size
    return pid_m, pid_n


@triton.autotune(configs=_CONFIGS, key=["M", "G", "N", "K"])
@triton.jit
def _grouped_mm_kernel(
    A,
    B,
    C,
    Bias,
    offs,
    M,
    G,
    stride_am,
    stride_ak,
    stride_bg,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bias_g,
    stride_bias_n,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    PREC: tl.constexpr,
):
    pid = tl.program_id(0)
    total = tl.num_programs(0)
    num_n_tiles = tl.cdiv(N, BLOCK_N)

    last = 0
    group_start = 0
    for g in range(0, G):
        group_end = tl.load(offs + g).to(tl.int32)
        rows = group_end - group_start
        num_m_tiles = tl.cdiv(rows, BLOCK_M)
        tiles = num_m_tiles * num_n_tiles
        current = last + tiles
        if (pid >= last) & (pid < current):
            loop_count = (current - pid + total - 1) // total
            for _ in range(0, loop_count):
                local = pid - last
                tile_m, tile_n = _swizzle(local, rows, N, BLOCK_M, BLOCK_N, GROUP_M)

                row0 = group_start + tile_m * BLOCK_M
                col0 = tile_n * BLOCK_N
                rows_idx = row0 + tl.arange(0, BLOCK_M)
                cols_idx = col0 + tl.arange(0, BLOCK_N)
                rows_i64 = rows_idx.to(tl.int64)
                cols_i64 = cols_idx.to(tl.int64)

                a_mask = rows_idx < M
                b_mask = cols_idx < N

                a_ptrs = (
                    A
                    + rows_i64[:, None] * stride_am
                    + tl.arange(0, BLOCK_K)[None, :] * stride_ak
                )
                b_ptrs = (
                    B
                    + g.to(tl.int64) * stride_bg
                    + tl.arange(0, BLOCK_K)[:, None] * stride_bk
                    + cols_i64[None, :] * stride_bn
                )

                acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for k0 in range(0, K, BLOCK_K):
                    if K % BLOCK_K == 0:
                        a = tl.load(a_ptrs, mask=a_mask[:, None], other=0.0)
                        b = tl.load(b_ptrs, mask=b_mask[None, :], other=0.0)
                    else:
                        kk = k0 + tl.arange(0, BLOCK_K)
                        a = tl.load(
                            a_ptrs, mask=a_mask[:, None] & (kk[None, :] < K), other=0.0
                        )
                        b = tl.load(
                            b_ptrs, mask=(kk[:, None] < K) & b_mask[None, :], other=0.0
                        )
                    acc = tl.dot(a, b, acc=acc, input_precision=PREC)
                    a_ptrs += BLOCK_K * stride_ak
                    b_ptrs += BLOCK_K * stride_bk

                if HAS_BIAS:
                    bias_vals = tl.load(
                        Bias
                        + g.to(tl.int64) * stride_bias_g
                        + cols_i64 * stride_bias_n,
                        mask=b_mask,
                        other=0.0,
                    )
                    acc += bias_vals[None, :].to(tl.float32)

                c_ptrs = (
                    C + rows_i64[:, None] * stride_cm + cols_i64[None, :] * stride_cn
                )
                c_mask = (a_mask[:, None] & b_mask[None, :]) & (
                    rows_idx[:, None] < group_end
                )
                tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=c_mask)

                pid += total

        last = current
        group_start = group_end


@libentry()
@triton.jit
def _grouped_mm_tme_kernel(
    A,
    B,
    C,
    Bias,
    offs,
    M,
    G,
    stride_am,
    stride_ak,
    stride_bg,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bias_g,
    stride_bias_n,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    PREC: tl.constexpr,
):
    pid = tl.program_id(0)
    total = tl.num_programs(0)
    num_n_tiles = tl.cdiv(N, BLOCK_N)

    last = 0
    group_start = 0
    for g in range(0, G):
        group_end = tl.load(offs + g).to(tl.int32)
        rows = group_end - group_start
        num_m_tiles = tl.cdiv(rows, BLOCK_M)
        tiles = num_m_tiles * num_n_tiles
        current = last + tiles
        if (pid >= last) & (pid < current):
            loop_count = (current - pid + total - 1) // total
            for _ in range(0, loop_count):
                local = pid - last
                tile_m, tile_n = _swizzle(local, rows, N, BLOCK_M, BLOCK_N, GROUP_M)

                row0 = group_start + tile_m * BLOCK_M
                col0 = tile_n * BLOCK_N
                rows_idx = row0 + tl.arange(0, BLOCK_M)
                cols_idx = col0 + tl.arange(0, BLOCK_N)
                rows_i64 = rows_idx.to(tl.int64)
                cols_i64 = cols_idx.to(tl.int64)

                a_mask = rows_idx < M
                b_mask = cols_idx < N

                acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for k0 in range(0, K, BLOCK_K):
                    a = A.load([row0, k0])
                    b = B.load([g * K + k0, col0])
                    acc = tl.dot(a, b, acc=acc, input_precision=PREC)

                if HAS_BIAS:
                    bias_vals = tl.load(
                        Bias
                        + g.to(tl.int64) * stride_bias_g
                        + cols_i64 * stride_bias_n,
                        mask=b_mask,
                        other=0.0,
                    )
                    acc += bias_vals[None, :].to(tl.float32)

                c_ptrs = (
                    C + rows_i64[:, None] * stride_cm + cols_i64[None, :] * stride_cn
                )
                c_mask = (a_mask[:, None] & b_mask[None, :]) & (
                    rows_idx[:, None] < group_end
                )
                tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=c_mask)

                pid += total

        last = current
        group_start = group_end


@triton.jit
def _batched_mm_kernel(
    A,
    B,
    C,
    Bias,
    M,
    stride_ag,
    stride_am,
    stride_ak,
    stride_bg,
    stride_bk,
    stride_bn,
    stride_cg,
    stride_cm,
    stride_cn,
    stride_bias_g,
    stride_bias_n,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    PREC: tl.constexpr,
):
    pid = tl.program_id(0)
    g = tl.program_id(1)
    tile_m, tile_n = _swizzle(pid, M, N, BLOCK_M, BLOCK_N, GROUP_M)

    row0 = tile_m * BLOCK_M
    col0 = tile_n * BLOCK_N
    rows_idx = row0 + tl.arange(0, BLOCK_M)
    cols_idx = col0 + tl.arange(0, BLOCK_N)
    rows_i64 = rows_idx.to(tl.int64)
    cols_i64 = cols_idx.to(tl.int64)

    a_mask = rows_idx < M
    b_mask = cols_idx < N
    g64 = g.to(tl.int64)

    a_ptrs = (
        A
        + g64 * stride_ag
        + rows_i64[:, None] * stride_am
        + tl.arange(0, BLOCK_K)[None, :] * stride_ak
    )
    b_ptrs = (
        B
        + g64 * stride_bg
        + tl.arange(0, BLOCK_K)[:, None] * stride_bk
        + cols_i64[None, :] * stride_bn
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        if K % BLOCK_K == 0:
            a = tl.load(a_ptrs, mask=a_mask[:, None], other=0.0)
            b = tl.load(b_ptrs, mask=b_mask[None, :], other=0.0)
        else:
            kk = k0 + tl.arange(0, BLOCK_K)
            a = tl.load(a_ptrs, mask=a_mask[:, None] & (kk[None, :] < K), other=0.0)
            b = tl.load(b_ptrs, mask=(kk[:, None] < K) & b_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc=acc, input_precision=PREC)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    if HAS_BIAS:
        bias_vals = tl.load(
            Bias + g64 * stride_bias_g + cols_i64 * stride_bias_n,
            mask=b_mask,
            other=0.0,
        )
        acc += bias_vals[None, :].to(tl.float32)

    c_ptrs = (
        C
        + g64 * stride_cg
        + rows_i64[:, None] * stride_cm
        + cols_i64[None, :] * stride_cn
    )
    tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=a_mask[:, None] & b_mask[None, :])


def _prec(dtype):
    return "ieee" if dtype == torch.float32 else "tf32"


def _run(self, mat2, offs=None, bias=None, out_dtype=None):
    A = self
    B = mat2
    out_dtype_final = A.dtype if out_dtype is None else out_dtype
    has_bias = bias is not None

    if offs is None:
        # Batched form: A (G, M, K), B (G, K, N) -> out (G, M, N).
        assert A.dim() == 3
        assert B.dim() == 3
        G, M, K = A.shape
        N = B.shape[2]
        C = torch.empty((G, M, N), device=A.device, dtype=out_dtype_final)
        if M == 0 or N == 0 or G == 0:
            return C
        tile_count = triton.cdiv(M, _BLOCK_M) * triton.cdiv(N, _BLOCK_N)
        grid = (tile_count, G)
        _batched_mm_kernel[grid](
            A,
            B,
            C,
            bias if has_bias else A,
            M,
            A.stride(0),
            A.stride(1),
            A.stride(2),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            bias.stride(0) if has_bias else 0,
            bias.stride(1) if has_bias else 0,
            N=N,
            K=K,
            BLOCK_M=_BLOCK_M,
            BLOCK_N=_BLOCK_N,
            BLOCK_K=_BLOCK_K,
            GROUP_M=_GROUP_M,
            EVEN_K=(K % _BLOCK_K == 0),
            HAS_BIAS=has_bias,
            PREC=_prec(A.dtype),
            num_warps=_NUM_WARPS,
            num_stages=_NUM_STAGES,
        )
        return C

    assert A.dim() == 2
    assert B.dim() == 3
    M, K = A.shape
    G, _, N = B.shape
    assert G == offs.numel()
    C = torch.empty((M, N), device=A.device, dtype=out_dtype_final)
    if M == 0 or N == 0 or G == 0:
        return C

    sms = _sm_count(A.device.index)
    grid = (max(1, sms * _CTAS_PER_SM),)
    tme = (
        A.is_contiguous()
        and B.is_contiguous()
        and A.dtype == B.dtype
        and A.dtype in (torch.float16, torch.bfloat16)
        and M >= 256
        and K >= 64
        and K % 64 == 0
        and N % 128 == 0
    )
    kernel = _grouped_mm_kernel
    a_arg, b_arg = A, B
    if tme:
        # Keep short reductions on the descriptor kernel too. Explicit TLE
        # producer/consumer rings were unstable for ragged group boundaries.
        bm, bn, bk, warps = 256, 256, 64, 16
        stages = 2 if K <= 128 else 3
        group_m = 1 if N <= 512 else 2
        grid = (max(1, sms if K <= 128 else sms * 2),)
        a_arg = TensorDescriptor.from_tensor(A, [bm, bk])
        b_arg = TensorDescriptor.from_tensor(B.view(G * K, N), [bk, bn])
        _grouped_mm_tme_kernel[grid](
            a_arg,
            b_arg,
            C,
            bias if has_bias else A,
            offs,
            M,
            G,
            A.stride(0),
            A.stride(1),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            C.stride(0),
            C.stride(1),
            bias.stride(0) if has_bias else 0,
            bias.stride(1) if has_bias else 0,
            N=N,
            K=K,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            GROUP_M=group_m,
            EVEN_K=(K % bk == 0),
            HAS_BIAS=has_bias,
            PREC=_prec(A.dtype),
            num_warps=warps,
            num_stages=stages,
            enable_backend_opt=True,
        )
        return C
    kernel[grid](
        a_arg,
        b_arg,
        C,
        bias if has_bias else A,
        offs,
        M,
        G,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        C.stride(0),
        C.stride(1),
        bias.stride(0) if has_bias else 0,
        bias.stride(1) if has_bias else 0,
        N=N,
        K=K,
        EVEN_K=(K % _BLOCK_K == 0),
        HAS_BIAS=has_bias,
        PREC=_prec(A.dtype),
    )
    return C


def group_mm(A, B, offs):
    logger.debug("GEMS_MTHREADS GROUP_MM")
    if (
        not all(isinstance(t, torch.Tensor) for t in (A, B, offs))
        or TensorDescriptor is None
        or A.device.type != "musa"
        or B.device != A.device
        or offs.device != A.device
        or A.dtype not in _SUPPORTED_DTYPES
        or B.dtype != A.dtype
        or offs.dtype != torch.int32
        or A.ndim != 2
        or B.ndim != 3
        or offs.ndim != 1
        or B.shape[0] != offs.numel()
        or A.shape[1] != B.shape[1]
        or A.numel() == 0
        or B.numel() == 0
        or not offs.is_contiguous()
    ):
        return default_group_mm(A, B, offs)
    with torch_device_fn.device(A.device):
        return _run(A, B, offs)
