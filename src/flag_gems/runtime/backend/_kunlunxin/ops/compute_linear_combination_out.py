# Copyright 2026, The FlagOS Contributors.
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
#
# Kunlunxin (XPU) backend override of aten::_compute_linear_combination.out.
# Frozen KernelGen candidate sha256
# a8109afecb4af285faf49b8f0a7c48941ad6bc9530ce24b6523f979d3d36a367.
# The candidate's accumulate-into-`out` (~= out += coefficients @ input)
# dot-tile kernels are embedded verbatim below; only the import preamble was
# normalised. The public entry point keeps the generic master contract and
# routes layouts/dtypes it does not implement to the generic Gems op.
import logging
import warnings

import torch
import triton
import triton.language as tl

from flag_gems.ops.compute_linear_combination import (
    _compute_linear_combination_out as _generic_out,
)

logger = logging.getLogger(__name__)

# ---- begin frozen candidate a8109afe... ----
"""Triton implementation of aten::_compute_linear_combination.out.

out[m, n] += sum_k coefficients[m, k] * input[k, n]

One fused accumulate-into-`out` GEMM tile per program: the whole K reduction runs
in a fp32 accumulator, then the existing `out` tile is read, added in fp32 and
written back once. No split-K, no atomics, deterministic.

Two kernels: a contiguous fast path whose strides are implied by N (6 runtime
arguments) used for every ordinary layout, and a fully general strided kernel
kept as the fallback so non-contiguous / transposed inputs stay correct. Tile
selection is memoised on (M, N, K) so the per-call host work is metadata reads
plus one launch.
"""


@triton.jit
def _lc_contig(
    coef_ptr,
    in_ptr,
    out_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IEEE: tl.constexpr,
    EXACT: tl.constexpr,
    KSTEPS: tl.constexpr,
):
    """Contiguous layout only: coef (M, K) row-major, in/out column stride 1."""
    pid = tl.program_id(0)
    pid_n = pid % tl.cdiv(N, BLOCK_N)
    pid_m = pid // tl.cdiv(N, BLOCK_N)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    kk = tl.arange(0, BLOCK_K)

    c_ptrs = coef_ptr + offs_m[:, None] * K + kk[None, :]
    i_ptrs = in_ptr + kk[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if EXACT:
        for _ in tl.static_range(0, KSTEPS):
            a = tl.load(c_ptrs)
            b = tl.load(i_ptrs)
            if IEEE:
                acc = tl.dot(a, b, acc, input_precision="ieee")
            else:
                acc = tl.dot(a, b, acc)
            c_ptrs += BLOCK_K
            i_ptrs += BLOCK_K * N
    else:
        for _ in tl.static_range(0, KSTEPS):
            a = tl.load(
                c_ptrs, mask=(offs_m[:, None] < M) & (kk[None, :] < K), other=0.0
            )
            b = tl.load(
                i_ptrs, mask=(kk[:, None] < K) & (offs_n[None, :] < N), other=0.0
            )
            if IEEE:
                acc = tl.dot(a, b, acc, input_precision="ieee")
            else:
                acc = tl.dot(a, b, acc)
            kk += BLOCK_K
            c_ptrs += BLOCK_K
            i_ptrs += BLOCK_K * N

    o_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    if EXACT:
        prev = tl.load(o_ptrs).to(tl.float32)
        tl.store(o_ptrs, (prev + acc).to(out_ptr.dtype.element_ty))
    else:
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        prev = tl.load(o_ptrs, mask=mask, other=0.0).to(tl.float32)
        tl.store(o_ptrs, (prev + acc).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _linear_combination_kernel(
    coef_ptr,
    in_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_cm,
    stride_ck,
    stride_ik,
    stride_in,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    IEEE: tl.constexpr,
):
    """General strided fallback."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    kk = tl.arange(0, BLOCK_K)

    c_ptrs = coef_ptr + offs_m[:, None] * stride_cm + kk[None, :] * stride_ck
    i_ptrs = in_ptr + kk[:, None] * stride_ik + offs_n[None, :] * stride_in

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(c_ptrs, mask=(offs_m[:, None] < M) & (kk[None, :] < K), other=0.0)
        b = tl.load(i_ptrs, mask=(kk[:, None] < K) & (offs_n[None, :] < N), other=0.0)
        if IEEE:
            acc = tl.dot(a, b, acc, input_precision="ieee")
        else:
            acc = tl.dot(a, b, acc)
        kk += BLOCK_K
        c_ptrs += BLOCK_K * stride_ck
        i_ptrs += BLOCK_K * stride_ik

    o_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    prev = tl.load(o_ptrs, mask=mask, other=0.0).to(tl.float32)
    tl.store(o_ptrs, (prev + acc).to(out_ptr.dtype.element_ty), mask=mask)


_TILES = {}


def _tiles(M, N, K):
    """Memoised tile + grid selection; pure metadata, no tensor values."""
    t = _TILES.get((M, N, K))
    if t is None:
        bm = 16
        while bm < M and bm < 64:
            bm *= 2
        bn = 16
        while bn < N and bn < 64:
            bn *= 2
        bk = 16
        while bk < K and bk < 256:
            bk *= 2
        t = (
            bm,
            bn,
            bk,
            (K + bk - 1) // bk,
            (((M + bm - 1) // bm) * ((N + bn - 1) // bn),),
            (M % bm == 0) and (N % bn == 0) and (K % bk == 0),
        )
        _TILES[(M, N, K)] = t
    return t


def run(input, coefficients, *args, out=None, **kwargs):
    if out is None:
        if args:
            out = args[0]
        elif "output" in kwargs:
            out = kwargs["output"]
        else:
            raise TypeError("run() missing required keyword-only argument: 'out'")

    shape = coefficients.shape
    if coefficients.dim() != 2:
        coefficients = coefficients.view(shape[0], -1)
        shape = coefficients.shape
    M = shape[0]
    K = shape[1]

    numel = out.numel()
    if numel == 0 or M == 0 or K == 0:
        return out

    N = numel // M
    if N == 0 or input.numel() != K * N:
        return out

    ieee = input.dtype is torch.float32

    if (
        coefficients.is_contiguous()
        and out.is_contiguous()
        and input.is_contiguous()
        and (input.dim() != 2 or input.shape[0] == K)
    ):
        bm, bn, bk, ksteps, grid, exact = _tiles(M, N, K)
        _lc_contig[grid](
            coefficients,
            input,
            out,
            M,
            N,
            K,
            bm,
            bn,
            bk,
            ieee,
            exact,
            ksteps,
            num_warps=4,
            num_stages=1,
        )
        return out

    stride_cm = coefficients.stride(0)
    stride_ck = coefficients.stride(1)
    # input is logically (K, N): trailing dims are flat and contiguous.
    if input.dim() == 2 and input.shape[0] != K and input.shape[1] == K:
        stride_ik = input.stride(1)
        stride_in = input.stride(0)
    else:
        in2d = input.view(K, N) if input.dim() != 2 else input
        stride_ik = in2d.stride(0)
        stride_in = in2d.stride(1)
    if out.dim() == 2:
        stride_om = out.stride(0)
        stride_on = out.stride(1)
    else:
        out2d = out.view(M, N)
        stride_om = out2d.stride(0)
        stride_on = out2d.stride(1)

    bm, bn, bk, ksteps, grid, exact = _tiles(M, N, K)
    _linear_combination_kernel[grid](
        coefficients,
        input,
        out,
        M,
        N,
        K,
        stride_cm,
        stride_ck,
        stride_ik,
        stride_in,
        stride_om,
        stride_on,
        bm,
        bn,
        bk,
        8,
        ieee,
        num_warps=4,
        num_stages=1,
    )
    return out


# ---- end frozen candidate ----


_SUPPORTED_DTYPES = (torch.float16, torch.float32, torch.bfloat16)


def compute_linear_combination_out(input, coefficients, *, out=None):
    """Kunlunxin override for ``aten::_compute_linear_combination.out``.

    Master contract is preserved: allocation when ``out`` is omitted, shape
    assertions, and ``out`` accumulation semantics. The candidate kernel is
    used only for the contiguous fp16/fp32/bf16 layout it was measured on;
    every other layout/dtype stays on the generic Gems implementation.
    """
    logger.debug("GEMS_KUNLUNXIN COMPUTE_LINEAR_COMBINATION_OUT")
    assert input.ndimension() > 0 and input.numel() > 0, "Empty tensor not supported"
    assert coefficients.dim() == 2, "coefficients must be 2-dimensional"
    m, n = coefficients.shape
    assert input.shape[0] == n, "incompatible dimensions: input and coefficients"
    output_shape = (m,) + tuple(input.shape[1:])
    if out is None:
        return _generic_out(input, coefficients, out=None)
    assert tuple(out.shape) == output_shape, "Incompatible output shape"
    supported = (
        input.dtype in _SUPPORTED_DTYPES
        and coefficients.dtype == input.dtype
        and out.dtype == input.dtype
        and input.is_contiguous()
        and coefficients.is_contiguous()
        and out.is_contiguous()
    )
    if not supported:
        return _generic_out(input, coefficients, out=out)
    return run(input, coefficients, out=out)


def _compute_linear_combination_out(input, coefficients, *, out=None):
    warnings.warn(
        "_compute_linear_combination_out is deprecated and will be removed in a future release; "
        "use compute_linear_combination_out instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return compute_linear_combination_out(input, coefficients, out=out)
