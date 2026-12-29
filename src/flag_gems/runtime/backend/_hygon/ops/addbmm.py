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

from flag_gems.ops.addbmm import addbmm as _generic_addbmm
from flag_gems.ops.addbmm import addbmm_backward
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ._mm_epilogue import _sum_mm_kernel, sum_mm_epilogue, transpose_batch

logger = logging.getLogger(__name__)

_SMALL_RUNNERS = {}


def _small_addbmm(bias, a, b, alpha, beta):
    batch, m, k = a.shape
    n = b.shape[2]
    out = a.new_empty((m, n))
    # The fast path is contiguous and all dimensions are tile-aligned.
    # Reuse the compiled kernel, never any inputs or intermediate values.
    narrow = a.dtype == torch.float32 and batch == 2
    bm, bk, warps = (16, 32, 1) if narrow else (32, 64, 2)
    args = (
        a,
        b,
        bias,
        out,
        float(alpha),
        float(beta),
        batch,
        m,
        n,
        k,
        m * k,
        k * n,
        n,
        1,
        n,
        1,
        False,
        bm,
        32,
        bk,
        2 if narrow else 8,
    )
    grid = (m // bm * (n // 32), 1, 1)
    key = (
        a.device,
        a.dtype,
        batch,
        m,
        n,
        k,
        tuple(
            (t.data_ptr() % 16, t.untyped_storage().nbytes() < 2**31) for t in args[:4]
        ),
    )
    with torch_device_fn.device(a.device):
        runner = _SMALL_RUNNERS.get(key)
        if runner is None:
            compiled = _sum_mm_kernel[grid](*args, num_warps=warps, num_stages=2)
            kernel = compiled[0] if isinstance(compiled, tuple) else compiled
            if kernel is not None:
                if len(_SMALL_RUNNERS) >= 128:
                    _SMALL_RUNNERS.clear()
                _SMALL_RUNNERS[key] = kernel[grid]
        else:
            runner(*args, stream=torch_device_fn.current_stream().cuda_stream)
    return out


@libentry()
@triton.jit
def _reduce_batch(
    Parts,
    Bias,
    Out,
    alpha,
    beta,
    SPLIT: tl.constexpr,
    NUMEL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # All planes are complete on this stream and NUMEL is a multiple of BLOCK.
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.load(Parts + idx)
    for s in tl.static_range(1, SPLIT):
        acc += tl.load(Parts + s * NUMEL + idx)
    acc *= alpha
    if beta != 0:
        acc += beta * tl.load(Bias + idx).to(tl.float32)
    tl.store(Out + idx, acc)


@libentry()
@triton.jit
def _aligned_sum(
    A,
    B,
    Bias,
    Out,
    alpha,
    beta,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BATCH: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
    SPLIT: tl.constexpr,
    TRANSPOSED: tl.constexpr,
    UNROLL: tl.constexpr,
):
    pid = tl.program_id(0)
    part = tl.program_id(1)
    nt: tl.constexpr = N // BN
    mi = pid // (GROUP * nt) * GROUP + pid % GROUP
    ni = pid // GROUP % nt
    m = mi * BM + tl.arange(0, BM)
    n = ni * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    steps: tl.constexpr = K // BK
    # Long reductions use complete batches per workgroup for regular
    # pointer increments. Spread any remaining K tiles over all partitions.
    whole: tl.constexpr = (
        BATCH // SPLIT
        if (SPLIT == 1 or (TRANSPOSED and M * N > 2048**2 and BATCH >= SPLIT))
        else 0
    )
    if whole > 0:
        for i in range(whole):
            batch = part * whole + i
            pa = A + (batch * M + m[:, None]) * K + kk[None, :]
            if TRANSPOSED:
                pb = B + (batch * N + n[None, :]) * K + kk[:, None]
            else:
                pb = B + (batch * K + kk[:, None]) * N + n[None, :]
            for j in tl.range(0, steps, loop_unroll_factor=UNROLL):
                acc = tl.dot(tl.load(pa), tl.load(pb), acc=acc, input_precision="ieee")
                pa += BK
                pb += BK * (1 if TRANSPOSED else N)
    if whole * SPLIT < BATCH:
        first: tl.constexpr = whole * SPLIT * steps
        rest: tl.constexpr = BATCH * steps - first
        for j in tl.range(
            first + part * rest // SPLIT, first + (part + 1) * rest // SPLIT
        ):
            batch = j // steps
            k = (j % steps) * BK + kk
            pa = A + (batch * M + m[:, None]) * K + k[None, :]
            if TRANSPOSED:
                pb = B + (batch * N + n[None, :]) * K + k[:, None]
            else:
                pb = B + (j * BK + kk[:, None]) * N + n[None, :]
            acc = tl.dot(tl.load(pa), tl.load(pb), acc=acc, input_precision="ieee")
    idx = m[:, None] * N + n[None, :]
    if SPLIT == 1:
        acc *= alpha
        if beta != 0.0:
            acc += beta * tl.load(Bias + idx).to(tl.float32)
    tl.store(Out + part * M * N + idx, acc)


def _aligned_addbmm(bias, a, b, alpha, beta):
    batch, m, k = a.shape
    n = b.size(2)
    # Five partitions expose 80 workgroups for a 4x4 output grid. Cap
    # partial storage and keep it in FP32 until the final conversion.
    transpose = a.dtype != torch.float32
    split = (
        5 if batch >= 5 and (m * n <= 2048**2 or transpose and m * n <= 4096**2) else 1
    )
    stages = 1 if transpose and split > 1 and 1024**2 < m * n <= 2048**2 else 2
    if transpose:
        b = transpose_batch(b)
    tile = 256 if transpose else 128
    out = a.new_empty((m, n))
    dst = out if split == 1 else a.new_empty((split, m, n), dtype=torch.float32)
    grid = ((m // tile) * (n // tile), split)
    _aligned_sum[grid](
        a,
        b,
        bias,
        dst,
        float(alpha),
        float(beta),
        m,
        n,
        k,
        batch,
        tile,
        tile,
        32,
        2,
        split,
        transpose,
        2,
        num_warps=8,
        num_stages=stages,
    )
    if split > 1:
        _reduce_batch[(m * n // 1024,)](
            dst, bias, out, float(alpha), float(beta), split, m * n, 1024, num_warps=4
        )
    return out


def _forward(bias, a, b, alpha, beta):
    _, m, k = a.shape
    n = b.size(2)
    if (
        a.is_cuda
        and m <= 512
        and n <= 512
        and m % 32 == 0
        and n % 32 == 0
        and k % 128 == 0
    ):
        return _small_addbmm(bias, a, b, alpha, beta)
    # Aligned tiles need no boundary mask. Limit the optional transpose
    # to 512 MiB. Other inputs use the existing masked kernel.
    if (
        a.is_cuda
        and min(m, n, k) >= 1024
        and m % 512 == 0
        and n % 256 == 0
        and k % 64 == 0
        and (a.dtype == torch.float32 or b.numel() * b.element_size() <= 512 * 1024**2)
    ):
        with torch_device_fn.device(a.device):
            return _aligned_addbmm(bias, a, b, alpha, beta)
    return sum_mm_epilogue(bias, a, b, alpha, beta, False)


class _Addbmm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bias, a, b, beta, alpha):
        ctx.save_for_backward(a, b)
        ctx.beta, ctx.alpha = beta, alpha
        return _forward(bias, a, b, alpha, beta)

    @staticmethod
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        grads = addbmm_backward(
            grad,
            a,
            b,
            beta=ctx.beta,
            alpha=ctx.alpha,
            needs_input_grad=ctx.needs_input_grad[:3],
        )
        return (*grads, None, None)


def addbmm(bias, batch1, batch2, beta=1.0, alpha=1.0):
    if not (
        batch1.ndim == batch2.ndim == 3
        and batch1.shape[0] == batch2.shape[0]
        and batch1.shape[2] == batch2.shape[1]
        and bias.shape == (batch1.shape[1], batch2.shape[2])
        and batch1.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and all(
            t.dtype == batch1.dtype
            and t.device == batch1.device
            and t.is_contiguous()
            and 0 < t.numel() < 2**31
            for t in (bias, batch1, batch2)
        )
    ):
        return _generic_addbmm(bias, batch1, batch2, beta=beta, alpha=alpha)
    logger.debug("GEMS_HYGON ADDBMM")
    if torch.is_grad_enabled() and (
        bias.requires_grad or batch1.requires_grad or batch2.requires_grad
    ):
        return _Addbmm.apply(bias, batch1, batch2, beta, alpha)
    return _forward(bias, batch1, batch2, alpha, beta)
