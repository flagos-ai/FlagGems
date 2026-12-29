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

"""int8 x int8 -> int32 GEMM for the Kunlunxin XPU3 (P800 / kl3) backend.

Why this backend needs its own implementation
---------------------------------------------
``flag_gems.ops.int_mm`` lowers to ``tl.dot`` with int8 operands and an int32
accumulator.  On XPU3 that form is unusable; measured on 2026-12-14 with
torch 2.9.0+cu129 / torch_xmlir / Triton 3.6-XPU:

* int8 ``tl.dot`` (B as ``(K, N)`` or ``(N, K)`` + ``tl.trans``, any tile size)
  raises status 700 (illegal memory access) at launch.
* int8 ``tl.dot`` with an fp32 accumulator is rejected by the front end
  (operand/accumulator dtype mismatch), so there is no int8 MMA path at all.
* converting a ``tl.dot`` result to an integer inside the same kernel either
  faults (int32 store) or silently miscompiles (int -> float round trip),
  so no exact int32 epilogue can live in the dot kernel.
* fp16 operands with an fp32 accumulator is the only ``tl.dot`` form XPU3
  executes, at ~81 TFLOPS versus ~226 TOPS for the native int8 kernel.

Strategy
--------
int8 values are exact in fp16 (|v| <= 128 < 2**11) and every product is at most
128 * 128 == 2**14, so an fp32 partial sum is exact for as long as it stays
below 2**24.  The GEMM therefore

1. runs as fp16 x fp16 -> fp32 over *K chunks of at most 1024* elements
   (1024 * 2**14 == 2**24, so every partial sum is exactly representable for
   all possible int8 inputs, not merely for typical ones),
2. writes each chunk's fp32 partial matrix to a scratch buffer, and
3. folds the chunks into int32 in a separate elementwise kernel, where the
   fp32 -> int32 cast (exact, |partial| <= 2**24) and the two's-complement
   wrap-around of a native int32 accumulation happen naturally.

The fold is unrolled over chunks for ``K <= _MAX_CHUNKS * _CHUNK_K`` (one pass,
no atomics).  Longer K is processed one chunk at a time with an atomic int32
fold, which keeps the scratch buffer at a single ``M x N`` partial and avoids
the unroll limit of the XPU3 compiler.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# 2**24 // (128 * 128) == 1024: the longest K span whose fp32 partial sum stays
# exactly representable for any int8 input.
_CHUNK_K = 1024
# Number of chunks folded by a single unrolled reduction pass.  XPU3 cannot
# lower a runtime-bounded reduction loop inside one program
# (TritonXPUUnrollControl -> OutOfResources), so longer K takes the
# chunk-serial atomic path instead.
_MAX_CHUNKS = 16
_IO_BLOCK_SIZE = 256
_FOLD_BLOCK = 4096
_FOLD_WARPS = 8


@libentry()
@triton.jit
def _int_mm_dot_kernel(
    a_ptr,
    b_ptr,
    part_ptr,
    M,
    N,
    K,
    chunk_base,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    CHUNK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    local_chunk = tl.program_id(1)
    chunk = chunk_base + local_chunk

    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    k_begin = chunk * CHUNK_K
    k_end = tl.minimum(k_begin + CHUNK_K, K)

    a_block = tl.make_block_ptr(
        base=a_ptr,
        shape=(M, K),
        strides=(stride_am, stride_ak),
        offsets=(pid_m * BLOCK_M, k_begin),
        block_shape=(BLOCK_M, BLOCK_K),
        order=(1, 0),
    )
    b_block = tl.make_block_ptr(
        base=b_ptr,
        shape=(K, N),
        strides=(stride_bk, stride_bn),
        offsets=(k_begin, pid_n * BLOCK_N),
        block_shape=(BLOCK_K, BLOCK_N),
        order=(1, 0),
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(k_end - k_begin, BLOCK_K)):
        a = tl.load(a_block, boundary_check=(0, 1), padding_option="zero")
        b = tl.load(b_block, boundary_check=(0, 1), padding_option="zero")
        acc = tl.dot(a.to(tl.float16), b.to(tl.float16), acc)
        a_block = tl.advance(a_block, (0, BLOCK_K))
        b_block = tl.advance(b_block, (BLOCK_K, 0))

    part_block = tl.make_block_ptr(
        base=part_ptr + local_chunk.to(tl.int64) * M * N,
        shape=(M, N),
        strides=(N, 1),
        offsets=(pid_m * BLOCK_M, pid_n * BLOCK_N),
        block_shape=(BLOCK_M, BLOCK_N),
        order=(1, 0),
    )
    tl.store(part_block, acc, boundary_check=(0, 1))


@libentry()
@triton.jit
def _int_mm_fold_kernel(
    part_ptr,
    out_ptr,
    numel,
    NUM_CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    """Fold the per-chunk fp32 partial sums into int32 (two's-complement wrap).

    The predicated form vectorises badly on XPU3 (measured 2.94 ms against
    0.08 ms for the same 512x4096 partial matrix), so the whole-block case gets
    its own mask-free branch.
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.int32)
    if EVEN:
        for chunk in tl.static_range(NUM_CHUNKS):
            # chunk * numel stays below 2**31 (guarded on the host side).
            acc += tl.load(part_ptr + chunk * numel + offs).to(tl.int32)
        tl.store(out_ptr + offs, acc)
    else:
        mask = offs < numel
        for chunk in tl.static_range(NUM_CHUNKS):
            partial = tl.load(part_ptr + chunk * numel + offs, mask=mask, other=0.0)
            acc += partial.to(tl.int32)
        tl.store(out_ptr + offs, acc, mask=mask)


@libentry()
@triton.jit
def _int_mm_fold_atomic_kernel(
    part_ptr,
    out_ptr,
    numel,
    BLOCK: tl.constexpr,
):
    """Fold one fp32 partial matrix into int32; the caller zeroes ``out`` first."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    offs64 = offs.to(tl.int64)
    partial = tl.load(part_ptr + offs64, mask=mask, other=0.0)
    tl.atomic_add(out_ptr + offs64, partial.to(tl.int32), mask=mask)


@libentry()
@triton.jit
def _int_mm_zero_kernel(
    out_ptr,
    numel,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    tl.store(out_ptr + offs.to(tl.int64), tl.zeros((BLOCK,), dtype=tl.int32), mask=mask)


@libentry()
@triton.jit
def _int_mm_copy_kernel(
    src_ptr,
    out_ptr,
    N,
    stride_om,
    stride_on,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = (tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    mask = cols < N
    values = tl.load(src_ptr + row * N + cols, mask=mask)
    tl.store(out_ptr + row * stride_om + cols * stride_on, values, mask=mask)


def _check_inputs(mat1, mat2):
    if mat1.ndim != 2:
        raise RuntimeError("_int_mm: self must be a matrix")
    if mat2.ndim != 2:
        raise RuntimeError("_int_mm: mat2 must be a matrix")
    if mat1.dtype != torch.int8 or mat2.dtype != torch.int8:
        raise RuntimeError(
            "_int_mm: expected both inputs to have dtype torch.int8, "
            f"but got {mat1.dtype} and {mat2.dtype}"
        )
    if mat1.device != mat2.device:
        raise RuntimeError("_int_mm: self and mat2 must be on the same device")
    if mat1.shape[1] != mat2.shape[0]:
        raise RuntimeError(
            "_int_mm: mat1 and mat2 shapes cannot be multiplied "
            f"({mat1.shape[0]}x{mat1.shape[1]} and "
            f"{mat2.shape[0]}x{mat2.shape[1]})"
        )


def _check_out(mat1, mat2, out):
    expected_shape = (mat1.shape[0], mat2.shape[1])
    if out.dtype != torch.int32:
        raise RuntimeError(
            "_int_mm.out: expected out to have dtype torch.int32, "
            f"but got {out.dtype}"
        )
    if out.shape != expected_shape:
        raise RuntimeError(
            f"_int_mm.out: expected out shape {expected_shape}, "
            f"but got {tuple(out.shape)}"
        )
    if out.device != mat1.device:
        raise RuntimeError("_int_mm.out: out must be on the same device as the inputs")


def _as_row_major(mat):
    # tl.make_block_ptr needs a unit innermost stride and no zero strides; this
    # covers the transposed / sliced / expanded layouts.
    if mat.stride(1) != 1 or 0 in mat.stride():
        return mat.contiguous()
    return mat


def _pick_config(M):
    """Tile sizes per M bucket; tuned on P800, 2026-12-14.

    Ranked with device-event timing (``triton.testing.do_bench``) over
    (1, 4096, 4096), (16, 4096, 4096), (64, 4096, 4096), (192, 1024, 1024) and
    (512, 4096, 4096); BM=256 wins once the problem is compute bound.
    """
    if M >= 256:
        return 256, 256, 128, 8
    if M >= 64:
        return 64, 128, 128, 8
    return 16, 128, 256, 4


def _run_dot(mat1, mat2, partials, M, N, K, num_chunks, chunk_base):
    block_m, block_n, block_k, num_warps = _pick_config(M)
    grid = (
        triton.cdiv(M, block_m) * triton.cdiv(N, block_n),
        num_chunks,
    )
    _int_mm_dot_kernel[grid](
        mat1,
        mat2,
        partials,
        M,
        N,
        K,
        chunk_base,
        mat1.stride(0),
        mat1.stride(1),
        mat2.stride(0),
        mat2.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=8,
        CHUNK_K=_CHUNK_K,
        num_warps=num_warps,
    )


def _launch_split_k(mat1, mat2, kernel_out, M, N, K, num_chunks):
    numel = M * N
    # The unrolled fold addresses the scratch with 32-bit offsets.
    if num_chunks <= _MAX_CHUNKS and num_chunks * numel < 2**31:
        partials = torch.empty(
            (num_chunks, M, N), dtype=torch.float32, device=mat1.device
        )
        _run_dot(mat1, mat2, partials, M, N, K, num_chunks, 0)
        _int_mm_fold_kernel[(triton.cdiv(numel, _FOLD_BLOCK),)](
            partials,
            kernel_out,
            numel,
            NUM_CHUNKS=num_chunks,
            BLOCK=_FOLD_BLOCK,
            EVEN=numel % _FOLD_BLOCK == 0,
            num_warps=_FOLD_WARPS,
        )
        return

    # Long K: fold one chunk at a time so the scratch stays a single M x N tile
    # and the reduction never exceeds the unroll budget.
    partials = torch.empty((1, M, N), dtype=torch.float32, device=mat1.device)
    _int_mm_zero_kernel[(triton.cdiv(numel, _IO_BLOCK_SIZE),)](
        kernel_out, numel, BLOCK=_IO_BLOCK_SIZE
    )
    for chunk in range(num_chunks):
        _run_dot(mat1, mat2, partials, M, N, K, 1, chunk)
        _int_mm_fold_atomic_kernel[(triton.cdiv(numel, _IO_BLOCK_SIZE),)](
            partials, kernel_out, numel, BLOCK=_IO_BLOCK_SIZE
        )


def _int_mm_impl(mat1, mat2, out=None):
    _check_inputs(mat1, mat2)
    M, K = mat1.shape
    N = mat2.shape[1]

    if out is None:
        out = torch.empty((M, N), dtype=torch.int32, device=mat1.device)
    else:
        _check_out(mat1, mat2, out)

    if M == 0 or N == 0:
        return out

    kernel_out = out
    if not out.is_contiguous():
        kernel_out = torch.empty((M, N), dtype=torch.int32, device=mat1.device)

    with torch_device_fn.device(mat1.device):
        if K == 0:
            numel = M * N
            _int_mm_zero_kernel[(triton.cdiv(numel, _IO_BLOCK_SIZE),)](
                kernel_out, numel, BLOCK=_IO_BLOCK_SIZE
            )
        else:
            _launch_split_k(
                _as_row_major(mat1),
                _as_row_major(mat2),
                kernel_out,
                M,
                N,
                K,
                triton.cdiv(K, _CHUNK_K),
            )
        if kernel_out is not out:
            _int_mm_copy_kernel[(M, triton.cdiv(N, _IO_BLOCK_SIZE))](
                kernel_out,
                out,
                N,
                out.stride(0),
                out.stride(1),
                BLOCK_N=_IO_BLOCK_SIZE,
            )
    return out


def int_mm(self, mat2):
    logger.debug("GEMS_KUNLUNXIN INT_MM")
    return _int_mm_impl(self, mat2)


def int_mm_out(self, mat2, *, out):
    logger.debug("GEMS_KUNLUNXIN INT_MM_OUT")
    return _int_mm_impl(self, mat2, out=out)


__all__ = ["int_mm", "int_mm_out"]
