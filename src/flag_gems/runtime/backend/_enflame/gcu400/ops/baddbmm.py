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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .bmm import (
    _16BIT_TILE_LADDER,
    _DSM_HARD_LIMIT_BYTES,
    _MIN_PROGRAMS_PER_TILE,
    _SAFE_FALLBACK_CONFIG,
    _clamp_tile,
    _fit_num_stages,
    _select_gemm_config,
)
from .mul import mul
from .sum import sum_dim_non_inner_kernel
from .sum_to_size import (
    sum_to_size,
    sum_to_size_merge_kernel,
    sum_to_size_partial_kernel,
)

logger = logging.getLogger(__name__)

_KERNEL_LAUNCH_RUNNERS = {}


def _cached_kernel_launch(kernel_entry, all_args, options, grid, num_tensors=4):
    # Replays the resolved CompiledKernel runner; the plan key covers tensor
    # dtype/alignment and all scalar/constexpr/option values.
    key = [id(kernel_entry), torch_device_fn.current_device()]
    for tensor in all_args[:num_tensors]:
        key.append(tensor.dtype)
        key.append(tensor.data_ptr() % 16 == 0)
    key.extend(all_args[num_tensors:])
    key.extend(options)
    key = tuple(key)
    runner = _KERNEL_LAUNCH_RUNNERS.get(key)
    if runner is None:
        result = kernel_entry.run(*all_args, grid=grid, warmup=False, **dict(options))
        compiled = result[0] if isinstance(result, tuple) else result
        if not hasattr(compiled, "run"):
            return
        runner = compiled[grid + (1, 1)]
        _KERNEL_LAUNCH_RUNNERS[key] = runner
    runner(*all_args)


# ---------------------------------------------------------------------------
# Every shape runs the Triton GEMM below: the operator must stay a Triton
# implementation on this backend, so there is no vendor-kernel fallback.  The
# tile selection is shared with bmm.py (single source of truth for the GEMM
# core), and large problems rely on that table's software pipeline.
# ---------------------------------------------------------------------------

# baddbmm's bias epilogue costs one extra accumulator-sized local buffer on top
# of the fp32 accumulator, so this kernel needs roughly twice the local budget
# the bmm.py tile table was sized for.  Measured on (16,4096,4096,4096) fp16
# with the shared wide tile (512,256,64): the compiler reports
# "required total:1146880" (= 2 * 512*256*4 + one 96KiB staged A/B tile)
# against the 917504 B pool, i.e. exactly the doubled accumulator plus one
# stage.  Every launch then fell back to the 64x64 retry tile, and at
# (B=16, M=N=4096) that retry needs 16 * 64 * 64 = 65536 programs -- one over
# the hardware grid.x limit -- so the operator failed instead of just running
# slower.
_ACC_BYTES = 4

# The bias epilogue needs a second accumulator buffer, so this ladder trades K depth for pipeline stages.
_BADDBMM_16BIT_LADDER = (
    (256, 128, 256, 2),
    (128, 256, 256, 2),
    (256, 128, 256, 2),
    (128, 256, 512, 2),
    (128, 128, 256, 2),
    (64, 64, 512, 4),
)


def _tile_fits(block_m, block_n, block_k):
    """Does a tile fit the DSM pool next to baddbmm's two accumulator-sized
    local buffers (the fp32 accumulator and the bias tile)?"""
    return (
        2 * block_m * block_n * _ACC_BYTES + (block_m * block_k + block_k * block_n) * 2
        <= _DSM_HARD_LIMIT_BYTES
    )


def _baddbmm_stages(block_m, block_n, block_k, max_stages=4):
    """Largest pipeline depth whose staged A/B tiles still fit next to those two
    accumulator-sized buffers."""
    acc = block_m * block_n * _ACC_BYTES
    for stages in range(max_stages, 0, -1):
        staged = (block_m * block_k + block_k * block_n) * 2 * stages
        if 2 * acc + staged <= _DSM_HARD_LIMIT_BYTES:
            return stages
    return 1


def _select_baddbmm_config(Batch, M, N, K, dtype):
    # baddbmm shares the batched GEMM core with bmm and only adds a stride-based
    # bias epilogue, so the tile table lives in bmm.py (single source of truth).
    # That table also clamps every tile to the problem dimensions and fits the
    # software pipeline into the DSM budget, which is what used to make the
    # N == 1 accuracy cases fail to compile.
    # The bias epilogue's second accumulator buffer caps the pipeline depth of bmm's deep-K tile.
    if dtype in (torch.float16, torch.bfloat16) and not (
        K < 128 or (M <= 512 and N <= 512 and K <= 512)
    ):
        for cand_m, cand_n, cand_k, cand_warps in _BADDBMM_16BIT_LADDER:
            cand_m = _clamp_tile(M, cand_m)
            cand_n = _clamp_tile(N, cand_n)
            cand_k = _clamp_tile(K, cand_k, floor=16)
            if not _tile_fits(cand_m, cand_n, cand_k):
                continue
            programs = Batch * triton.cdiv(M, cand_m) * triton.cdiv(N, cand_n)
            if programs < _MIN_PROGRAMS_PER_TILE:
                continue
            num_stages = _baddbmm_stages(cand_m, cand_n, cand_k)
            even = M % cand_m == 0 and N % cand_n == 0 and K % cand_k == 0
            return cand_m, cand_n, cand_k, cand_warps, num_stages, even
    config = _select_gemm_config(Batch, M, N, K, dtype)
    block_m, block_n, block_k, num_warps, num_stages, even = config
    # Tall-K shapes with a tiny program count otherwise loop hundreds of latency-bound K
    # iterations; deepen BLOCK_K to 512 (symmetric tile only: asymmetric BLOCK_K in [128,512) miscompiles).
    programs = Batch * triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
    if block_k < 512 and K > 512 and programs < 48 and block_m == block_n:
        deep_k = _clamp_tile(K, 512, floor=16)
        block_k = deep_k
        if dtype in (torch.float16, torch.bfloat16):
            num_stages = _baddbmm_stages(block_m, block_n, block_k)
        else:
            num_stages = _fit_num_stages(block_m, block_n, block_k, 4, num_stages)
        even = M % block_m == 0 and N % block_n == 0 and K % block_k == 0
        config = (block_m, block_n, block_k, num_warps, num_stages, even)
    if dtype not in (torch.float16, torch.bfloat16) or _tile_fits(
        block_m, block_n, block_k
    ):
        return config
    # The wide 16-bit tile does not fit this kernel's local budget: walk the
    # shared ladder down to the first tile that does.  The bias tile shrinks
    # with the output tile, so (256,256,*) fits where (512,256,*) does not.
    for cand_m, cand_n, cand_k, cand_warps in _16BIT_TILE_LADDER:
        cand_m = _clamp_tile(M, cand_m)
        cand_n = _clamp_tile(N, cand_n)
        cand_k = _clamp_tile(K, cand_k, floor=16)
        if not _tile_fits(cand_m, cand_n, cand_k):
            continue
        num_stages = _baddbmm_stages(cand_m, cand_n, cand_k)
        even = M % cand_m == 0 and N % cand_n == 0 and K % cand_k == 0
        return cand_m, cand_n, cand_k, cand_warps, num_stages, even
    return config


@libentry()
@triton.jit(do_not_specialize=["alpha", "beta"])
def baddbmm_kernel(
    A,
    B,
    C,
    bias,
    C2,
    C3,
    alpha,
    beta,
    Batch,
    M,
    N,
    K,
    stride_ab: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bb: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cb: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    stride_bias_b: tl.constexpr,
    stride_bias_m: tl.constexpr,
    stride_bias_n: tl.constexpr,
    stride_c2b: tl.constexpr,
    stride_c2m: tl.constexpr,
    stride_c2n: tl.constexpr,
    dot_out_dtype: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    EVEN_B: tl.constexpr,
    FUSE_BWD: tl.constexpr,
    BIAS_BLOCK_I: tl.constexpr,
    BIAS_BLOCK_K: tl.constexpr,
    EVEN_BIAS: tl.constexpr,
):
    pid = tl.program_id(0)
    if FUSE_BWD:
        n_bias = tl.cdiv(K, BIAS_BLOCK_K)
        fa_grid_m = tl.cdiv(M, BLOCK_M)
        fa_grid_n = tl.cdiv(N, BLOCK_N)
        fa_tiles = fa_grid_m * fa_grid_n
        fa_tiles_batch = Batch * fa_tiles
        fb_m = N
        fb_n = K
        fb_k = M
        fb_grid_m = tl.cdiv(fb_m, BLOCK_M)
        fb_grid_n = tl.cdiv(fb_n, BLOCK_N)
        fb_tiles = fb_grid_m * fb_grid_n
        fb_tiles_batch = Batch * fb_tiles
        if pid < n_bias:
            bi_pid = pid
            bi_rows = Batch * M
            bi_col_start = bi_pid * BIAS_BLOCK_K
            bi_bp = tl.make_block_ptr(
                base=A,
                shape=(bi_rows, K),
                strides=(K, 1),
                offsets=(0, bi_col_start),
                block_shape=(BIAS_BLOCK_I, BIAS_BLOCK_K),
                order=(1, 0),
            )
            bi_acc = tl.zeros([BIAS_BLOCK_K], dtype=tl.float32)
            if EVEN_BIAS:
                for bi_r in range(0, bi_rows, BIAS_BLOCK_I):
                    bi_x = tl.load(bi_bp).to(tl.float32)
                    bi_acc += tl.sum(bi_x, axis=0)
                    bi_bp = tl.advance(bi_bp, (BIAS_BLOCK_I, 0))
            else:
                for bi_r in range(0, bi_rows, BIAS_BLOCK_I):
                    bi_x = tl.load(
                        bi_bp, boundary_check=(0, 1), padding_option="zero"
                    ).to(tl.float32)
                    bi_acc += tl.sum(bi_x, axis=0)
                    bi_bp = tl.advance(bi_bp, (BIAS_BLOCK_I, 0))
            bi_cols = bi_col_start + tl.arange(0, BIAS_BLOCK_K)
            tl.store(
                C3 + bi_cols,
                bi_acc.to(C3.dtype.element_ty),
                mask=bi_cols < K,
            )
        elif pid < n_bias + fa_tiles_batch:
            fa_pid = pid - n_bias
            fa_pid_b = fa_pid // fa_tiles
            fa_pid_mn = fa_pid % fa_tiles
            fa_width = GROUP_M * fa_grid_n
            fa_group_id = fa_pid_mn // fa_width
            fa_group_size = min(fa_grid_m - fa_group_id * GROUP_M, GROUP_M)
            fa_pid_m = fa_group_id * GROUP_M + (fa_pid_mn % fa_group_size)
            fa_pid_n = (fa_pid_mn % fa_width) // fa_group_size
            fa_a_bp = tl.make_block_ptr(
                base=A + fa_pid_b * stride_ab,
                shape=(M, K),
                strides=(stride_am, stride_ak),
                offsets=(fa_pid_m * BLOCK_M, 0),
                block_shape=(BLOCK_M, BLOCK_K),
                order=(1, 0),
            )
            fa_b_bp = tl.make_block_ptr(
                base=B + fa_pid_b * stride_bb,
                shape=(K, N),
                strides=(stride_bk, stride_bn),
                offsets=(0, fa_pid_n * BLOCK_N),
                block_shape=(BLOCK_K, BLOCK_N),
                order=(0, 1),
            )
            fa_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=dot_out_dtype)
            if EVEN:
                for fa_k in range(0, tl.cdiv(K, BLOCK_K)):
                    fa_a = tl.load(fa_a_bp)
                    fa_b = tl.load(fa_b_bp)
                    fa_acc = tl.dot(
                        fa_a, fa_b, fa_acc, out_dtype=dot_out_dtype, allow_tf32=False
                    )
                    tl.debug_barrier()
                    fa_a_bp = tl.advance(fa_a_bp, (0, BLOCK_K))
                    fa_b_bp = tl.advance(fa_b_bp, (BLOCK_K, 0))
            else:
                for fa_k in range(0, tl.cdiv(K, BLOCK_K)):
                    fa_a = tl.load(
                        fa_a_bp, boundary_check=(0, 1), padding_option="zero"
                    )
                    fa_b = tl.load(
                        fa_b_bp, boundary_check=(0, 1), padding_option="zero"
                    )
                    fa_acc = tl.dot(
                        fa_a, fa_b, fa_acc, out_dtype=dot_out_dtype, allow_tf32=False
                    )
                    tl.debug_barrier()
                    fa_a_bp = tl.advance(fa_a_bp, (0, BLOCK_K))
                    fa_b_bp = tl.advance(fa_b_bp, (BLOCK_K, 0))
            fa_offs_m = fa_pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            fa_offs_n = fa_pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            fa_c_ptrs = (
                C
                + fa_pid_b * stride_cb
                + fa_offs_m[:, None] * stride_cm
                + fa_offs_n[None, :] * stride_cn
            )
            if EVEN:
                tl.store(fa_c_ptrs, (fa_acc * alpha).to(C.dtype.element_ty))
            else:
                fa_mask = (fa_offs_m[:, None] < M) & (fa_offs_n[None, :] < N)
                tl.store(
                    fa_c_ptrs, (fa_acc * alpha).to(C.dtype.element_ty), mask=fa_mask
                )
        elif pid < n_bias + fa_tiles_batch + fb_tiles_batch:
            fb_pid = pid - n_bias - fa_tiles_batch
            fb_pid_b = fb_pid // fb_tiles
            fb_pid_mn = fb_pid % fb_tiles
            fb_width = GROUP_M * fb_grid_n
            fb_group_id = fb_pid_mn // fb_width
            fb_group_size = min(fb_grid_m - fb_group_id * GROUP_M, GROUP_M)
            fb_pid_m = fb_group_id * GROUP_M + (fb_pid_mn % fb_group_size)
            fb_pid_n = (fb_pid_mn % fb_width) // fb_group_size
            fb_a_bp = tl.make_block_ptr(
                base=bias + fb_pid_b * stride_bias_b,
                shape=(fb_m, fb_k),
                strides=(stride_bias_m, stride_bias_n),
                offsets=(fb_pid_m * BLOCK_M, 0),
                block_shape=(BLOCK_M, BLOCK_K),
                order=(0, 1),
            )
            fb_b_bp = tl.make_block_ptr(
                base=A + fb_pid_b * stride_ab,
                shape=(fb_k, fb_n),
                strides=(stride_am, stride_ak),
                offsets=(0, fb_pid_n * BLOCK_N),
                block_shape=(BLOCK_K, BLOCK_N),
                order=(1, 0),
            )
            fb_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=dot_out_dtype)
            if EVEN_B:
                for fb_kk in range(0, tl.cdiv(fb_k, BLOCK_K)):
                    fb_a = tl.load(fb_a_bp)
                    fb_b = tl.load(fb_b_bp)
                    fb_acc = tl.dot(
                        fb_a, fb_b, fb_acc, out_dtype=dot_out_dtype, allow_tf32=False
                    )
                    tl.debug_barrier()
                    fb_a_bp = tl.advance(fb_a_bp, (0, BLOCK_K))
                    fb_b_bp = tl.advance(fb_b_bp, (BLOCK_K, 0))
            else:
                for fb_kk in range(0, tl.cdiv(fb_k, BLOCK_K)):
                    fb_a = tl.load(
                        fb_a_bp, boundary_check=(0, 1), padding_option="zero"
                    )
                    fb_b = tl.load(
                        fb_b_bp, boundary_check=(0, 1), padding_option="zero"
                    )
                    fb_acc = tl.dot(
                        fb_a, fb_b, fb_acc, out_dtype=dot_out_dtype, allow_tf32=False
                    )
                    tl.debug_barrier()
                    fb_a_bp = tl.advance(fb_a_bp, (0, BLOCK_K))
                    fb_b_bp = tl.advance(fb_b_bp, (BLOCK_K, 0))
            fb_offs_m = fb_pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            fb_offs_n = fb_pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            fb_c_ptrs = (
                C2
                + fb_pid_b * stride_c2b
                + fb_offs_m[:, None] * stride_c2m
                + fb_offs_n[None, :] * stride_c2n
            )
            if EVEN_B:
                tl.store(fb_c_ptrs, (fb_acc * alpha).to(C2.dtype.element_ty))
            else:
                fb_mask = (fb_offs_m[:, None] < fb_m) & (fb_offs_n[None, :] < fb_n)
                tl.store(
                    fb_c_ptrs,
                    (fb_acc * alpha).to(C2.dtype.element_ty),
                    mask=fb_mask,
                )
    else:
        grid_m = tl.cdiv(M, BLOCK_M)
        grid_n = tl.cdiv(N, BLOCK_N)
        tiles_per_batch = grid_m * grid_n

        pid_b = pid // tiles_per_batch
        pid_mn = pid % tiles_per_batch

        width = GROUP_M * grid_n
        group_id = pid_mn // width
        group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
        pid_m = group_id * GROUP_M + (pid_mn % group_size)
        pid_n = (pid_mn % width) // group_size

        a_bp = tl.make_block_ptr(
            base=A + pid_b * stride_ab,
            shape=(M, K),
            strides=(stride_am, stride_ak),
            offsets=(pid_m * BLOCK_M, 0),
            block_shape=(BLOCK_M, BLOCK_K),
            order=(1, 0),
        )
        b_bp = tl.make_block_ptr(
            base=B + pid_b * stride_bb,
            shape=(K, N),
            strides=(stride_bk, stride_bn),
            offsets=(0, pid_n * BLOCK_N),
            block_shape=(BLOCK_K, BLOCK_N),
            order=(1, 0),
        )

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=dot_out_dtype)
        # EVEN is a compile-time constant, so the compiler statically trims it to a single loop,
        # avoiding a runtime branch interrupting the tl.dot pipeline (a runtime branch degrades dot to scalar compute).
        if EVEN:
            for k in range(0, tl.cdiv(K, BLOCK_K)):
                a = tl.load(a_bp)
                b = tl.load(b_bp)
                acc = tl.dot(a, b, acc, out_dtype=dot_out_dtype, allow_tf32=False)
                tl.debug_barrier()
                a_bp = tl.advance(a_bp, (0, BLOCK_K))
                b_bp = tl.advance(b_bp, (BLOCK_K, 0))
        else:
            for k in range(0, tl.cdiv(K, BLOCK_K)):
                a = tl.load(a_bp, boundary_check=(0, 1), padding_option="zero")
                b = tl.load(b_bp, boundary_check=(0, 1), padding_option="zero")
                acc = tl.dot(a, b, acc, out_dtype=dot_out_dtype, allow_tf32=False)
                tl.debug_barrier()
                a_bp = tl.advance(a_bp, (0, BLOCK_K))
                b_bp = tl.advance(b_bp, (BLOCK_K, 0))

        offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        c_ptrs = (
            C
            + pid_b * stride_cb
            + offs_cm[:, None] * stride_cm
            + offs_cn[None, :] * stride_cn
        )
        # bias participates in the epilogue with its original stride (0-stride is broadcast), avoiding broadcast_to+
        # contiguous full materialization of a whole (B,M,N) copy.
        if HAS_BIAS:
            bias_ptrs = (
                bias
                + pid_b * stride_bias_b
                + offs_cm[:, None] * stride_bias_m
                + offs_cn[None, :] * stride_bias_n
            )
            if EVEN:
                bi = tl.load(bias_ptrs)
                out = acc * alpha + bi * beta
                tl.store(c_ptrs, out.to(C.dtype.element_ty))
            else:
                c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
                bi = tl.load(bias_ptrs, mask=c_mask, other=0.0)
                out = acc * alpha + bi * beta
                tl.store(c_ptrs, out.to(C.dtype.element_ty), mask=c_mask)
        else:
            if EVEN:
                tl.store(c_ptrs, (acc * alpha).to(C.dtype.element_ty))
            else:
                c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
                tl.store(c_ptrs, (acc * alpha).to(C.dtype.element_ty), mask=c_mask)


@triton.jit(do_not_specialize=["beta"])
def baddbmm_bias_only_kernel(
    C,
    bias,
    beta,
    n_elements,
    M,
    N,
    stride_cb: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    stride_bias_b: tl.constexpr,
    stride_bias_m: tl.constexpr,
    stride_bias_n: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # K == 0 leaves the result exactly beta * bias; write it with a plain
    # elementwise pass, since the GEMM epilogue drops stores on a zero-trip K loop.
    pid = tl.program_id(0)
    num_ctas = tl.num_programs(0)
    n_tiles = tl.cdiv(n_elements, BLOCK)
    for tile in range(pid, n_tiles, num_ctas):
        idx = tile * BLOCK + tl.arange(0, BLOCK)
        mask = idx < n_elements
        b_n = idx % N
        rows = idx // N
        b_m = rows % M
        b_b = rows // M
        c_off = b_b * stride_cb + b_m * stride_cm + b_n * stride_cn
        bias_off = b_b * stride_bias_b + b_m * stride_bias_m + b_n * stride_bias_n
        bi = tl.load(bias + bias_off, mask=mask, other=0.0)
        tl.store(C + c_off, (bi * beta).to(C.dtype.element_ty), mask=mask)


def _launch_bias_only(out, bbias, beta):
    n = out.numel()
    block = min(1024, max(2, triton.next_power_of_2(n)))
    grid = (min(24, triton.cdiv(n, block)),)
    with torch_device_fn.device(out.device):
        baddbmm_bias_only_kernel[grid](
            out,
            bbias,
            beta,
            n,
            out.shape[1],
            out.shape[2],
            out.stride(0),
            out.stride(1),
            out.stride(2),
            bbias.stride(0),
            bbias.stride(1),
            bbias.stride(2),
            BLOCK=block,
            num_warps=4,
        )


def _launch_baddbmm(A, B, bias, out, Batch, M, N, K, alpha, beta):
    # Centralize config dispatch and kernel launch, shared by baddbmm / baddbmm_out.
    if out.numel() == 0:
        return
    if K == 0:
        if bias.dim() == 3 and bias.shape == (Batch, M, N):
            bbias = bias
        else:
            bbias = bias.broadcast_to((Batch, M, N))
        _launch_bias_only(out, bbias, beta)
        return
    block_m, block_n, block_k, num_warps, num_stages, even = _select_baddbmm_config(
        Batch, M, N, K, A.dtype
    )
    if bias.dim() == 3 and bias.shape == (Batch, M, N):
        bbias = bias
    else:
        # bias keeps its own strides (0 strides for broadcast), so no (B, M, N)
        # materialization is needed.
        bbias = bias.broadcast_to((Batch, M, N))
    head = (
        A,
        B,
        out,
        bbias,
        out,
        out,
        alpha,
        beta,
        Batch,
        M,
        N,
        K,
        *A.stride(),
        *B.stride(),
        *out.stride(),
        *bbias.stride(),
        0,
        0,
        0,
    )
    dot_dtype = tl.float64 if A.dtype == torch.float64 else tl.float32

    def _issue(bm, bn, bk, warps, stages, ev):
        grid = (Batch * triton.cdiv(M, bm) * triton.cdiv(N, bn),)
        all_args = head + (
            dot_dtype,
            bm,
            bn,
            bk,
            8,
            ev,
            True,
            True,
            False,
            16,
            16,
            True,
        )
        _cached_kernel_launch(
            baddbmm_kernel,
            all_args,
            (("num_warps", warps), ("num_stages", stages)),
            grid,
            num_tensors=6,
        )

    with torch_device_fn.device(A.device):
        try:
            _issue(block_m, block_n, block_k, num_warps, num_stages, even)
        except triton.runtime.errors.OutOfResources:
            # Tiles exceed the hardware budget for this shape: retry once with
            # the conservative tile instead of failing the operator.  The safe
            # tile must still keep the program count inside the grid.x limit:
            # 64x64 already needs 65536 programs at (B=16, M=N=4096), one over
            # the limit, so grow the retry tile until the grid is legal.
            block_m, block_n, block_k, num_warps, num_stages = _SAFE_FALLBACK_CONFIG
            block_m = _clamp_tile(M, block_m)
            block_n = _clamp_tile(N, block_n)
            block_k = _clamp_tile(K, block_k, floor=16)
            while (
                Batch * triton.cdiv(M, block_m) * triton.cdiv(N, block_n) > 65535
                and block_m < 512
                and block_n < 512
            ):
                block_m *= 2
                block_n *= 2
            even = M % block_m == 0 and N % block_n == 0 and K % block_k == 0
            _issue(block_m, block_n, block_k, num_warps, num_stages, even)


class BaddbmmFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bias, A, B, beta, alpha):
        logger.debug("GEMS_ENFLAME_GCU400 BADDBMM_FORWARD")

        ctx.save_for_backward(A, B, bias)
        ctx.alpha = alpha
        ctx.beta = beta

        batch, M, K = A.shape
        _, _, N = B.shape
        out = torch.empty((batch, M, N), dtype=A.dtype, device=A.device)
        _launch_baddbmm(A, B, bias, out, batch, M, N, K, alpha, beta)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        logger.debug("GEMS_ENFLAME_GCU400 BADDBMM_BACKWARD")
        A, B, bias = ctx.saved_tensors
        batch, m, k = A.shape
        n = B.shape[2]
        need_bias = ctx.needs_input_grad[0]
        need_a = ctx.needs_input_grad[1]
        need_b = ctx.needs_input_grad[2]
        grad_A = torch.empty_like(A) if need_a else None
        grad_B = torch.empty_like(B) if need_b else None
        grad_bias = None
        bias_shape = bias.shape
        beta = ctx.beta
        fuse_bias = (
            need_bias
            and need_a
            and need_b
            and batch > 0
            and isinstance(beta, (int, float))
            and beta == 1.0
            and len(bias_shape) == 1
            and bias.is_contiguous()
            and grad_output.is_contiguous()
            and grad_output.dtype == bias.dtype
            and bias_shape[0] >= 2
            and grad_output.shape[-1] == bias_shape[0]
            and grad_output.numel() <= 2**31 - 1
        )
        if fuse_bias:
            grad_bias = torch.empty_like(bias)
            if _launch_bwd_fused(
                grad_output,
                A,
                B,
                grad_A,
                grad_B,
                grad_bias,
                ctx.alpha,
                batch,
                m,
                k,
                n,
                bias_shape[0],
            ):
                return grad_bias, grad_A, grad_B, None, None
            grad_bias = None
        if need_a and need_b:
            compute_A_grad(grad_output, B, ctx.alpha, grad_A)
            compute_B_grad(A, grad_output, ctx.alpha, grad_B)
        elif need_a:
            compute_A_grad(grad_output, B, ctx.alpha, grad_A)
        elif need_b:
            compute_B_grad(A, grad_output, ctx.alpha, grad_B)
        if need_bias and grad_bias is None:
            grad_bias = compute_bias_grad(grad_output, beta, bias)

        return grad_bias, grad_A, grad_B, None, None


_BIAS_SPLIT_MIN_ELEMS = 131072


def _fast_bias_grad(d_output, bias):
    cols = bias.shape[0]
    rows = d_output.numel() // cols
    out = torch.empty_like(bias, memory_format=torch.contiguous_format)
    if rows * cols >= _BIAS_SPLIT_MIN_ELEMS:
        num_groups = min(16, rows)
        rows_per_group = triton.cdiv(rows, num_groups)
        block_i = min(128, triton.next_power_of_2(rows_per_group))
        block_k = min(256, triton.next_power_of_2(cols))
        num_task = triton.cdiv(cols, block_k) * num_groups
        part = torch.empty(
            (num_groups, cols), dtype=torch.float32, device=d_output.device
        )
        merge_block_k = min(1024, triton.next_power_of_2(cols))
        partial_args = (
            d_output,
            part,
            rows,
            cols,
            num_task,
            rows_per_group,
            block_i,
            block_k,
            1,
        )
        merge_args = (
            part,
            out,
            cols,
            num_groups,
            triton.next_power_of_2(num_groups),
            merge_block_k,
        )
        partial_grid = (min(48, num_task),)
        merge_grid = (min(48, triton.cdiv(cols, merge_block_k)),)
        if d_output.device.index == torch_device_fn.current_device():
            _cached_kernel_launch(
                sum_to_size_partial_kernel,
                partial_args,
                (("num_warps", 2),),
                partial_grid,
                num_tensors=2,
            )
            _cached_kernel_launch(
                sum_to_size_merge_kernel,
                merge_args,
                (("num_warps", 2),),
                merge_grid,
                num_tensors=2,
            )
        else:
            with torch_device_fn.device(d_output.device):
                _cached_kernel_launch(
                    sum_to_size_partial_kernel,
                    partial_args,
                    (("num_warps", 2),),
                    partial_grid,
                    num_tensors=2,
                )
                _cached_kernel_launch(
                    sum_to_size_merge_kernel,
                    merge_args,
                    (("num_warps", 2),),
                    merge_grid,
                    num_tensors=2,
                )
        return out
    block_k = min(triton.next_power_of_2(cols), 512)
    if d_output.element_size() == 2:
        num_warps = 4 if block_k >= 512 else 1
    else:
        while block_k > 16 and triton.cdiv(cols, block_k) < 96:
            block_k //= 2
        num_warps = 1
    tile_elems = max(1024, 131072 // d_output.element_size())
    block_i = min(triton.next_power_of_2(rows), tile_elems // block_k)
    block_i = max(1, min(block_i, 1024))
    num_task = triton.cdiv(cols, block_k)
    args = (d_output, out, 1, rows, cols, block_i, block_k, 1)
    grid = (min(48, num_task),)
    if d_output.device.index == torch_device_fn.current_device():
        _cached_kernel_launch(
            sum_dim_non_inner_kernel,
            args,
            (("num_warps", num_warps),),
            grid,
            num_tensors=2,
        )
    else:
        with torch_device_fn.device(d_output.device):
            _cached_kernel_launch(
                sum_dim_non_inner_kernel,
                args,
                (("num_warps", num_warps),),
                grid,
                num_tensors=2,
            )
    return out


def compute_bias_grad(d_output, beta, bias):
    if bias.numel() == 0:
        # Zero elements: there is nothing to reduce, and sum_to_size's scalar
        # fast path cannot reshape an empty reduction back to a size-0 target.
        return torch.empty(bias.shape, dtype=bias.dtype, device=bias.device)
    if isinstance(beta, (int, float)) and beta == 1.0 and d_output.dtype == bias.dtype:
        # 1.0 scaling is exact in every dtype, so the native fp32-opmath
        # product round-trips to d_output; reduce it directly.
        # A contiguous last-dim bias reduces through the cheaper 2-D row-sum
        # path instead of the generic multi-dim dim_compress path.
        if (
            bias.dim() == 1
            and bias.is_contiguous()
            and d_output.ndim >= 2
            and d_output.is_contiguous()
            and d_output.shape[-1] == bias.shape[0]
            and bias.shape[0] >= 2
            and d_output.numel() <= 2**31 - 1
            and d_output.numel() > 0
        ):
            return _fast_bias_grad(d_output, bias)
        if (
            bias.dim() == 1
            and d_output.ndim >= 2
            and d_output.is_contiguous()
            and d_output.shape[-1] == bias.shape[0]
            and d_output.numel() <= 2**31 - 1
        ):
            return sum_to_size(
                d_output.reshape(-1, d_output.shape[-1]), (bias.shape[0],)
            )
        return sum_to_size(d_output, bias.shape)
    # Native baddbmm backward scales grad_output by beta elementwise in the
    # input dtype (so each product is rounded to fp16/bf16) and only then
    # reduces over the broadcast dims.  Reproduce that order here: multiply
    # with fp32 opmath, round each product back to the input dtype, then
    # reduce.  Reducing the un-rounded fp32 products instead diverges from the
    # on-device bf16/fp16 reference exactly on the cancellation boundaries the
    # backward tests exercise.  The reduction goes through the Triton
    # sum_to_size op so the whole backward path stays aten-free (a torch
    # .sum() reduction is rejected by test_backward_uses_gems_compute).
    work_dtype = (
        torch.float32
        if d_output.dtype in (torch.float16, torch.bfloat16)
        else d_output.dtype
    )
    # Round each scaled product back to the input dtype, then reduce those
    # rounded values with an fp32 accumulator and round once at the end: that
    # is exactly the native reduction order.  Feeding the still-rounded fp16/
    # bf16 values straight into the low-precision reduction instead loses the
    # cancellation bits and drifts a couple of ULP from the reference.
    grad_bias = mul(d_output.to(work_dtype), beta).to(d_output.dtype)
    if grad_bias.dtype in (torch.float16, torch.bfloat16):
        grad_bias = grad_bias.to(torch.float32)
    return sum_to_size(grad_bias, bias.shape).to(bias.dtype)


def _select_bwd_gemm_config(Batch, M, N, K, dtype):
    if dtype in (torch.float16, torch.bfloat16, torch.float32):
        if M <= 512 and N <= 512 and K <= 512:
            if M >= 256 and N >= 256 and K >= 128:
                bm, bn, bk, nw, ns = 128, 128, 128, 2, 3
            elif M >= 128 and N >= 128 and K >= 128:
                bm, bn, bk, nw, ns = 64, 128, 128, 2, 2
            else:
                bm, bn, bk, nw, ns = 64, 128, 64, 2, 2
            bm = _clamp_tile(M, bm)
            bn = _clamp_tile(N, bn)
            bk = _clamp_tile(K, bk, floor=16)
            even = M % bm == 0 and N % bn == 0 and K % bk == 0
            return bm, bn, bk, nw, ns, even
    block_m, block_n, block_k, num_warps, num_stages, even = _select_gemm_config(
        Batch, M, N, K, dtype
    )
    if dtype in (torch.float32, torch.float64) and block_k >= 128 and K > block_k:
        # Keep the conservative tile that avoids the multi-iteration fp32 race outside the tuned table.
        block_m = _clamp_tile(M, 64)
        block_n = _clamp_tile(N, 64)
        block_k = 64
        num_warps = 4
        num_stages = 2
        even = M % block_m == 0 and N % block_n == 0 and K % block_k == 0
    return block_m, block_n, block_k, num_warps, num_stages, even


def _launch_bwd_gemm(A, B, out, alpha, Batch, M, N, K):
    # Backward gradients are alpha-scaled batched GEMMs with no bias term: reuse
    # the baddbmm core with HAS_BIAS=False on the strided operands (no copy).
    if out.numel() == 0:
        return
    if K == 0:
        from flag_gems.runtime.backend._enflame.gcu400.ops.fill import fill_scalar_

        fill_scalar_(out, 0)
        return
    block_m, block_n, block_k, num_warps, num_stages, even = _select_bwd_gemm_config(
        Batch, M, N, K, A.dtype
    )
    dot_dtype = tl.float64 if A.dtype == torch.float64 else tl.float32
    head = (
        A,
        B,
        out,
        out,
        out,
        out,
        alpha,
        0.0,
        Batch,
        M,
        N,
        K,
        *A.stride(),
        *B.stride(),
        *out.stride(),
        0,
        0,
        0,
        0,
        0,
        0,
    )

    def _issue(bm, bn, bk, warps, stages, ev):
        grid = (Batch * triton.cdiv(M, bm) * triton.cdiv(N, bn),)
        all_args = head + (
            dot_dtype,
            bm,
            bn,
            bk,
            8,
            ev,
            False,
            True,
            False,
            16,
            16,
            True,
        )
        _cached_kernel_launch(
            baddbmm_kernel,
            all_args,
            (("num_warps", warps), ("num_stages", stages)),
            grid,
            num_tensors=6,
        )

    def _run():
        try:
            _issue(block_m, block_n, block_k, num_warps, num_stages, even)
        except triton.runtime.errors.OutOfResources:
            fb_m, fb_n, fb_k, fb_w, fb_s = _SAFE_FALLBACK_CONFIG
            fb_m = _clamp_tile(M, fb_m)
            fb_n = _clamp_tile(N, fb_n)
            fb_k = _clamp_tile(K, fb_k, floor=16)
            fb_even = M % fb_m == 0 and N % fb_n == 0 and K % fb_k == 0
            _issue(fb_m, fb_n, fb_k, fb_w, fb_s, fb_even)

    if A.device.index == torch_device_fn.current_device():
        _run()
    else:
        with torch_device_fn.device(A.device):
            _run()


def _select_bwd_fused_config(m, k, n, dtype):
    if (
        dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or m <= 0
        or k <= 0
        or n <= 0
        or m > 512
        or k > 512
        or n > 512
    ):
        return None
    bk = triton.next_power_of_2(max(m, n))
    if bk > 512:
        return None
    bk = max(bk, 16)
    if m >= 256 and k >= 256 and n >= 256:
        if dtype == torch.float32:
            bm, bn, nw, ns = 128, 64, 2, 2
        else:
            bm, bn, nw, ns = 256, 64, 2, 1
    elif m >= 128 and k >= 128 and n >= 128:
        bm, bn, nw, ns = 128, 128, 2, 2
    else:
        bm, bn, nw, ns = 64, 64, 2, 2
    if bk >= 512:
        bm, bn, nw, ns = 128, 128, 2, 1
    elif bk > 128 and not (m >= 256 and k >= 256 and n >= 256):
        bm, bn, nw, ns = 128, 64, 2, 1
    return bm, bn, bk, nw, ns


_FUSED_LAUNCH_PLANS = {}


def _launch_fused_cached(
    key, g, A, B, outA, outB, out_bias, alpha, Batch, m, k, n, bias_cols
):
    plan = _FUSED_LAUNCH_PLANS.get(key)
    if plan is not None:
        runner, suffix = plan
        runner(g, B, outA, A, outB, out_bias, alpha, *suffix)
        return True
    cfg = _select_bwd_fused_config(m, k, n, g.dtype)
    if cfg is None:
        return False
    bm, bn, bk, nw, ns = cfg
    rows = Batch * m
    p2cols = triton.next_power_of_2(bias_cols)
    if p2cols >= 256:
        bias_bk = 32
        bias_bi = min(triton.next_power_of_2(rows), 1024)
    elif p2cols >= 128:
        bias_bk = 64
        bias_bi = min(triton.next_power_of_2(rows), 512)
    else:
        bias_bk = min(32, p2cols)
        bias_bi = min(triton.next_power_of_2(rows), 256)
    bias_bi = max(bias_bi, 16)
    even_bias = rows % bias_bi == 0 and bias_cols % bias_bk == 0
    bias_tasks = triton.cdiv(bias_cols, bias_bk)
    gs = g.stride()
    bs = B.stride()
    a_s = A.stride()
    oas = outA.stride()
    obs = outB.stride()
    even_a = m % bm == 0 and k % bn == 0 and n % bk == 0
    even_b = k % bm == 0 and n % bn == 0 and m % bk == 0
    head = (
        g,
        B,
        outA,
        A,
        outB,
        out_bias,
        alpha,
        0.0,
        Batch,
        m,
        k,
        n,
        gs[0],
        gs[1],
        gs[2],
        bs[0],
        bs[2],
        bs[1],
        oas[0],
        oas[1],
        oas[2],
        a_s[0],
        a_s[2],
        a_s[1],
        obs[0],
        obs[1],
        obs[2],
    )
    all_args = head + (
        tl.float32,
        bm,
        bn,
        bk,
        8,
        even_a,
        False,
        even_b,
        True,
        bias_bi,
        bias_bk,
        even_bias,
    )
    grid = (
        bias_tasks
        + Batch * triton.cdiv(m, bm) * triton.cdiv(k, bn)
        + Batch * triton.cdiv(k, bm) * triton.cdiv(n, bn),
    )
    result = baddbmm_kernel.run(
        *all_args,
        grid=grid,
        warmup=False,
        num_warps=nw,
        num_stages=ns,
    )
    compiled = result[0] if isinstance(result, tuple) else result
    if not hasattr(compiled, "run"):
        return False
    runner = compiled[grid + (1, 1)]
    _FUSED_LAUNCH_PLANS[key] = (runner, all_args[7:])
    return True


def _launch_bwd_fused(g, A, B, outA, outB, out_bias, alpha, Batch, m, k, n, bias_cols):
    device = g.device.index
    key = (
        id(baddbmm_kernel),
        device,
        g.dtype,
        g.data_ptr() % 16 == 0,
        A.data_ptr() % 16 == 0,
        B.data_ptr() % 16 == 0,
        outA.data_ptr() % 16 == 0,
        outB.data_ptr() % 16 == 0,
        out_bias.data_ptr() % 16 == 0,
        g.stride(),
        A.stride(),
        B.stride(),
        outA.stride(),
        outB.stride(),
        Batch,
        m,
        k,
        n,
        bias_cols,
        type(alpha),
    )
    if device == torch_device_fn.current_device():
        return _launch_fused_cached(
            key, g, A, B, outA, outB, out_bias, alpha, Batch, m, k, n, bias_cols
        )
    with torch_device_fn.device(g.device):
        return _launch_fused_cached(
            key, g, A, B, outA, outB, out_bias, alpha, Batch, m, k, n, bias_cols
        )


def compute_A_grad(d_output, B, alpha, out=None):
    B_T = B.transpose(1, 2)
    batch, Mo, No = d_output.shape
    Ko = B.shape[1]
    if out is None:
        out = torch.empty((batch, Mo, Ko), dtype=d_output.dtype, device=d_output.device)
    _launch_bwd_gemm(d_output, B_T, out, alpha, batch, Mo, Ko, No)
    return out


def compute_B_grad(A, d_output, alpha, out=None):
    A_T = A.transpose(1, 2)
    batch, Mo, Ko = A.shape
    N = d_output.shape[2]
    if out is None:
        out = torch.empty((batch, Ko, N), dtype=A.dtype, device=A.device)
    _launch_bwd_gemm(A_T, d_output, out, alpha, batch, Ko, N, Mo)
    return out


def baddbmm_out(bias, A, B, *, beta=1.0, alpha=1.0, out):
    logger.debug("GEMS_ENFLAME_GCU400 BADDBMM_OUT")
    batch, M, K = A.shape
    _, _, N = B.shape
    assert (
        out.shape == (batch, M, N) and out.dtype == A.dtype
    ), "Incompatible output shape or dtype for baddbmm.out"
    # Non-row-major out needs contiguous staging: the masked GCU store only writes each tile's first row.
    if out.numel() != 0 and out.stride(-1) != 1:
        staged = torch.empty(out.shape, dtype=out.dtype, device=out.device)
        _launch_baddbmm(A, B, bias, staged, batch, M, N, K, alpha, beta)
        out.copy_(staged)
        return out
    _launch_baddbmm(A, B, bias, out, batch, M, N, K, alpha, beta)
    return out


def baddbmm(bias, A, B, beta=1.0, alpha=1.0):
    logger.debug("GEMS_ENFLAME_GCU400 BADDBMM")
    return BaddbmmFunction.apply(bias, A, B, beta, alpha)
