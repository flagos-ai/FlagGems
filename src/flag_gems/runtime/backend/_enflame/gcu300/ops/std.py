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

"""GCU300 optimized std.

Design (three key techniques):
  1. Fixed Grid: dim=None path uses GRID_DIM=6 with block_ptr DMA
     strided loop (from sum.py proven pattern).
  2. Stable centered statistics: tile-local Welford states for full
     reduction and centered two-pass statistics for each partial row.
  3. Math: tl.sqrt is irreplaceable (no rsqrt variant needed).

Bound type: memory-bound reduction.

Paths:
  - dim=None (full reduction): 2 launches (map Fixed-Grid + reduce grid=1).
  - single dim, K==1 (inner-most): 1 launch, centered statistics.
  - single dim, K>1 (non-inner): 1 launch, centered statistics with K-tiling.
  - multiple dims: dim_compress + inner kernel.
"""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry, libtuner
from flag_gems.utils.reduction_helpers import normalize_dims
from flag_gems.utils.variance import (
    check_variance_dtype,
    sqrt_variance,
    variance_shift,
    welford_combine,
)

logger = logging.getLogger(__name__)

# GCU300 Fixed Grid: 24 SPs / 4 warps = 6 blocks
_GRID_DIM = 6
_BLOCK_SIZE_MAP = 32768
_DUAL_THRESHOLD = 4 * 1024 * 1024  # 4M elements


# ---------------------------------------------------------------------------
# dim=None path: Fixed Grid map + reduce (2 launches, unavoidable)
# ---------------------------------------------------------------------------


@triton.jit
def _std_block_state(x, valid, origin):
    centered = tl.where(valid, x - origin, 0.0)
    count = tl.sum(valid.to(tl.float32))
    mean = tl.sum(centered) / tl.maximum(count, 1.0)
    delta = tl.where(valid, centered - mean, 0.0)
    return mean, count, tl.sum(delta * delta)


@libentry()
@triton.jit(do_not_specialize=["N"])
def _std_map_kernel(
    X,
    MidMean,
    MidM2,
    MidCount,
    N,
    GRID_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    origin = variance_shift(tl.load(X).to(tl.float32))
    mean = tl.zeros((), dtype=tl.float32)
    count = tl.zeros((), dtype=tl.float32)
    m2 = tl.zeros((), dtype=tl.float32)
    num_blocks = tl.cdiv(N, BLOCK_SIZE)
    in_block = tl.make_block_ptr(
        base=X,
        shape=(N,),
        strides=(1,),
        offsets=(pid * BLOCK_SIZE,),
        block_shape=(BLOCK_SIZE,),
        order=(0,),
    )
    for block in tl.range(pid, num_blocks, GRID_DIM):
        x = tl.load(in_block, boundary_check=(0,), padding_option="zero").to(tl.float32)
        valid = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE) < N
        tm, tc, tv = _std_block_state(x, valid, origin)
        mean, count, m2 = welford_combine(mean, count, m2, tm, tc, tv)
        in_block = tl.advance(in_block, (GRID_DIM * BLOCK_SIZE,))
    tl.store(MidMean + pid, mean)
    tl.store(MidM2 + pid, m2)
    tl.store(MidCount + pid, count)


@libentry()
@triton.jit(do_not_specialize=["N"])
def _std_map_kernel_dual(
    X,
    MidMean,
    MidM2,
    MidCount,
    N,
    GRID_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Dual independent Welford states for the large-input grid-stride path."""
    pid = tl.program_id(0)
    origin = variance_shift(tl.load(X).to(tl.float32))
    mean0 = tl.zeros((), dtype=tl.float32)
    count0 = tl.zeros((), dtype=tl.float32)
    m20 = tl.zeros((), dtype=tl.float32)
    mean1 = tl.zeros((), dtype=tl.float32)
    count1 = tl.zeros((), dtype=tl.float32)
    m21 = tl.zeros((), dtype=tl.float32)
    num_blocks = tl.cdiv(N, BLOCK_SIZE)
    blk0 = tl.make_block_ptr(
        base=X,
        shape=(N,),
        strides=(1,),
        offsets=(pid * BLOCK_SIZE,),
        block_shape=(BLOCK_SIZE,),
        order=(0,),
    )
    blk1 = tl.make_block_ptr(
        base=X,
        shape=(N,),
        strides=(1,),
        offsets=((pid + GRID_DIM) * BLOCK_SIZE,),
        block_shape=(BLOCK_SIZE,),
        order=(0,),
    )
    stride = GRID_DIM * 2 * BLOCK_SIZE
    for block in tl.range(pid, num_blocks, GRID_DIM * 2):
        x0 = tl.load(blk0, boundary_check=(0,), padding_option="zero").to(tl.float32)
        valid0 = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE) < N
        tm0, tc0, tv0 = _std_block_state(x0, valid0, origin)
        mean0, count0, m20 = welford_combine(mean0, count0, m20, tm0, tc0, tv0)
        x1 = tl.load(blk1, boundary_check=(0,), padding_option="zero").to(tl.float32)
        valid1 = (block + GRID_DIM) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE) < N
        tm1, tc1, tv1 = _std_block_state(x1, valid1, origin)
        mean1, count1, m21 = welford_combine(mean1, count1, m21, tm1, tc1, tv1)
        blk0 = tl.advance(blk0, (stride,))
        blk1 = tl.advance(blk1, (stride,))
    mean, count, m2 = welford_combine(mean0, count0, m20, mean1, count1, m21)
    tl.store(MidMean + pid, mean)
    tl.store(MidM2 + pid, m2)
    tl.store(MidCount + pid, count)


@libentry()
@triton.jit(do_not_specialize=["correction"])
def _std_reduce_kernel(
    MidMean,
    MidM2,
    MidCount,
    Out,
    N,
    correction,
    mid_size,
    MID_SIZE: tl.constexpr,
):
    offset = tl.arange(0, MID_SIZE)
    mask = offset < mid_size
    mean = tl.load(MidMean + offset, mask=mask, other=0.0)
    m2 = tl.load(MidM2 + offset, mask=mask, other=0.0)
    count = tl.load(MidCount + offset, mask=mask, other=0.0)
    _, _, total_m2 = tl.reduce((mean, count, m2), axis=0, combine_fn=welford_combine)
    tl.store(Out, sqrt_variance(total_m2 / (N - correction)).to(Out.dtype.element_ty))


# ---------------------------------------------------------------------------
# dim inner (K==1): centered two-pass, BLOCK_M rows per block
# ---------------------------------------------------------------------------


def _keep(conf):
    BLOCK_M = conf.kwargs["BLOCK_M"]
    if BLOCK_M < 32:
        return False
    return True


@libentry()
@libtuner(
    configs=list(filter(_keep, runtime.get_tuned_config("naive_reduction"))),
    key=["M", "N"],
)
@triton.jit(do_not_specialize=["correction"])
def _std_dim_inner_kernel(
    X,
    Out,
    M,
    N,
    correction,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    if tl.constexpr(X.dtype.element_ty == tl.float16) | tl.constexpr(
        X.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = X.dtype.element_ty

    pid = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    X = X + pid * N
    Out = Out + pid
    row_mask = pid < M

    origin = variance_shift(tl.load(X, row_mask, other=0.0).to(cdtype))
    _sum = tl.zeros([BLOCK_M, BLOCK_N], dtype=cdtype)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        mask = row_mask & (cols < N)
        x = tl.load(X + cols, mask, other=0).to(cdtype)
        _sum += tl.where(mask, x - origin, 0.0)
    offset_mean = tl.sum(_sum, axis=1)[:, None] / N
    m2 = tl.zeros([BLOCK_M, BLOCK_N], dtype=cdtype)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        mask = row_mask & (cols < N)
        x = tl.load(X + cols, mask, other=0).to(cdtype)
        delta = tl.where(mask, (x - origin) - offset_mean, 0.0)
        m2 += delta * delta
    std_dev = sqrt_variance(tl.sum(m2, axis=1) / (N - correction))
    tl.store(Out, std_dev[:, None].to(Out.dtype.element_ty), row_mask)


# ---------------------------------------------------------------------------
# dim non-inner (K>1): centered two-pass, 1 row × BLOCK_K k-tile per block
# ---------------------------------------------------------------------------

_NON_INNER_CONFIGS = [
    triton.Config({"BLOCK_N": 256, "BLOCK_K": 512}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_N": 512, "BLOCK_K": 512}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_N": 1024, "BLOCK_K": 512}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_N": 256, "BLOCK_K": 256}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_N": 512, "BLOCK_K": 256}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_N": 1024, "BLOCK_K": 256}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_N": 256, "BLOCK_K": 128}, num_warps=4, num_stages=3),
    triton.Config({"BLOCK_N": 512, "BLOCK_K": 128}, num_warps=4, num_stages=3),
]


@libentry()
@triton.autotune(configs=_NON_INNER_CONFIGS, key=["N", "K"])
@triton.jit(do_not_specialize=["correction"])
def _std_dim_non_inner_kernel(
    X,
    Out,
    M,
    N,
    K,
    correction,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    if tl.constexpr(X.dtype.element_ty == tl.float16) | tl.constexpr(
        X.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = X.dtype.element_ty

    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    k_offsets = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)[None, :]
    k_mask = k_offsets < K

    origin = variance_shift(
        tl.load(X + pid_m * N * K + k_offsets, mask=k_mask, other=0.0).to(cdtype)
    )
    sum_acc = tl.zeros([BLOCK_N, BLOCK_K], dtype=cdtype)
    for off in range(0, N, BLOCK_N):
        n_offsets = off + tl.arange(0, BLOCK_N)[:, None]
        mask = (n_offsets < N) & k_mask
        offsets = pid_m * N * K + n_offsets * K + k_offsets
        x = tl.load(X + offsets, mask=mask, other=0).to(cdtype)
        sum_acc += tl.where(mask, x - origin, 0.0)
    offset_mean = tl.sum(sum_acc, axis=0) / N
    m2 = tl.zeros([BLOCK_N, BLOCK_K], dtype=cdtype)
    for off in range(0, N, BLOCK_N):
        n_offsets = off + tl.arange(0, BLOCK_N)[:, None]
        mask = (n_offsets < N) & k_mask
        offsets = pid_m * N * K + n_offsets * K + k_offsets
        x = tl.load(X + offsets, mask=mask, other=0).to(cdtype)
        delta = tl.where(mask, (x - origin) - offset_mean, 0.0)
        m2 += delta * delta
    std_dev = sqrt_variance(tl.sum(m2, axis=0) / (N - correction))
    out_offsets = pid_m * K + k_offsets
    tl.store(Out + out_offsets, std_dev[None, :].to(Out.dtype.element_ty), mask=k_mask)


# ---------------------------------------------------------------------------
# Contiguous complex64 std VJP: tiled DMA and group-level saved operands.
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(do_not_specialize=["N", "L", "TOTAL_TILES"])
def _std_backward_complex_contiguous_kernel(
    X,
    Mean,
    Std,
    GradStd,
    Out,
    denominator,
    N,
    L,
    TILES_N,
    TILES_L,
    TOTAL_TILES,
    GRID_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    # Physical complex64 storage is (M, N, 2*K), with real/imaginary
    # components interleaved in L. The saved mean is (M, L), while the
    # real std/upstream are (M, K). Reuse them across each reduction tile.
    pid = tl.program_id(0)
    k = L // 2
    for tile in tl.range(pid, TOTAL_TILES, GRID_DIM):
        m = tl.full((), tile // (TILES_N * TILES_L), tl.int64)
        n0 = (tile // TILES_L % TILES_N) * BLOCK_N
        l0 = (tile % TILES_L) * BLOCK_L
        lane = l0 + tl.arange(0, BLOCK_L)
        mean = tl.load(Mean + m * L + lane, mask=lane < L, other=0.0)
        std = tl.load(Std + m * k + lane // 2, mask=lane < L, other=0.0)
        upstream = tl.load(GradStd + m * k + lane // 2, mask=lane < L, other=0.0)
        x_block = tl.make_block_ptr(
            base=X + m * N * L,
            shape=(N, L),
            strides=(L, 1),
            offsets=(n0, l0),
            block_shape=(BLOCK_N, BLOCK_L),
            order=(1, 0),
        )
        out_block = tl.make_block_ptr(
            base=Out + m * N * L,
            shape=(N, L),
            strides=(L, 1),
            offsets=(n0, l0),
            block_shape=(BLOCK_N, BLOCK_L),
            order=(1, 0),
        )
        x = tl.load(x_block, boundary_check=(0, 1), padding_option="zero")
        delta = x - mean[None, :]
        result = upstream[None, :] * delta / (denominator * std[None, :])
        result = tl.where(std[None, :] == 0, 0.0, result)
        tl.store(out_block, result + 0.0, boundary_check=(0, 1))


def _std_backward_complex_contiguous(x, mean, std, grad_std, keep_shape, denominator):
    # This is a capability/stride guard, not a shape-specific fast path.
    # Discontiguous reduction axes and arbitrary upstream strides retain
    # the existing generic implementation. No fallback is attempted after
    # a launch.
    if (
        x.dtype != torch.complex64
        or mean.dtype != torch.complex64
        or std.dtype != torch.float32
        or grad_std is None
        or grad_std.dtype != torch.float32
        or any(not t.is_contiguous() or t.is_neg() for t in (x, mean, std, grad_std))
        or x.is_conj()
        or mean.is_conj()
    ):
        return None
    shape = tuple(x.shape)
    reduced = [i for i, size in enumerate(shape) if size != keep_shape[i]]
    if not reduced:
        return None
    first, last = reduced[0], reduced[-1]
    if any(keep_shape[i] != 1 for i in range(first, last + 1)):
        return None
    m = math.prod(shape[:first])
    n = math.prod(shape[first : last + 1])
    k = math.prod(shape[last + 1 :])
    channels = 2 * k
    # Keep native block-pointer dimensions and tile arithmetic in their
    # signed 32-bit domain; the generic wide-index path covers larger cases.
    if not m or not n or not k or n * channels > 2**31 - 1:
        return None
    block_l = min(256, triton.next_power_of_2(channels))
    block_n = min(4096, 8192 // block_l)
    tiles_n = triton.cdiv(n, block_n)
    tiles_l = triton.cdiv(channels, block_l)
    total_tiles = m * tiles_n * tiles_l
    if total_tiles > 2**31 - 1:
        return None
    grid = min(total_tiles, _GRID_DIM)
    out = torch.empty(shape + (2,), device=x.device, dtype=torch.float32)
    with torch_device_fn.device(x.device):
        _std_backward_complex_contiguous_kernel[(grid,)](
            torch.view_as_real(x),
            torch.view_as_real(mean),
            std,
            grad_std,
            out,
            denominator,
            n,
            channels,
            tiles_n,
            tiles_l,
            total_tiles,
            GRID_DIM=grid,
            BLOCK_N=block_n,
            BLOCK_L=block_l,
            num_warps=4,
        )
    return torch.view_as_complex(out)


# ---------------------------------------------------------------------------
# Python wrapper
# ---------------------------------------------------------------------------


def std(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS_ENFLAME_GCU300 STD")
    # The shared FP32 two-value identity avoids rounding away the centered
    # residual in both the standard deviation and its gradient.
    if x.dtype == torch.float32:
        from flag_gems.ops.std import _std_pair_supported
        from flag_gems.ops.std import std as generic_std

        if _std_pair_supported(x, dim, correction):
            return generic_std(x, dim=dim, correction=correction, keepdim=keepdim)

    if x.is_complex() or (torch.is_grad_enabled() and x.requires_grad):
        # The native fast kernels are forward-only. Reuse the established
        # std-specific autograd bridge, including its virtual scalar axes.
        from flag_gems.ops.std import std as generic_std

        return generic_std(x, dim=dim, correction=correction, keepdim=keepdim)
    check_variance_dtype(x.dtype, "std")
    if x.ndim == 0 and dim is not None:
        # Scalars have no physical axis; the shared path validates 0/-1.
        from flag_gems import std_mean_correction

        return std_mean_correction(x, dim, correction=correction, keepdim=keepdim)[0]
    effective_correction = 1.0 if correction is None else float(correction)
    original_shape = x.shape
    input_ndim = x.ndim

    dim_list = normalize_dims(x, dim)
    extent = math.prod(x.shape[d] for d in dim_list) if x.ndim else 1
    if extent <= 1 or extent - effective_correction <= 0 or x.dtype == torch.float64:
        from flag_gems import std_mean_correction

        return std_mean_correction(x, dim, correction=correction, keepdim=keepdim)[0]

    # === Full reduction (dim is None or all dims) ===
    if len(dim_list) == input_ndim:
        x = x.contiguous()
        N = x.numel()
        out = torch.empty([], device=x.device, dtype=x.dtype)
        grid_dim = _GRID_DIM
        block_size = _BLOCK_SIZE_MAP
        kernel = _std_map_kernel_dual if N > _DUAL_THRESHOLD else _std_map_kernel
        mid_mean = torch.empty((grid_dim,), dtype=torch.float32, device=x.device)
        mid_m2 = torch.empty((grid_dim,), dtype=torch.float32, device=x.device)
        mid_count = torch.empty_like(mid_mean)
        with torch_device_fn.device(x.device):
            kernel[(grid_dim,)](
                x,
                mid_mean,
                mid_m2,
                mid_count,
                N,
                GRID_DIM=grid_dim,
                BLOCK_SIZE=block_size,
                num_warps=4,
            )
            _std_reduce_kernel[(1,)](
                mid_mean,
                mid_m2,
                mid_count,
                out,
                N,
                effective_correction,
                grid_dim,
                MID_SIZE=triton.next_power_of_2(grid_dim),
            )
        return out.view([1] * input_ndim) if keepdim else out

    # === Partial reduction ===
    shape = list(original_shape)
    N = 1
    for d in dim_list:
        N *= shape[d]
        shape[d] = 1

    x_contiguous = x.contiguous()

    # Single dim: use inner or non-inner kernel directly (no dim_compress)
    if len(dim_list) == 1:
        dim0 = dim_list[0]
        M = 1
        for s in original_shape[:dim0]:
            M *= s
        K = 1
        for s in original_shape[dim0 + 1 :]:
            K *= s

        out = torch.empty(shape, device=x.device, dtype=x.dtype)
        if M * N * K == 0:
            return out.squeeze(dim=dim0) if not keepdim else out

        with torch_device_fn.device(x.device):
            if K > 1:
                grid = lambda meta: (
                    M,
                    triton.cdiv(K, meta["BLOCK_K"]),
                )
                _std_dim_non_inner_kernel[grid](
                    x_contiguous, out, M, N, K, effective_correction
                )
            else:
                grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)
                _std_dim_inner_kernel[grid](
                    x_contiguous, out.view(M), M, N, effective_correction
                )
        return out.squeeze(dim=dim0) if not keepdim else out

    # Multiple dims: dim_compress + inner kernel
    x_view = dim_compress(x_contiguous, dim_list)
    M = x_view.numel() // N

    out = torch.empty(shape, device=x.device, dtype=x.dtype)
    if M * N == 0:
        return out.squeeze(dim=tuple(dim_list)) if not keepdim else out

    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)
    with torch_device_fn.device(x.device):
        _std_dim_inner_kernel[grid](x_view, out.view(M), M, N, effective_correction)
    return out.squeeze(dim=tuple(dim_list)) if not keepdim else out
