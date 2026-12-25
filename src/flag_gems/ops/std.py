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

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.reduction_helpers import (
    accumulation_dtype,
    compress_dims,
    contiguous_cast,
    fill_scalar_,
    normalize_dims,
)
from flag_gems.utils.variance import (
    check_variance_dtype,
    sqrt_variance,
    welford_combine,
)

logger = logging.getLogger(__name__)


@triton.jit
def _std_map_kernel(X, Tmp_mean, Tmp_m2, N, BLOCK_N: tl.constexpr):
    cdtype: tl.constexpr = (
        tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    )
    pid = tl.program_id(0).to(tl.int64)
    offset = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offset < N
    x = tl.load(X + offset, mask=mask, other=0.0).to(cdtype)
    count = tl.sum(mask.to(tl.int64))
    # Center before averaging: a fused x - sum(x) * rcp(count) can
    # leave a large nonzero residue even when the input is constant.
    origin = tl.load(X + pid * BLOCK_N).to(cdtype)
    centered = tl.where(mask, x - origin, 0.0)
    offset_mean = tl.sum(centered, axis=0) / count
    mean = origin + offset_mean
    delta = centered - offset_mean
    m2 = tl.sum(tl.where(mask, delta * delta, 0.0), axis=0)
    tl.store(Tmp_mean + pid, mean)
    tl.store(Tmp_m2 + pid, m2)


@triton.jit
def _std_merge_m2(mean, count, m2, N, ASCEND: tl.constexpr, KEEP_DIMS: tl.constexpr):
    if ASCEND:
        # Ascend lowers only one- and two-input reductions. Combine the same
        # Welford partials with scalar sums, relative to a populated lane.
        lane = tl.arange(0, mean.shape[0])
        if KEEP_DIMS:
            first = lane[:, None] == 0
        else:
            first = lane == 0
        origin = tl.sum(tl.where(first, mean, 0.0), 0, keep_dims=True)
        weight = count.to(mean.dtype)
        offset = tl.where(count > 0, mean - origin, 0.0)
        center = tl.sum(offset * (weight / N), 0, keep_dims=True)
        # A padded lane is the identity, even if center**2 overflows.
        delta = tl.where(count > 0, offset - center, 0.0)
        total = tl.sum(m2 + weight * delta * delta, 0, keep_dims=KEEP_DIMS)
    else:
        _, _, total = tl.reduce(
            (mean, count, m2), axis=0, combine_fn=welford_combine, keep_dims=KEEP_DIMS
        )
    return total


@triton.jit
def _std_reduce_kernel(
    Tmp_mean,
    Tmp_m2,
    Out,
    N,
    correction,
    BLOCK_NUM,
    BLOCK_SIZE: tl.constexpr,
    MAP_BLOCK: tl.constexpr,
    ASCEND: tl.constexpr,
):
    cdtype: tl.constexpr = (
        tl.float64 if Tmp_mean.dtype.element_ty == tl.float64 else tl.float32
    )
    mean_acc = tl.zeros((BLOCK_SIZE,), dtype=cdtype)
    count_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.int64)
    m2_acc = tl.zeros((BLOCK_SIZE,), dtype=cdtype)
    for off in range(0, BLOCK_NUM, BLOCK_SIZE):
        offset = (off + tl.arange(0, BLOCK_SIZE)).to(tl.int64)
        mask = offset < BLOCK_NUM
        mean = tl.load(Tmp_mean + offset, mask=mask, other=0.0)
        m2 = tl.load(Tmp_m2 + offset, mask=mask, other=0.0)
        count = tl.where(mask, tl.minimum(MAP_BLOCK, N - offset * MAP_BLOCK), 0)
        mean_acc, count_acc, m2_acc = welford_combine(
            mean_acc, count_acc, m2_acc, mean, count, m2
        )
    m2 = _std_merge_m2(mean_acc, count_acc, m2_acc, N, ASCEND, False)
    variance = m2 / tl.maximum(N - correction, 0.0)
    tl.store(Out, sqrt_variance(variance))


@triton.autotune(configs=runtime.get_tuned_config("naive_reduction"), key=["M", "N"])
@triton.jit
def _std_fused_dim_kernel(
    X,
    Out,
    stride_x_row,
    stride_x_col,
    M,
    N,
    correction,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    cdtype: tl.constexpr = (
        tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    )
    pid_group = tl.program_id(axis=0).to(tl.int64)
    start_row = pid_group * BLOCK_M
    row_offsets = start_row + tl.arange(0, BLOCK_M)
    row_mask = row_offsets < M

    mean_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=cdtype)
    x_row_ptrs = X + row_offsets[:, None] * stride_x_row
    origin = tl.load(x_row_ptrs, mask=row_mask[:, None], other=0.0).to(cdtype)

    for off in range(0, N, BLOCK_N):
        col_offsets = off + tl.arange(0, BLOCK_N)
        col_mask = col_offsets < N
        x_ptrs = x_row_ptrs + col_offsets[None, :] * stride_x_col
        final_mask = row_mask[:, None] & col_mask[None, :]
        x = tl.load(x_ptrs, mask=final_mask, other=0.0)
        mean_acc += tl.where(final_mask, x.to(cdtype) - origin, 0.0)

    mean = tl.sum(mean_acc, axis=1) / N

    var_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=cdtype)
    for off in range(0, N, BLOCK_N):
        col_offsets = off + tl.arange(0, BLOCK_N)
        col_mask = col_offsets < N
        x_ptrs = x_row_ptrs + col_offsets[None, :] * stride_x_col
        final_mask = row_mask[:, None] & col_mask[None, :]
        x = tl.load(x_ptrs, mask=final_mask, other=0.0)
        diff = (x.to(cdtype) - origin) - mean[:, None]
        var_acc += tl.where(final_mask, diff * diff, 0.0)

    var = tl.sum(var_acc, axis=1)

    denom = N - correction
    var = var / tl.maximum(denom, 0.0)
    std_dev = sqrt_variance(var)

    out_ptrs = Out + row_offsets
    tl.store(out_ptrs, std_dev.to(Out.dtype.element_ty), mask=row_mask)


def _std_heuristics(name):
    config = runtime.get_heuristic_config(name)
    if runtime.device.name != "npu":
        return config
    # Welford keeps three live accumulators. Each row in Ascend's unified
    # buffer occupies at least 32 bytes, even for a single FP32 column.
    # Align the trailing axis before deriving TILE_N and the one-tile flag.
    if name == "softmax_non_inner":
        tile_k = config["TILE_K"]
        return {**config, "TILE_K": lambda args: min(1024, max(8, tile_k(args)))}
    tile_n = config["TILE_N"]
    return {**config, "TILE_N": lambda args: min(1024, tile_n(args))}


@libentry()
@triton.heuristics(_std_heuristics("softmax_inner"))
@triton.jit(do_not_specialize=["correction"])
def _std_dim_kernel_inner(
    Out,
    X,
    M,
    N,
    correction,
    TILE_N: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
    ASCEND: tl.constexpr,
):
    cdtype: tl.constexpr = (
        tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    )
    pid_m = tl.program_id(0).to(tl.int64)
    row = X + pid_m * N

    if ONE_TILE_PER_CTA:
        # Center on the first value before reducing this single tile.
        n_offsets = tl.arange(0, TILE_N)
        mask = n_offsets < N
        x = tl.load(row + n_offsets, mask=mask, other=0.0).to(cdtype)
        origin = tl.load(row).to(cdtype)
        centered = tl.where(mask, x - origin, 0.0)
        mean = tl.sum(centered, axis=0) / N
        diff = centered - mean
        m2 = tl.sum(tl.where(mask, diff * diff, 0.0), axis=0)
    else:
        # Single-read Welford. The old code read the whole row twice (once for
        # the mean, once for the squared deviations), doubling global-memory
        # traffic, which dominated the runtime on large rows. Here each lane
        # streams a running (count, mean, M2) over its own elements with no
        # cross-lane reduction inside the loop, and the lanes are merged once at
        # the end with a numerically stable Chan combine.
        count_acc = tl.zeros((TILE_N,), dtype=cdtype)
        mean_acc = tl.zeros((TILE_N,), dtype=cdtype)
        m2_acc = tl.zeros((TILE_N,), dtype=cdtype)
        for start_n in range(0, N, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)
            mask = n_offsets < N
            x = tl.load(row + n_offsets, mask=mask, other=0.0).to(cdtype)
            new_count = count_acc + mask.to(cdtype)
            delta = x - mean_acc
            mean_acc += tl.where(mask, delta / tl.maximum(new_count, 1.0), 0.0)
            m2_acc += tl.where(mask, delta * (x - mean_acc), 0.0)
            count_acc = new_count
        m2 = _std_merge_m2(mean_acc, count_acc, m2_acc, N, ASCEND, False)

    denom = N - correction
    var = m2 / tl.maximum(denom, 0.0)
    std_dev = sqrt_variance(var)
    tl.store(Out + pid_m, std_dev.to(Out.dtype.element_ty), mask=pid_m < M)


@libentry()
@triton.heuristics(_std_heuristics("softmax_non_inner"))
@triton.jit(do_not_specialize=["correction"])
def _std_dim_kernel_non_inner(
    Out,
    X,
    M,
    N,
    K,
    correction,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
    ASCEND: tl.constexpr,
):
    cdtype: tl.constexpr = (
        tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    )
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)
    k_offsets = pid_k * TILE_K + tl.arange(0, TILE_K)[None, :]

    if ONE_TILE_PER_CTA:
        # Each column has its own origin, including a partial last tile.
        n_offsets = tl.arange(0, TILE_N)[:, None]
        mask = (n_offsets < N) & (k_offsets < K)
        offsets = pid_m * N * K + n_offsets * K + k_offsets
        x = tl.load(X + offsets, mask=mask, other=0.0).to(cdtype)
        origin = tl.load(
            X + pid_m * N * K + k_offsets, mask=k_offsets < K, other=0.0
        ).to(cdtype)
        centered = tl.where(mask, x - origin, 0.0)
        mean = tl.sum(centered, axis=0, keep_dims=True) / N
        diff = centered - mean
        m2 = tl.sum(tl.where(mask, diff * diff, 0.0), axis=0, keep_dims=True)
    else:
        # Single-read Welford (see the inner kernel). Each (n_lane, k) slot
        # streams a running (count, mean, M2) with no cross-lane reduction in
        # the loop; the n lanes are merged once at the end with the stable Chan
        # combine.
        count_acc = tl.zeros((TILE_N, TILE_K), dtype=cdtype)
        mean_acc = tl.zeros((TILE_N, TILE_K), dtype=cdtype)
        m2_acc = tl.zeros((TILE_N, TILE_K), dtype=cdtype)
        for start_n in range(0, N, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)[:, None]
            mask = (n_offsets < N) & (k_offsets < K)
            offsets = pid_m * N * K + n_offsets * K + k_offsets
            x = tl.load(X + offsets, mask=mask, other=0.0).to(cdtype)
            new_count = count_acc + mask.to(cdtype)
            delta = x - mean_acc
            mean_acc += tl.where(mask, delta / tl.maximum(new_count, 1.0), 0.0)
            m2_acc += tl.where(mask, delta * (x - mean_acc), 0.0)
            count_acc = new_count
        m2 = _std_merge_m2(mean_acc, count_acc, m2_acc, N, ASCEND, True)

    denom = N - correction
    var = m2 / tl.maximum(denom, 0.0)
    std_dev = sqrt_variance(var)
    out_offsets = pid_m * K + k_offsets
    tl.store(Out + out_offsets, std_dev.to(Out.dtype.element_ty), mask=k_offsets < K)


def std(x, dim=None, *, correction=None, keepdim=False):
    """Compute std for FP16, BF16, FP32 or FP64. None or empty dims reduce all.

    The variance divisor is max(reduction size - correction, 0).
    """
    logger.debug("GEMS STD")
    check_variance_dtype(x.dtype, "std")
    if x.ndim == 0 and dim is not None:
        # A scalar accepts axes 0 and -1 but has no physical dimension.
        # Reuse the checked backend std_mean rather than normalizing modulo 0.
        from flag_gems import std_mean_correction

        return std_mean_correction(x, dim, correction=correction, keepdim=keepdim)[0]

    effective_correction = 1.0 if correction is None else float(correction)
    dims = normalize_dims(x, dim)
    shape = [1 if d in dims else size for d, size in enumerate(x.shape)]
    final_shape = (
        shape if keepdim else [s for d, s in enumerate(shape) if d not in dims]
    )
    out = torch.empty(final_shape, device=x.device, dtype=x.dtype)
    N = 1
    for d in dims:
        N *= x.shape[d]
    if out.numel() == 0:
        return out
    if N == 0:
        return fill_scalar_(out, float("nan"))
    x = contiguous_cast(x)
    ascend = x.device.type == "npu"
    with torch_device_fn.device(x.device):
        if len(dims) == x.ndim:
            block = 1024
            chunks = triton.cdiv(N, block)
            dtype = accumulation_dtype(x.dtype)
            tmp_mean = torch.empty((chunks,), dtype=dtype, device=x.device)
            tmp_m2 = torch.empty_like(tmp_mean)
            _std_map_kernel[(chunks,)](x, tmp_mean, tmp_m2, N, block)
            _std_reduce_kernel[(1,)](
                tmp_mean,
                tmp_m2,
                out,
                N,
                effective_correction,
                chunks,
                min(1024, triton.next_power_of_2(chunks)),
                block,
                ASCEND=ascend,
            )
        elif len(dims) == 1:
            d = dims[0]
            M = 1
            for size in x.shape[:d]:
                M *= size
            K = 1
            for size in x.shape[d + 1 :]:
                K *= size
            if K == 1:
                _std_dim_kernel_inner[(M,)](
                    out, x, M, N, effective_correction, ASCEND=ascend
                )
            else:
                grid = lambda meta: (M, triton.cdiv(K, meta["TILE_K"]))
                _std_dim_kernel_non_inner[grid](
                    out, x, M, N, K, effective_correction, ASCEND=ascend
                )
        else:
            x = compress_dims(x, dims)
            M = out.numel()
            grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)
            _std_fused_dim_kernel[grid](x, out, N, 1, M, N, effective_correction)
    return out
