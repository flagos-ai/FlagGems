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
import math

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.std_mean import (
    _has_names,
    _std_backward_kunlun_grouped,
    std_mean_correction,
)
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
    std_backward_contract,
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


@triton.jit
def _std_pair_stats_kernel(
    X,
    Out,
    Mean,
    size,
    scale,
    KEEP_SHAPE: tl.constexpr,
    INNER_SIZE: tl.constexpr,
    X_STRIDE: tl.constexpr,
    PAIR_AXIS: tl.constexpr,
    STORE_MEAN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # For a real two-value group, std = abs(a - b) / sqrt(2 * dof).
    # Neither the moment nor its VJP needs a rounded FP32 group mean.
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < size
    x_offset = tl.full((BLOCK,), 0, tl.int64)
    for i in tl.static_range(len(KEEP_SHAPE)):
        coordinate = (offsets // INNER_SIZE[i]) % KEEP_SHAPE[i]
        x_offset += coordinate * X_STRIDE[i]
    a = tl.load(X + x_offset, mask=mask, other=0).to(tl.float32)
    b = tl.load(X + x_offset + X_STRIDE[PAIR_AXIS], mask=mask, other=0).to(tl.float32)
    difference = a - b
    # Halve first only when subtraction overflows for finite opposite signs.
    half_difference = a * 0.5 - b * 0.5
    std = tl.where(
        tl.abs(difference) < float("inf"),
        tl.abs(difference) * scale,
        tl.abs(half_difference) * (2.0 * scale),
    )
    finite = (tl.abs(a) < float("inf")) & (tl.abs(b) < float("inf"))
    tl.store(Out + offsets, tl.where(finite, std, float("nan")), mask=mask)
    if STORE_MEAN:
        tl.store(Mean + offsets, a * 0.5 + b * 0.5, mask=mask)


def _std_pair_axis(x, dims, dim, denominator):
    # The exact identity is structural (any axes/strides with reduction size
    # two). Keep existing empty-dim/DoF, named, lazy and other-dtype contracts.
    # Check structure first; the shared names guard also supports vendor builds
    # that do not expose the named-tensor API.
    if (
        x.dtype != torch.float32
        or (isinstance(dim, (tuple, list)) and not dim)
        or not math.isfinite(denominator)
        or not 2.0**-126 <= denominator <= (2.0 - 2.0**-23) * 2.0**127
        or math.prod(x.shape[d] for d in dims) != 2
        or x.is_neg()
        or _has_names(x)
    ):
        return -1
    return next(d for d in dims if x.shape[d] == 2)


def _std_pair_supported(x, dim, correction):
    """Shared eligibility gate for vendor std wrappers."""
    if x.dtype != torch.float32 or x.ndim == 0:
        return False
    if dim is not None and not isinstance(dim, (int, tuple, list)):
        return False
    if isinstance(dim, (tuple, list)) and any(not isinstance(d, int) for d in dim):
        return False
    dims = normalize_dims(x, dim)
    dof = math.prod(x.shape[d] for d in dims) - (
        1.0 if correction is None else float(correction)
    )
    return _std_pair_axis(x, dims, dim, dof) >= 0


def _std_pair_stats(x, dims, keepdim, pair_axis, scale, store_mean):
    keep_shape = tuple(1 if d in dims else n for d, n in enumerate(x.shape))
    output_shape = (
        keep_shape
        if keepdim
        else tuple(n for d, n in enumerate(x.shape) if d not in dims)
    )
    std = torch.empty(output_shape, device=x.device, dtype=x.dtype)
    mean = torch.empty_like(std) if store_mean else std
    if std.numel():
        inner_size = tuple(math.prod(keep_shape[i + 1 :]) for i in range(x.ndim))
        with torch_device_fn.device(x.device):
            _std_pair_stats_kernel[(triton.cdiv(std.numel(), 256),)](
                x,
                std,
                mean,
                std.numel(),
                scale,
                KEEP_SHAPE=keep_shape,
                INNER_SIZE=inner_size,
                X_STRIDE=tuple(x.stride()),
                PAIR_AXIS=pair_axis,
                STORE_MEAN=store_mean,
                BLOCK=256,
            )
    return std, mean


@triton.jit
def _std_backward_block(
    block_id,
    x,
    mean,
    std,
    grad_std,
    grad_mean,
    out,
    denominator,
    count,
    pair_scale,
    SHAPE: tl.constexpr,
    size,
    INNER_SIZE: tl.constexpr,
    X_STRIDE: tl.constexpr,
    MEAN_STRIDE: tl.constexpr,
    STD_STRIDE: tl.constexpr,
    GRAD_STD_STRIDE: tl.constexpr,
    GRAD_MEAN_STRIDE: tl.constexpr,
    HAS_GRAD_STD: tl.constexpr,
    HAS_GRAD_MEAN: tl.constexpr,
    NATIVE_EMPTY_DIM_CORRECTION_ONE: tl.constexpr,
    PROPAGATE_EMPTY_DIM_NAN: tl.constexpr,
    GLOBAL_COMPLEX_NAN: tl.constexpr,
    PAIR_AXIS: tl.constexpr,
    ENFLAME_PAIR: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDE_BLOCK_ID: tl.constexpr,
):
    if WIDE_BLOCK_ID:
        offsets = tl.full((), block_id, tl.int64) * BLOCK + tl.arange(0, BLOCK)
    elif PAIR_AXIS >= 0:
        offsets = block_id.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    else:
        offsets = block_id * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < size
    x_offset = tl.full((BLOCK,), 0, tl.int64)
    mean_offset = tl.full((BLOCK,), 0, tl.int64)
    std_offset = tl.full((BLOCK,), 0, tl.int64)
    grad_std_offset = tl.full((BLOCK,), 0, tl.int64)
    grad_mean_offset = tl.full((BLOCK,), 0, tl.int64)
    for i in tl.static_range(len(SHAPE)):
        coordinate = (offsets // INNER_SIZE[i]) % SHAPE[i]
        x_offset += coordinate * X_STRIDE[i]
        mean_offset += coordinate * MEAN_STRIDE[i]
        std_offset += coordinate * STD_STRIDE[i]
        grad_std_offset += coordinate * GRAD_STD_STRIDE[i]
        grad_mean_offset += coordinate * GRAD_MEAN_STRIDE[i]
    x_value = tl.load(x + x_offset, mask=mask, other=0)
    compute_dtype = tl.float64 if x.dtype.element_ty == tl.float64 else tl.float32
    result = tl.full((BLOCK,), 0.0, compute_dtype)
    if HAS_GRAD_MEAN:
        grad_mean_value = tl.load(grad_mean + grad_mean_offset, mask=mask, other=0)
        result += grad_mean_value.to(compute_dtype) / count
    if HAS_GRAD_STD:
        mean_value = tl.load(mean + mean_offset, mask=mask, other=0)
        grad_std_value = tl.load(grad_std + grad_std_offset, mask=mask, other=0)
        delta = x_value.to(compute_dtype) - mean_value.to(compute_dtype)
        if NATIVE_EMPTY_DIM_CORRECTION_ONE:
            invalid_delta = delta == 0
            if PROPAGATE_EMPTY_DIM_NAN:
                std_value = tl.load(std + std_offset, mask=mask, other=0)
                invalid_delta = (
                    invalid_delta | (delta != delta) | (std_value != std_value)
                )
            std_part = tl.where(
                invalid_delta,
                float("nan"),
                tl.where(delta > 0, float("inf"), -float("inf"))
                * grad_std_value.to(compute_dtype),
            )
        else:
            std_value = tl.load(std + std_offset, mask=mask, other=0)
            if GLOBAL_COMPLEX_NAN:
                # ATen promotes a real NaN to complex for a global reduction.
                std_part = tl.where(offsets % 2 == 0, float("nan"), 0.0)
            else:
                if ENFLAME_PAIR:
                    # A std saved by _std_pair_stats is either zero, NaN,
                    # positive finite (both inputs finite and unequal), or Inf.
                    # In the last case the original quotient is numerator/Inf:
                    # finite numerator gives a signed zero, otherwise NaN.
                    # Keep the bit-level sign and avoid the redundant vector
                    # divide in the Enflame pair path that failed ISA linking.
                    numerator = grad_std_value.to(compute_dtype) * delta
                    bits = numerator.to(tl.uint32, bitcast=True)
                    signed_zero = (bits & 0x80000000).to(tl.float32, bitcast=True)
                    finite = (bits & 0x7F800000) != 0x7F800000
                    std_bits = std_value.to(tl.uint32, bitcast=True)
                    std_is_zero = (std_bits & 0x7FFFFFFF) == 0
                    std_part = tl.where(
                        (std_bits == 0x7F800000) & finite,
                        signed_zero,
                        float("nan"),
                    )
                else:
                    std_part = (
                        grad_std_value.to(compute_dtype)
                        * delta
                        / (denominator * std_value.to(compute_dtype))
                    )
                if PAIR_AXIS >= 0:
                    coordinate = (offsets // INNER_SIZE[PAIR_AXIS]) % 2
                    other = tl.load(
                        x + x_offset + (1 - 2 * coordinate) * X_STRIDE[PAIR_AXIS],
                        mask=mask,
                        other=0,
                    ).to(compute_dtype)
                    current = x_value.to(compute_dtype)
                    if ENFLAME_PAIR:
                        # The compiler can lower a vector float comparison to
                        # unsupported isnormal/signbit library calls. Compare
                        # IEEE FP32 encodings instead: normalize signed zeros,
                        # exclude nonfinite inputs, then reverse negative keys.
                        # This retains subnormals and the ordered finite result.
                        current_bits = current.to(tl.uint32, bitcast=True)
                        other_bits = other.to(tl.uint32, bitcast=True)
                        current_abs = current_bits & 0x7FFFFFFF
                        other_abs = other_bits & 0x7FFFFFFF
                        current_bits = tl.where(current_abs == 0, 0, current_bits)
                        other_bits = tl.where(other_abs == 0, 0, other_bits)
                        valid_pair = (
                            (std_bits > 0)
                            & (std_bits < 0x7F800000)
                            & (current_abs < 0x7F800000)
                            & (other_abs < 0x7F800000)
                        )
                        current_key = tl.where(
                            (current_bits & 0x80000000) != 0,
                            current_bits ^ 0xFFFFFFFF,
                            current_bits | 0x80000000,
                        )
                        other_key = tl.where(
                            (other_bits & 0x80000000) != 0,
                            other_bits ^ 0xFFFFFFFF,
                            other_bits | 0x80000000,
                        )
                        greater = current_key > other_key
                        unequal = current_bits != other_bits
                    else:
                        valid_pair = (
                            (tl.abs(current) < float("inf"))
                            & (tl.abs(other) < float("inf"))
                            & (std_value > 0)
                            & (std_value < float("inf"))
                        )
                        greater = current > other
                        unequal = current != other
                    # Use the exact pair VJP for finite unequal inputs.
                    # Preserve the existing zero/nonfinite saved-state branch.
                    direction = tl.where(greater, 1.0, -1.0)
                    pair_part = (
                        grad_std_value.to(compute_dtype) * direction * pair_scale
                    )
                    std_part = tl.where(valid_pair & unequal, pair_part, std_part)
                if ENFLAME_PAIR:
                    std_part = tl.where(std_is_zero, 0.0, std_part)
                else:
                    std_part = tl.where(std_value == 0, 0.0, std_part)
        result += std_part
    tl.store(out + offsets, result, mask=mask)


@triton.jit
def _std_backward_kernel(
    x,
    mean,
    std,
    grad_std,
    grad_mean,
    out,
    denominator,
    count,
    pair_scale,
    SHAPE: tl.constexpr,
    size,
    INNER_SIZE: tl.constexpr,
    X_STRIDE: tl.constexpr,
    MEAN_STRIDE: tl.constexpr,
    STD_STRIDE: tl.constexpr,
    GRAD_STD_STRIDE: tl.constexpr,
    GRAD_MEAN_STRIDE: tl.constexpr,
    HAS_GRAD_STD: tl.constexpr,
    HAS_GRAD_MEAN: tl.constexpr,
    NATIVE_EMPTY_DIM_CORRECTION_ONE: tl.constexpr,
    PROPAGATE_EMPTY_DIM_NAN: tl.constexpr,
    GLOBAL_COMPLEX_NAN: tl.constexpr,
    PAIR_AXIS: tl.constexpr,
    ENFLAME_PAIR: tl.constexpr,
    BLOCK: tl.constexpr,
    GRID_STRIDE: tl.constexpr,
):
    if GRID_STRIDE:
        # Enflame limits grid.x to 65535. Large real/complex view reductions
        # distribute all logical blocks across the legal launch grid.
        num_blocks = tl.cdiv(size.to(tl.int64), BLOCK)
        for block_id in range(
            tl.program_id(0).to(tl.int64), num_blocks, tl.num_programs(0)
        ):
            _std_backward_block(
                block_id,
                x,
                mean,
                std,
                grad_std,
                grad_mean,
                out,
                denominator,
                count,
                pair_scale,
                SHAPE,
                size,
                INNER_SIZE,
                X_STRIDE,
                MEAN_STRIDE,
                STD_STRIDE,
                GRAD_STD_STRIDE,
                GRAD_MEAN_STRIDE,
                HAS_GRAD_STD,
                HAS_GRAD_MEAN,
                NATIVE_EMPTY_DIM_CORRECTION_ONE,
                PROPAGATE_EMPTY_DIM_NAN,
                GLOBAL_COMPLEX_NAN,
                PAIR_AXIS,
                ENFLAME_PAIR,
                BLOCK,
                True,
            )
    else:
        _std_backward_block(
            tl.program_id(0),
            x,
            mean,
            std,
            grad_std,
            grad_mean,
            out,
            denominator,
            count,
            pair_scale,
            SHAPE,
            size,
            INNER_SIZE,
            X_STRIDE,
            MEAN_STRIDE,
            STD_STRIDE,
            GRAD_STD_STRIDE,
            GRAD_MEAN_STRIDE,
            HAS_GRAD_STD,
            HAS_GRAD_MEAN,
            NATIVE_EMPTY_DIM_CORRECTION_ONE,
            PROPAGATE_EMPTY_DIM_NAN,
            GLOBAL_COMPLEX_NAN,
            PAIR_AXIS,
            ENFLAME_PAIR,
            BLOCK,
            False,
        )


def _std_backward_impl(
    x,
    mean,
    std,
    grad_std,
    grad_mean,
    keep_shape,
    denominator,
    count,
    native_empty_dim_correction_one=False,
    global_complex_nan=False,
    pair_axis=-1,
    pair_scale=0.0,
):
    mean = mean.reshape(keep_shape)
    std = std.reshape(keep_shape)
    shape = tuple(x.shape)
    input_shape = shape
    is_complex = x.is_complex()
    if (
        x.dtype == torch.complex64
        and runtime.device.vendor_name == "enflame"
        and grad_mean is None
        and grad_std is not None
        and x.is_contiguous()
        and grad_std.is_contiguous()
        and runtime.backend.BackendArchEvent().arch == "gcu300"
        and not native_empty_dim_correction_one
        and not global_complex_nan
        and pair_axis < 0
    ):
        reduced = [i for i, size in enumerate(shape) if size != keep_shape[i]]
        if reduced and all(
            size == 1 for size in keep_shape[reduced[0] : reduced[-1] + 1]
        ):
            from flag_gems.runtime.backend._enflame.gcu300.ops.std import (
                _std_backward_complex_contiguous,
            )

            result = _std_backward_complex_contiguous(
                x,
                mean,
                std,
                grad_std.reshape(keep_shape),
                reduced[0],
                reduced[-1],
                denominator,
            )
            if result is not None:
                return result
    if is_complex:
        x = torch.view_as_real(x)
        mean = torch.view_as_real(mean)
        std = std.unsqueeze(-1)
        shape = shape + (2,)
    expanded_shape = input_shape + ((2,) if is_complex else ())
    mean = mean.expand(expanded_shape)
    std = std.expand(expanded_shape)
    if grad_std is not None:
        grad_std = grad_std.reshape(keep_shape)
        if is_complex:
            grad_std = grad_std.unsqueeze(-1)
        grad_std = grad_std.expand(expanded_shape)
    if grad_mean is not None:
        grad_mean = grad_mean.reshape(keep_shape)
        if is_complex:
            grad_mean = torch.view_as_real(grad_mean)
        grad_mean = grad_mean.expand(expanded_shape)
    grad = torch.empty(shape, dtype=x.dtype, device=x.device)
    if (
        runtime.device.vendor_name == "kunlunxin"
        and not is_complex
        and count > 1
        and grad.numel() > count
        and not native_empty_dim_correction_one
        and pair_axis < 0
    ):
        return _std_backward_kunlun_grouped(
            x, mean, std, grad_std, grad_mean, grad, keep_shape, denominator, count
        )
    if grad.numel():
        inner_size = tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))
        num_blocks = triton.cdiv(grad.numel(), 256)
        # Keep the existing single-block dispatch unless this backend's
        # hardware limit requires a bounded grid-stride launch.
        grid_stride = runtime.device.vendor_name == "enflame" and num_blocks > 65535
        grid_x = 65535 if grid_stride else num_blocks
        _std_backward_kernel[(grid_x,)](
            x,
            mean,
            std,
            grad_std,
            grad_mean,
            grad,
            denominator,
            count,
            pair_scale,
            SHAPE=shape,
            size=grad.numel(),
            INNER_SIZE=inner_size,
            X_STRIDE=tuple(x.stride()),
            MEAN_STRIDE=tuple(mean.stride()),
            STD_STRIDE=tuple(std.stride()),
            GRAD_STD_STRIDE=(
                tuple(grad_std.stride()) if grad_std is not None else (0,) * len(shape)
            ),
            GRAD_MEAN_STRIDE=(
                tuple(grad_mean.stride())
                if grad_mean is not None
                else (0,) * len(shape)
            ),
            HAS_GRAD_STD=grad_std is not None,
            HAS_GRAD_MEAN=grad_mean is not None,
            NATIVE_EMPTY_DIM_CORRECTION_ONE=native_empty_dim_correction_one,
            PROPAGATE_EMPTY_DIM_NAN=native_empty_dim_correction_one and not is_complex,
            GLOBAL_COMPLEX_NAN=global_complex_nan,
            PAIR_AXIS=pair_axis,
            ENFLAME_PAIR=runtime.device.vendor_name == "enflame" and pair_axis >= 0,
            BLOCK=256,
            GRID_STRIDE=grid_stride,
        )
    if is_complex:
        grad = torch.view_as_complex(grad)
    return grad


def std_backward(
    x,
    mean,
    std,
    grad_output,
    keep_shape,
    denominator,
    count,
    *,
    native_empty_dim_correction_one=False,
    global_complex_nan=False,
    pair_axis=-1,
    pair_scale=0.0,
):
    """Compute the std VJP using tensors and reduction state saved in forward."""
    logger.debug("GEMS STD_BACKWARD")
    return _std_backward_impl(
        x,
        mean,
        std,
        grad_output,
        None,
        keep_shape,
        denominator,
        count,
        native_empty_dim_correction_one=native_empty_dim_correction_one,
        global_complex_nan=global_complex_nan,
        pair_axis=pair_axis,
        pair_scale=pair_scale,
    )


class _Std(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dim, correction, keepdim):
        dims = normalize_dims(x, dim)
        n = 1
        for d in dims:
            n *= x.shape[d]
        ctx.count = n if runtime.device.vendor_name == "kunlunxin" else 1
        # Standalone std uses the signed explicit-axis divisor for both
        # components. At N == correction the gradients are NaN, whereas
        # N < correction and an infinite std give zero for finite gradients.
        (
            ctx.denominator,
            ctx.native_empty_dim_correction_one,
            _,
            _,
        ) = std_backward_contract(n, x.ndim, dim, dims, correction, is_complex=False)
        ctx.global_complex_nan = (
            x.is_complex() and (dim is None or x.ndim == 0) and ctx.denominator == 0
        )
        ctx.keep_shape = [1 if d in dims else size for d, size in enumerate(x.shape)]
        ctx.pair_axis = _std_pair_axis(x, dims, dim, ctx.denominator)
        ctx.pair_scale = math.sqrt(0.5 / ctx.denominator) if ctx.pair_axis >= 0 else 0.0
        if ctx.pair_axis >= 0:
            std, mean = _std_pair_stats(
                x, dims, keepdim, ctx.pair_axis, ctx.pair_scale, True
            )
        else:
            std, mean = std_mean_correction(
                x, dims, correction=correction, keepdim=keepdim
            )
        ctx.save_for_backward(x, mean, std)
        return std

    @staticmethod
    def backward(ctx, grad_output):
        x, mean, std = ctx.saved_tensors
        grad = std_backward(
            x,
            mean,
            std,
            grad_output,
            ctx.keep_shape,
            ctx.denominator,
            ctx.count,
            native_empty_dim_correction_one=ctx.native_empty_dim_correction_one,
            global_complex_nan=ctx.global_complex_nan,
            pair_axis=ctx.pair_axis,
            pair_scale=ctx.pair_scale,
        )
        return grad, None, None, None


def std(x, dim=None, *, correction=None, keepdim=False):
    """Compute std for FP16, BF16, FP32, FP64, complex64 or complex128.

    None or empty dims reduce all. Complex inputs produce real outputs.
    The variance divisor is max(reduction size - correction, 0).
    """
    logger.debug("GEMS STD")
    is_supported_complex = x.dtype in (torch.complex64, torch.complex128)
    if is_supported_complex:
        # Std is invariant under conjugation and negation. Clear conjugation
        # first because view_as_real cannot take an unresolved conjugate.
        if x.is_conj():
            x = x.conj()
        if x.is_neg():
            if runtime.device.vendor_name in ("enflame", "kunlunxin"):
                # GCU and XPU lack complex negation in NegViewBackward.
                x = torch.view_as_complex(torch.view_as_real(x)._neg_view())
            else:
                x = x._neg_view()
    else:
        check_variance_dtype(x.dtype, "std")
    if torch.is_grad_enabled() and x.requires_grad:
        return _Std.apply(x, dim, correction, keepdim)
    if is_supported_complex:
        return std_mean_correction(x, dim, correction=correction, keepdim=keepdim)[0]
    return _std_impl(x, dim=dim, correction=correction, keepdim=keepdim)


def _std_impl(x, dim=None, *, correction=None, keepdim=False):
    if x.ndim == 0 and dim is not None:
        return std_mean_correction(x, dim, correction=correction, keepdim=keepdim)[0]

    effective_correction = 1.0 if correction is None else float(correction)
    dims = normalize_dims(x, dim)
    extent = math.prod(x.shape[d] for d in dims)
    denominator = extent - effective_correction
    pair_axis = _std_pair_axis(x, dims, dim, denominator)
    if pair_axis >= 0:
        return _std_pair_stats(
            x, dims, keepdim, pair_axis, math.sqrt(0.5 / denominator), False
        )[0]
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
