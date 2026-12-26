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
from flag_gems.ops.std_mean import _normalize_dims, std_mean_correction
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry

logger = logging.getLogger(__name__)


@triton.jit
def _std_map_kernel(X, Tmp_sum, Tmp_sum_sq, N, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offset < N
    x = tl.load(X + offset, mask=mask, other=0.0).to(tl.float32)
    sum_val = tl.sum(x, axis=0)
    sum_sq_val = tl.sum(x * x, axis=0)
    tl.store(Tmp_sum + pid, sum_val)
    tl.store(Tmp_sum_sq + pid, sum_sq_val)


@triton.jit(do_not_specialize=["correction"])
def _std_reduce_kernel(
    Tmp_sum, Tmp_sum_sq, Out, N, correction, BLOCK_NUM, BLOCK_SIZE: tl.constexpr
):
    total_sum_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    total_sum_sq_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for off in range(0, BLOCK_NUM, BLOCK_SIZE):
        offset = off + tl.arange(0, BLOCK_SIZE)
        mask = offset < BLOCK_NUM
        tmp_sum_vals = tl.load(Tmp_sum + offset, mask=mask, other=0.0).to(tl.float32)
        tmp_sum_sq_vals = tl.load(Tmp_sum_sq + offset, mask=mask, other=0.0).to(
            tl.float32
        )
        total_sum_acc += tmp_sum_vals
        total_sum_sq_acc += tmp_sum_sq_vals
    total_sum = tl.sum(total_sum_acc, axis=0)
    total_sum_sq = tl.sum(total_sum_sq_acc, axis=0)
    mean = total_sum / N
    var = (total_sum_sq / N) - (mean * mean)
    var = var * N / (N - correction)
    safe_var = tl.maximum(var, 0.0)
    std_dev = tl.sqrt(safe_var)
    tl.store(Out, std_dev.to(Out.dtype.element_ty))


@triton.autotune(configs=runtime.get_tuned_config("naive_reduction"), key=["M", "N"])
@triton.jit(do_not_specialize=["correction"])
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
    pid_group = tl.program_id(axis=0)
    start_row = pid_group * BLOCK_M
    row_offsets = start_row + tl.arange(0, BLOCK_M)
    row_mask = row_offsets < M

    mean_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    x_row_ptrs = X + row_offsets[:, None] * stride_x_row

    for off in range(0, N, BLOCK_N):
        col_offsets = off + tl.arange(0, BLOCK_N)
        col_mask = col_offsets < N
        x_ptrs = x_row_ptrs + col_offsets[None, :] * stride_x_col
        final_mask = row_mask[:, None] & col_mask[None, :]
        x = tl.load(x_ptrs, mask=final_mask, other=0.0)
        mean_acc += x.to(tl.float32)

    mean = tl.sum(mean_acc, axis=1) / N

    var_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        col_offsets = off + tl.arange(0, BLOCK_N)
        col_mask = col_offsets < N
        x_ptrs = x_row_ptrs + col_offsets[None, :] * stride_x_col
        final_mask = row_mask[:, None] & col_mask[None, :]
        x = tl.load(x_ptrs, mask=final_mask, other=0.0)
        diff = x.to(tl.float32) - mean[:, None]
        var_acc += tl.where(final_mask, diff * diff, 0.0)

    var = tl.sum(var_acc, axis=1)

    denom = N - correction
    var = var / tl.maximum(denom, 1e-12)
    safe_var = tl.maximum(var, 0.0)
    std_dev = tl.sqrt(safe_var)

    out_ptrs = Out + row_offsets
    tl.store(out_ptrs, std_dev.to(Out.dtype.element_ty), mask=row_mask)


@libentry()
@triton.heuristics(runtime.get_heuristic_config("softmax_inner"))
@triton.jit(do_not_specialize=["correction"])
def _std_dim_kernel_inner(
    Out,
    X,
    M,
    N,
    correction,
    TILE_N: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
):
    pid_m = tl.program_id(0)
    row = X + pid_m * N

    if ONE_TILE_PER_CTA:
        # The whole row fits in one tile: load once, reuse for mean and M2.
        n_offsets = tl.arange(0, TILE_N)
        mask = n_offsets < N
        x = tl.load(row + n_offsets, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / N
        diff = x - mean
        m2 = tl.sum(tl.where(mask, diff * diff, 0.0), axis=0)
    else:
        # Single-read Welford. The old code read the whole row twice (once for
        # the mean, once for the squared deviations), doubling global-memory
        # traffic, which dominated the runtime on large rows. Here each lane
        # streams a running (count, mean, M2) over its own elements with no
        # cross-lane reduction inside the loop, and the lanes are merged once at
        # the end with a numerically stable Chan combine. The parallel merge is
        # written with single-source tl.sum reductions instead of a multi-source
        # tl.reduce, which some backends (e.g. Ascend) do not support.
        count_acc = tl.zeros((TILE_N,), dtype=tl.float32)
        mean_acc = tl.zeros((TILE_N,), dtype=tl.float32)
        m2_acc = tl.zeros((TILE_N,), dtype=tl.float32)
        for start_n in range(0, N, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)
            mask = n_offsets < N
            x = tl.load(row + n_offsets, mask=mask, other=0.0).to(tl.float32)
            new_count = count_acc + mask.to(tl.float32)
            delta = x - mean_acc
            mean_acc += tl.where(mask, delta / tl.maximum(new_count, 1.0), 0.0)
            m2_acc += tl.where(mask, delta * (x - mean_acc), 0.0)
            count_acc = new_count
        total_count = tl.sum(count_acc, axis=0)
        lane = tl.arange(0, TILE_N)
        ref = tl.sum(tl.where(lane == 0, mean_acc, 0.0), axis=0)
        mean = ref + tl.sum((mean_acc - ref) * count_acc, axis=0) / tl.maximum(
            total_count, 1.0
        )
        delta = tl.where(count_acc > 0, mean_acc - mean, 0.0)
        m2 = tl.sum(m2_acc + count_acc * delta * delta, axis=0)

    denom = N - correction
    var = m2 / tl.maximum(denom, 1e-12)
    std_dev = tl.sqrt(tl.maximum(var, 0.0))
    tl.store(Out + pid_m, std_dev.to(Out.dtype.element_ty), mask=pid_m < M)


@libentry()
@triton.heuristics(runtime.get_heuristic_config("softmax_non_inner"))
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
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    k_offsets = pid_k * TILE_K + tl.arange(0, TILE_K)[None, :]

    if ONE_TILE_PER_CTA:
        # The whole reduced dim fits in one tile: load once, reuse for mean/M2.
        n_offsets = tl.arange(0, TILE_N)[:, None]
        mask = (n_offsets < N) & (k_offsets < K)
        offsets = pid_m * N * K + n_offsets * K + k_offsets
        x = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0, keep_dims=True) / N
        diff = x - mean
        m2 = tl.sum(tl.where(mask, diff * diff, 0.0), axis=0, keep_dims=True)
    else:
        # Single-read Welford (see the inner kernel). Each (n_lane, k) slot
        # streams a running (count, mean, M2) with no cross-lane reduction in
        # the loop; the n lanes are merged once at the end with the stable Chan
        # combine expressed via single-source tl.sum reductions (multi-source
        # tl.reduce is unsupported on some backends such as Ascend).
        count_acc = tl.zeros((TILE_N, TILE_K), dtype=tl.float32)
        mean_acc = tl.zeros((TILE_N, TILE_K), dtype=tl.float32)
        m2_acc = tl.zeros((TILE_N, TILE_K), dtype=tl.float32)
        for start_n in range(0, N, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)[:, None]
            mask = (n_offsets < N) & (k_offsets < K)
            offsets = pid_m * N * K + n_offsets * K + k_offsets
            x = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)
            new_count = count_acc + mask.to(tl.float32)
            delta = x - mean_acc
            mean_acc += tl.where(mask, delta / tl.maximum(new_count, 1.0), 0.0)
            m2_acc += tl.where(mask, delta * (x - mean_acc), 0.0)
            count_acc = new_count
        total_count = tl.sum(count_acc, axis=0, keep_dims=True)
        lane = tl.arange(0, TILE_N)[:, None]
        ref = tl.sum(tl.where(lane == 0, mean_acc, 0.0), axis=0, keep_dims=True)
        mean = ref + tl.sum(
            (mean_acc - ref) * count_acc, axis=0, keep_dims=True
        ) / tl.maximum(total_count, 1.0)
        delta = tl.where(count_acc > 0, mean_acc - mean, 0.0)
        m2 = tl.sum(m2_acc + count_acc * delta * delta, axis=0, keep_dims=True)

    denom = N - correction
    var = m2 / tl.maximum(denom, 1e-12)
    std_dev = tl.sqrt(tl.maximum(var, 0.0))
    out_offsets = pid_m * K + k_offsets
    tl.store(Out + out_offsets, std_dev.to(Out.dtype.element_ty), mask=k_offsets < K)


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
    ZERO_STD_GRAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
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
            std_part = tl.where(
                delta == 0,
                float("nan"),
                tl.where(delta > 0, float("inf"), -float("inf"))
                * grad_std_value.to(compute_dtype),
            )
        else:
            std_value = tl.load(std + std_offset, mask=mask, other=0)
            if ZERO_STD_GRAD:
                std_part = tl.where(
                    std_value == std_value,
                    tl.full((BLOCK,), 0.0, compute_dtype),
                    float("nan"),
                )
            else:
                std_part = (
                    grad_std_value.to(compute_dtype)
                    * delta
                    / (denominator * std_value.to(compute_dtype))
                )
                std_part = tl.where(std_value == 0, 0.0, std_part)
        result += std_part
    tl.store(out + offsets, result, mask=mask)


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
    zero_std_grad=False,
):
    mean = mean.reshape(keep_shape)
    std = std.reshape(keep_shape)
    shape = tuple(x.shape)
    input_shape = shape
    is_complex = x.is_complex()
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
    if grad.numel():
        inner_size = tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))
        _std_backward_kernel[(triton.cdiv(grad.numel(), 256),)](
            x,
            mean,
            std,
            grad_std,
            grad_mean,
            grad,
            denominator,
            count,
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
            ZERO_STD_GRAD=zero_std_grad,
            BLOCK=256,
        )
    if is_complex:
        grad = torch.view_as_complex(grad)
    return grad


class _Std(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dim, correction, keepdim):
        dims = _normalize_dims(dim, x.ndim)
        n = 1
        for d in dims:
            n *= x.shape[d]
        effective_correction = 1.0 if correction is None else correction
        ctx.denominator = max(0.0, n - effective_correction)
        # ATen's empty-dim backward uses 1 - correction as the denominator
        # (with correction=0 treated as 1), rather than N - correction.
        if isinstance(dim, (tuple, list)) and len(dim) == 0:
            ctx.denominator = (
                1.0 if effective_correction == 0 else 1.0 - effective_correction
            )
        ctx.keep_shape = [1 if d in dims else size for d, size in enumerate(x.shape)]
        ctx.native_empty_dim_correction_one = (
            isinstance(dim, (tuple, list))
            and len(dim) == 0
            and effective_correction == 1.0
        )
        ctx.zero_std_grad = (
            dim is not None
            and not (isinstance(dim, (tuple, list)) and len(dim) == 0)
            and dims[-1] == x.ndim - 1
            and n - effective_correction <= 0
        )
        std, mean = std_mean_correction(x, dims, correction=correction, keepdim=keepdim)
        ctx.save_for_backward(x, mean, std)
        return std

    @staticmethod
    def backward(ctx, grad_output):
        x, mean, std = ctx.saved_tensors
        grad = _std_backward_impl(
            x,
            mean,
            std,
            grad_output,
            None,
            ctx.keep_shape,
            ctx.denominator,
            1,
            native_empty_dim_correction_one=ctx.native_empty_dim_correction_one,
            zero_std_grad=ctx.zero_std_grad,
        )
        return grad, None, None, None


def std(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS STD")
    if torch.is_grad_enabled() and x.requires_grad:
        return _Std.apply(x, dim, correction, keepdim)
    return _std_impl(x, dim=dim, correction=correction, keepdim=keepdim)


def _std_impl(x, dim=None, *, correction=None, keepdim=False):
    effective_correction = 1.0 if correction is None else float(correction)
    original_shape = x.shape
    input_ndim = x.ndim

    dims = _normalize_dims(dim, input_ndim)
    N = 1
    for d in dims:
        N *= x.shape[d]
    if N == 0 or N - effective_correction <= 0:
        return std_mean_correction(x, dims, correction=correction, keepdim=keepdim)[0]
    if dim is None or (isinstance(dim, (tuple, list)) and not dim) or input_ndim == 0:
        N = x.numel()
        if N == 0 or N - effective_correction <= 0:
            return torch.full([], float("nan"), device=x.device, dtype=x.dtype)
        if N == 1 and effective_correction == 0.0:
            out = torch.zeros([], device=x.device, dtype=x.dtype)
            return out.view([1] * input_ndim) if keepdim else out

        BLOCK_N_MAP = 1024
        BLOCK_NUM = triton.cdiv(N, BLOCK_N_MAP)
        tmp_sum = torch.empty((BLOCK_NUM,), dtype=torch.float32, device=x.device)
        tmp_sum_sq = torch.empty((BLOCK_NUM,), dtype=torch.float32, device=x.device)
        out = torch.empty([], device=x.device, dtype=x.dtype)
        BLOCK_SIZE_REDUCE = 1024
        with torch_device_fn.device(x.device):
            _std_map_kernel[(BLOCK_NUM,)](
                x.contiguous(), tmp_sum, tmp_sum_sq, N, BLOCK_N_MAP
            )
            _std_reduce_kernel[(1,)](
                tmp_sum,
                tmp_sum_sq,
                out,
                N,
                effective_correction,
                BLOCK_NUM,
                BLOCK_SIZE_REDUCE,
            )
        return out.view([1] * input_ndim) if keepdim else out

    else:
        dim_list_normalized = dims

        if len(dim_list_normalized) == 1:
            dim0 = dim_list_normalized[0]
            shape = list(original_shape)
            N = shape[dim0]
            M = 1
            for size in shape[:dim0]:
                M *= size
            K = 1
            for size in shape[dim0 + 1 :]:
                K *= size
            shape[dim0] = 1

            if M * N * K > 0 and (N - effective_correction <= 0):
                final_shape = shape if keepdim else shape[:dim0] + shape[dim0 + 1 :]
                return torch.full(
                    final_shape,
                    float("nan"),
                    device=x.device,
                    dtype=x.dtype,
                )

            if N == 1 and effective_correction == 0.0:
                final_shape = shape if keepdim else shape[:dim0] + shape[dim0 + 1 :]
                return torch.zeros(final_shape, device=x.device, dtype=x.dtype)

            out = torch.empty(shape, device=x.device, dtype=x.dtype)
            if M * N * K == 0:
                return out.squeeze(dim=dim0) if not keepdim else out

            x_contiguous = x.contiguous()
            with torch_device_fn.device(x.device):
                if K > 1:
                    grid = lambda META: (M, triton.cdiv(K, META["TILE_K"]), 1)
                    _std_dim_kernel_non_inner[grid](
                        out,
                        x_contiguous,
                        M,
                        N,
                        K,
                        effective_correction,
                    )
                else:
                    grid = (M, 1, 1)
                    _std_dim_kernel_inner[grid](
                        out,
                        x_contiguous,
                        M,
                        N,
                        effective_correction,
                    )

            return out.squeeze(dim=dim0) if not keepdim else out

        x_view = dim_compress(x, dim_list_normalized)

        N = 1
        for d in dim_list_normalized:
            N *= original_shape[d]
        M = x.numel() // N

        stride_x_row, stride_x_col = N, 1

        output_shape_kept = list(original_shape)
        for d in dim_list_normalized:
            output_shape_kept[d] = 1

        if M * N > 0 and (N - effective_correction <= 0):
            final_shape = [
                s for i, s in enumerate(original_shape) if i not in dim_list_normalized
            ]
            return torch.full(
                final_shape if not keepdim else output_shape_kept,
                float("nan"),
                device=x.device,
                dtype=x.dtype,
            )

        out = torch.empty(output_shape_kept, device=x.device, dtype=x.dtype)
        if M * N == 0:
            return out.squeeze(dim=tuple(dim_list_normalized)) if not keepdim else out

        grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]),)

        _std_fused_dim_kernel[grid](
            x_view, out.view(M), stride_x_row, stride_x_col, M, N, effective_correction
        )

        return out.squeeze(dim=tuple(dim_list_normalized)) if not keepdim else out
