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
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@triton.jit
def welford_func(mean_x, count_x, M_x, mean_y, count_y, M_y):
    count = count_x + count_y
    _count = tl.maximum(count, 1)
    mc_x = mean_x * count_x
    mc_y = mean_y * count_y
    mean = (mc_x + mc_y) / _count
    M = M_x + mc_x * mean_x + M_y + mc_y * mean_y - count * mean * mean
    return mean, count, M


@libentry()
@triton.jit(do_not_specialize=["correction", "M", "N"])
def var_mean_welford_kernel(
    X,
    Var,
    Mean,
    M,
    N,
    correction,
    BLOCK_N: tl.constexpr,
):
    # One row per program to avoid autotune correctness issues on some backends.
    pid = ext.program_id(0)
    X = X + pid * N
    Var = Var + pid
    Mean = Mean + pid

    _sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X + cols, mask, other=0.0).to(tl.float32)
        _sum += x
    mean = tl.sum(_sum) / N

    _acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X + cols, mask, other=0.0).to(tl.float32)
        diff = tl.where(mask, x - mean, 0.0)
        _acc += diff * diff
    var = tl.sum(_acc) / (N - correction)
    # Write mean / var
    tl.store(Mean, mean)
    tl.store(Var, var)


@libentry()
@triton.jit
def var_mean_kernel_1(
    X,
    Acc,
    Average,
    Count,
    N,
    BLOCK_N: tl.constexpr,
):
    # Map the program id to the row of X it should compute.
    pid = ext.program_id(0)
    offset = pid * BLOCK_N + tl.arange(0, BLOCK_N)

    X = X + offset
    Acc = Acc + pid
    Average = Average + pid
    Count = Count + pid
    mask = offset < N

    x = tl.load(X, mask, other=0.0).to(tl.float32)

    count = tl.sum(mask.to(tl.float32))
    average = tl.sum(x) / count
    acc = tl.sum(x * x) - count * average * average

    tl.store(Average, average)
    tl.store(Acc, acc)
    tl.store(Count, count)


@libentry()
@triton.heuristics(runtime.get_heuristic_config("var_mean"))
@triton.jit(do_not_specialize=["correction"])
def var_mean_kernel_2(
    Acc,
    Average,
    Count,
    Var,
    Mean,
    N,
    correction,
    BLOCK_NUM,
    BLOCK_N: tl.constexpr,
):
    offset = tl.arange(0, BLOCK_N)
    mask = offset < BLOCK_NUM
    Acc = Acc + offset
    Average = Average + offset
    Count = Count + offset
    acc = tl.load(Acc, mask, other=0.0).to(tl.float32)
    average = tl.load(Average, mask, other=0.0).to(tl.float32)
    count = tl.load(Count, mask, other=0.0).to(tl.float32)

    mean, _, nvar = tl.reduce((average, count, acc), axis=0, combine_fn=welford_func)

    var = nvar / (N - correction)
    tl.store(Mean, mean)
    tl.store(Var, var)


class VarMeanFunction(torch.autograd.Function):
    """Autograd bridge for ``var_mean``.

    ``_FULL_CONFIG`` overrides the device key of ``aten::var_mean.correction``
    and lets the Autograd key fall through, so without a bridge the
    differentiable path would be lost entirely. This Function runs the Triton
    forward and routes the gradient through ``flag_gems.ops.var_mean_backward``.

    ``aten::var_mean`` (``unbiased``) and ``aten::var_mean.dim`` are
    CompositeImplicitAutograd kernels that decompose into ``var_mean.correction``,
    so they reach this bridge as well.
    """

    @staticmethod
    def forward(ctx, x, dim, correction, keepdim):
        ctx.dim = dim
        ctx.correction = correction
        ctx.keepdim = keepdim
        ctx.save_for_backward(x)
        return _var_mean_forward(x, dim, correction=correction, keepdim=keepdim)

    @staticmethod
    def backward(ctx, grad_var, grad_mean):
        from flag_gems.ops.var_mean_backward import var_mean_backward

        (x,) = ctx.saved_tensors
        # Autograd materializes unused gradients with the reduced output shape.
        return (
            var_mean_backward(
                grad_var, grad_mean, x, ctx.dim, ctx.correction, ctx.keepdim
            ),
            None,
            None,
            None,
        )


def var_mean(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS VAR_MEAN")
    if correction is None:
        correction = 1.0
    if torch.is_grad_enabled() and x.requires_grad:
        return VarMeanFunction.apply(x, dim, correction, keepdim)
    return _var_mean_forward(x, dim, correction=correction, keepdim=keepdim)


# Let the registrar drop the fallthrough for overrides installed after import.
var_mean.attaches_autograd = True


@triton.jit
def welford_combine(mean_x, count_x, M_x, mean_y, count_y, M_y):
    # Numerically stable parallel-Welford (Chan) merge: the M2 update uses the
    # difference of means, so it does not lose precision when the data mean is
    # far from zero.
    count = count_x + count_y
    _count = tl.maximum(count, 1.0)
    delta = mean_y - mean_x
    mean = mean_x + delta * count_y / _count
    M = M_x + M_y + delta * delta * (count_x * (count_y / _count))
    return mean, count, M


@libentry()
@triton.heuristics(runtime.get_heuristic_config("softmax_inner"))
@triton.jit(do_not_specialize=["correction"])
def _var_mean_dim_kernel_inner(
    Var,
    Mean,
    X,
    M,
    N,
    correction,
    TILE_N: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
):
    # Single-read mean/variance over the innermost reduced dim (K == 1),
    # avoiding the dim_compress copy. Stores both the variance and the mean.
    pid_m = tl.program_id(0)

    if ONE_TILE_PER_CTA:
        n_offsets = tl.arange(0, TILE_N)
        mask = n_offsets < N
        x = tl.load(X + pid_m * N + n_offsets, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / N
        diff = x - mean
        m2 = tl.sum(tl.where(mask, diff * diff, 0.0), axis=0)
    else:
        # The old code read the whole row twice (once for the mean, once for the
        # squared deviations), doubling global-memory traffic. Stream a per-lane
        # running (count, mean, M2) in a single read, with no cross-lane
        # reduction inside the loop, and merge the lanes once at the end with a
        # numerically stable Chan combine. Welford yields the mean directly, so
        # storing it costs nothing extra.
        count_acc = tl.zeros((TILE_N,), dtype=tl.float32)
        mean_acc = tl.zeros((TILE_N,), dtype=tl.float32)
        m2_acc = tl.zeros((TILE_N,), dtype=tl.float32)
        for start_n in range(0, N, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)
            mask = n_offsets < N
            x = tl.load(X + pid_m * N + n_offsets, mask=mask, other=0.0).to(tl.float32)
            new_count = count_acc + mask.to(tl.float32)
            delta = x - mean_acc
            mean_acc += tl.where(mask, delta / tl.maximum(new_count, 1.0), 0.0)
            m2_acc += tl.where(mask, delta * (x - mean_acc), 0.0)
            count_acc = new_count
        mean, _count, m2 = tl.reduce(
            (mean_acc, count_acc, m2_acc), axis=0, combine_fn=welford_combine
        )

    # torch clamps the divisor at 0, so denom <= 0 yields +inf (or nan when the
    # squared-deviation sum is also 0), matching torch.var_mean.
    denom = tl.maximum(N - correction, 0.0)
    var = m2 / denom
    tl.store(Var + pid_m, var.to(Var.dtype.element_ty), mask=pid_m < M)
    tl.store(Mean + pid_m, mean.to(Mean.dtype.element_ty), mask=pid_m < M)


@libentry()
@triton.heuristics(runtime.get_heuristic_config("softmax_non_inner"))
@triton.jit(do_not_specialize=["correction"])
def _var_mean_dim_kernel_non_inner(
    Var,
    Mean,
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
        # combine.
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
        mean, _count, m2 = tl.reduce(
            (mean_acc, count_acc, m2_acc),
            axis=0,
            combine_fn=welford_combine,
            keep_dims=True,
        )

    denom = tl.maximum(N - correction, 0.0)
    var = m2 / denom
    out_offsets = pid_m * K + k_offsets
    tl.store(Var + out_offsets, var.to(Var.dtype.element_ty), mask=k_offsets < K)
    tl.store(Mean + out_offsets, mean.to(Mean.dtype.element_ty), mask=k_offsets < K)


def _var_mean_single_dim(x, dim, correction, keepdim):
    # Reduce over N of an (M, N, K) view without the dim_compress copy.
    shape = list(x.shape)
    N = shape[dim]
    M = math.prod(shape[:dim])
    K = math.prod(shape[dim + 1 :])
    shape[dim] = 1
    var = torch.empty(shape, dtype=x.dtype, device=x.device)
    mean = torch.empty(shape, dtype=x.dtype, device=x.device)
    if N == 0:
        var.fill_(float("nan"))
        mean.fill_(float("nan"))
    elif M > 0 and K > 0:
        x = x.contiguous()
        with torch_device_fn.device(x.device):
            if K == 1:
                _var_mean_dim_kernel_inner[(M, 1, 1)](var, mean, x, M, N, correction)
            else:
                grid = lambda meta: (M, triton.cdiv(K, meta["TILE_K"]), 1)
                _var_mean_dim_kernel_non_inner[grid](var, mean, x, M, N, K, correction)
    if not keepdim:
        var, mean = var.squeeze(dim), mean.squeeze(dim)
    return var, mean


def _var_mean_forward(x, dim, *, correction, keepdim):
    # ``dim`` arrives as an int from the ``var_mean.dim`` overload and as a list
    # from ``var_mean.correction``; normalise so the extent check is uniform.
    if isinstance(dim, int):
        dim = [dim]

    if dim is None or len(dim) == x.ndim:
        dim = list(range(x.ndim))
        shape = [1] * x.ndim
        N = x.numel()
        var = torch.empty(shape, dtype=x.dtype, device=x.device)
        mean = torch.empty(shape, dtype=x.dtype, device=x.device)
        BLOCK_N = 1024
        BLOCK_NUM = triton.cdiv(N, BLOCK_N)
        acc = torch.empty([BLOCK_NUM], dtype=x.dtype, device=x.device)
        average = torch.empty([BLOCK_NUM], dtype=x.dtype, device=x.device)
        count = torch.empty([BLOCK_NUM], dtype=x.dtype, device=x.device)

        with torch_device_fn.device(x.device):
            var_mean_kernel_1[(BLOCK_NUM,)](x, acc, average, count, N, BLOCK_N=BLOCK_N)
            var_mean_kernel_2[(1,)](
                acc, average, count, var, mean, N, correction, BLOCK_NUM
            )
    else:
        shape = list(x.shape)
        dim = [d % x.ndim for d in dim]
        # Larger inputs could overflow int32 offsets or the launch grid.
        if (
            len(dim) == 1
            and runtime.device.vendor_name == "nvidia"
            and x.numel() <= 2**28
        ):
            return _var_mean_single_dim(x, dim[0], correction, keepdim)
        x = dim_compress(x, dim)
        N = 1
        for i in dim:
            N *= shape[i]
            shape[i] = 1
        M = x.numel() // N
        var = torch.empty(shape, dtype=x.dtype, device=x.device)
        mean = torch.empty(shape, dtype=x.dtype, device=x.device)

        BLOCK_N = 1024
        grid = (M,)
        with torch_device_fn.device(x.device):
            var_mean_welford_kernel[grid](
                x, var, mean, M, N, correction, BLOCK_N=BLOCK_N
            )

    if not keepdim:
        var = var.squeeze(dim=dim)
        mean = mean.squeeze(dim=dim)
    return var, mean
