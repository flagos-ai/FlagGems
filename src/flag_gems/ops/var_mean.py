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
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.reduction_helpers import (
    accumulation_dtype,
    compress_dims,
    contiguous_cast,
    fill_scalar_,
    normalize_dims,
)
from flag_gems.utils.variance import (
    check_variance_dtype,
    variance_mean_from_shift,
    variance_shift,
    welford_combine,
)

logger = logging.getLogger(__name__)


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
    cdtype: tl.constexpr = (
        tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    )
    pid = ext.program_id(0)
    X = X + pid * N
    Var = Var + pid
    Mean = Mean + pid

    _sum = tl.zeros([BLOCK_N], dtype=cdtype)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X + cols, mask, other=0.0).to(cdtype)
        _sum += x
    mean = tl.sum(_sum) / N

    _acc = tl.zeros([BLOCK_N], dtype=cdtype)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X + cols, mask, other=0.0).to(cdtype)
        diff = tl.where(mask, x - mean, 0.0)
        _acc += diff * diff
    var = tl.sum(_acc) / tl.maximum(N - correction, 0.0)
    # Write mean / var
    tl.store(Mean, mean)
    tl.store(Var, var)


@libentry()
@triton.jit
def var_mean_kernel_1(
    X,
    Acc,
    Average,
    Direct_average,
    Count,
    N,
    BLOCK_N: tl.constexpr,
):
    # Map the program id to the row of X it should compute.
    cdtype: tl.constexpr = (
        tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    )
    pid = ext.program_id(0)
    offset = pid * BLOCK_N + tl.arange(0, BLOCK_N)

    shift = variance_shift(tl.load(X).to(cdtype))
    mask = offset < N
    x = tl.load(X + offset, mask, other=0.0).to(cdtype)
    centered = tl.where(mask, x - shift, 0.0)
    count = tl.sum(mask.to(tl.int64))
    average = tl.sum(centered) / count
    delta = centered - average
    acc = tl.sum(tl.where(mask, delta * delta, 0.0))

    tl.store(Average + pid, average)
    tl.store(Direct_average + pid, tl.sum(x) / count)
    tl.store(Acc + pid, acc)
    tl.store(Count + pid, count)


@libentry()
@triton.heuristics(runtime.get_heuristic_config("var_mean"))
@triton.jit(do_not_specialize=["correction"])
def var_mean_kernel_2(
    X,
    Acc,
    Average,
    Direct_average,
    Count,
    Var,
    Mean,
    N,
    correction,
    BLOCK_NUM,
    BLOCK_N: tl.constexpr,
):
    cdtype: tl.constexpr = (
        tl.float64 if Average.dtype.element_ty == tl.float64 else tl.float32
    )
    offset = tl.arange(0, BLOCK_N)
    mask = offset < BLOCK_NUM
    Acc = Acc + offset
    Average = Average + offset
    Count = Count + offset
    acc = tl.load(Acc, mask, other=0.0).to(cdtype)
    average = tl.load(Average, mask, other=0.0).to(cdtype)
    count = tl.load(Count, mask, other=0)

    offset_mean, _, nvar = tl.reduce(
        (average, count, acc), axis=0, combine_fn=welford_combine
    )
    direct_average = tl.load(Direct_average + offset, mask, other=0.0).to(cdtype)
    direct_mean = tl.sum(direct_average * (count.to(cdtype) / N))
    mean = variance_mean_from_shift(
        variance_shift(tl.load(X).to(cdtype)), offset_mean, direct_mean
    )
    var = nvar / tl.maximum(N - correction, 0.0)
    tl.store(Mean, mean)
    tl.store(Var, var)


class VarMeanFunction(torch.autograd.Function):
    """Autograd bridge for ``var_mean``.

    ``_FULL_CONFIG`` overrides the device key of ``aten::var_mean.correction``
    and lets the Autograd key fall through, so without a bridge the
    differentiable path would be lost entirely. This Function runs the selected raw forward provider
    and routes the gradient through ``flag_gems.ops.var_mean_backward``.

    ``aten::var_mean`` (``unbiased``) and ``aten::var_mean.dim`` are
    CompositeImplicitAutograd kernels that decompose into ``var_mean.correction``,
    so they reach this bridge as well.
    """

    @staticmethod
    def forward(ctx, x, dim, correction, keepdim, forward_impl):
        ctx.dim = dim
        ctx.correction = correction
        ctx.keepdim = keepdim
        ctx.save_for_backward(x)
        return forward_impl(x, dim, correction=correction, keepdim=keepdim)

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
            None,
        )


def var_mean(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS VAR_MEAN")
    if correction is None:
        correction = 1.0
    if torch.is_grad_enabled() and x.requires_grad:
        return VarMeanFunction.apply(x, dim, correction, keepdim, _var_mean_forward)
    return _var_mean_forward(x, dim, correction=correction, keepdim=keepdim)


# Let the registrar drop the fallthrough for overrides installed after import.
var_mean.attaches_autograd = True


@libentry()
@triton.jit
def _var_mean_partial(X, Stats, N, CHUNKS: tl.constexpr, BLOCK: tl.constexpr):
    chunk = tl.program_id(0)
    row = tl.program_id(1)
    start = chunk * BLOCK
    idx = start + tl.arange(0, BLOCK)
    mask = idx < N
    x = tl.load(X + row.to(tl.int64) * N + idx, mask, 0.0).to(tl.float32)
    count = tl.minimum(BLOCK, N - start)
    mean = tl.sum(x.to(tl.float64), 0) / count
    d = tl.where(mask, x - mean, 0.0).to(tl.float32)
    m2 = tl.sum(d * d, 0)
    base = row * 2 * CHUNKS + chunk
    tl.store(Stats + base, mean)
    tl.store(Stats + base + CHUNKS, m2)


@libentry()
@triton.jit(do_not_specialize=["correction"])
def _var_mean_combine(
    Stats,
    Var,
    Mean,
    N,
    correction,
    CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.arange(0, WIDTH)
    base = row * 2 * CHUNKS + chunk
    mask = chunk < CHUNKS
    means = tl.load(Stats + base, mask, 0.0)
    m2 = tl.load(Stats + base + CHUNKS, mask, 0.0)
    sizes = tl.where(mask, tl.minimum(BLOCK, N - chunk * BLOCK), 0).to(tl.float32)
    mean = tl.sum(means * sizes, 0) / N
    # Combine the within-chunk M2 with the between-chunk correction.
    diff = means - mean
    total = tl.sum(m2 + sizes * diff * diff, 0)
    tl.store(Mean + row, mean)
    tl.store(Var + row, total / tl.maximum(N - correction, 0.0))


def _var_mean_forward(x, dim, *, correction, keepdim):
    """Compute variance and mean for FP16, BF16, FP32 or FP64.

    None or empty dims reduce all; the variance divisor is
    max(reduction size - correction, 0).
    """
    logger.debug("GEMS VAR_MEAN")
    check_variance_dtype(x.dtype, "var_mean")
    correction = 1.0 if correction is None else float(correction)
    dims = normalize_dims(x, dim)
    shape = [1 if d in dims else size for d, size in enumerate(x.shape)]
    final_shape = (
        shape if keepdim else [s for d, s in enumerate(shape) if d not in dims]
    )
    var = torch.empty(final_shape, dtype=x.dtype, device=x.device)
    mean = torch.empty_like(var)
    N = math.prod(x.shape[d] for d in dims)
    M = var.numel()
    if M == 0:
        return var, mean
    if N == 0:
        fill_scalar_(var, float("nan"))
        fill_scalar_(mean, float("nan"))
        return var, mean
    x = compress_dims(x, dims) if len(dims) < x.ndim else contiguous_cast(x)
    block = 1024
    with torch_device_fn.device(x.device):
        if len(dims) == x.ndim:
            chunks = triton.cdiv(N, block)
            dtype = accumulation_dtype(x.dtype)
            acc = torch.empty((chunks,), dtype=dtype, device=x.device)
            average = torch.empty_like(acc)
            direct_average = torch.empty_like(acc)
            count = torch.empty((chunks,), dtype=torch.int64, device=x.device)
            var_mean_kernel_1[(chunks,)](
                x, acc, average, direct_average, count, N, BLOCK_N=block
            )
            var_mean_kernel_2[(1,)](
                x, acc, average, direct_average, count, var, mean, N, correction, chunks
            )
        elif (
            runtime.device.vendor_name == "nvidia"
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and M <= 128
            and 32768 <= N <= 2**24
        ):
            tile = 2048
            parts = triton.cdiv(N, tile)
            stats = torch.empty((M, 2, parts), dtype=torch.float64, device=x.device)
            _var_mean_partial[(parts, M)](x, stats, N, parts, tile)
            _var_mean_combine[(M,)](
                stats,
                var,
                mean,
                N,
                correction,
                parts,
                tile,
                triton.next_power_of_2(parts),
            )
        else:
            var_mean_welford_kernel[(M,)](x, var, mean, M, N, correction, BLOCK_N=block)
    return var, mean
