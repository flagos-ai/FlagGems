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

logger = logging.getLogger(__name__)


@triton.jit
def welford_func(mean_x, count_x, M_x, mean_y, count_y, M_y):
    count = count_x + count_y
    divisor = tl.maximum(count, 1)
    # Ignore empty partials before the correction term can overflow.
    both = (count_x != 0) & (count_y != 0)
    delta = tl.where(both, mean_y - mean_x, 0.0)
    mean = mean_x + delta * count_y / divisor
    m2 = M_x + M_y + delta * delta * count_x * count_y / divisor
    mean = tl.where(count_x == 0, mean_y, mean)
    m2 = tl.where(count_x == 0, M_y, m2)
    return tl.where(count_y == 0, mean_x, mean), count, tl.where(count_y == 0, M_x, m2)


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

    X = X + offset
    Acc = Acc + pid
    Average = Average + pid
    Count = Count + pid
    mask = offset < N

    x = tl.load(X, mask, other=0.0).to(cdtype)

    count = tl.sum(mask.to(tl.int64))
    average = tl.sum(x) / count
    delta = x - average
    acc = tl.sum(tl.where(mask, delta * delta, 0.0))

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

    mean, _, nvar = tl.reduce((average, count, acc), axis=0, combine_fn=welford_func)

    var = nvar / tl.maximum(N - correction, 0.0)
    tl.store(Mean, mean)
    tl.store(Var, var)


def var_mean(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS VAR_MEAN")
    if not x.dtype.is_floating_point:
        raise RuntimeError("var_mean requires a real floating point input")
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
            count = torch.empty((chunks,), dtype=torch.int64, device=x.device)
            var_mean_kernel_1[(chunks,)](x, acc, average, count, N, BLOCK_N=block)
            var_mean_kernel_2[(1,)](
                acc, average, count, var, mean, N, correction, chunks
            )
        else:
            var_mean_welford_kernel[(M,)](x, var, mean, M, N, correction, BLOCK_N=block)
    return var, mean
