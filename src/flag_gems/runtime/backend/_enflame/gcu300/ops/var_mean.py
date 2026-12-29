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
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils.reduction_helpers import contiguous_cast, normalize_dims
from flag_gems.utils.variance import (
    check_variance_dtype,
    variance_mean_from_shift,
    variance_shift,
    welford_combine,
)

logger = logging.getLogger(__name__)


@libentry()
@triton.autotune(configs=runtime.get_tuned_config("var_mean"), key=["M", "N"])
@triton.jit(do_not_specialize=["correction"])
def var_mean_welford_kernel(
    X,
    Var,
    Mean,
    M,
    N,
    correction,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Map the program id to the row of X it should compute.
    pid = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    X = X + pid * N
    Var = Var + pid
    Mean = Mean + pid
    row_mask = pid < M

    origin = variance_shift(tl.load(X, row_mask, other=0.0).to(tl.float32))
    _sum = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    direct = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        mask = row_mask & (cols < N)
        x = tl.load(X + cols, mask, other=0.0).to(tl.float32)
        _sum += tl.where(mask, x - origin, 0.0)
        direct += x
    offset_mean = tl.sum(_sum, axis=1)[:, None] / N
    mean = variance_mean_from_shift(
        origin, offset_mean, tl.sum(direct, axis=1)[:, None] / N
    )
    _acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        mask = row_mask & (cols < N)
        x = tl.load(X + cols, mask, other=0.0).to(tl.float32)
        delta = (x - origin) - offset_mean
        _acc += tl.where(mask, delta * delta, 0.0)
    var = tl.sum(_acc, axis=1)[:, None] / tl.maximum(N - correction, 0.0)
    tl.store(Mean, mean, row_mask)
    tl.store(Var, var, row_mask)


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
    pid = tl.program_id(0)
    offset = pid * BLOCK_N + tl.arange(0, BLOCK_N)

    origin = variance_shift(tl.load(X).to(tl.float32))
    mask = offset < N
    x = tl.load(X + offset, mask, other=0.0).to(tl.float32)
    count = tl.sum(mask.to(tl.float32))
    centered = tl.where(mask, x - origin, 0.0)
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
    offset = tl.arange(0, BLOCK_N)
    mask = offset < BLOCK_NUM
    Acc = Acc + offset
    Average = Average + offset
    Count = Count + offset
    acc = tl.load(Acc, mask, other=0.0).to(tl.float32)
    average = tl.load(Average, mask, other=0.0).to(tl.float32)
    count = tl.load(Count, mask, other=0.0).to(tl.float32)

    offset_mean, _, nvar = tl.reduce(
        (average, count, acc), axis=0, combine_fn=welford_combine
    )
    direct = tl.load(Direct_average + offset, mask, other=0.0).to(tl.float32)
    mean = variance_mean_from_shift(
        variance_shift(tl.load(X).to(tl.float32)),
        offset_mean,
        tl.sum(direct * (count / N)),
    )
    var = nvar / tl.maximum(N - correction, 0.0)
    tl.store(Mean, mean)
    tl.store(Var, var)


def var_mean(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS_ENFLAME_GCU300 VAR_MEAN")
    check_variance_dtype(x.dtype, "var_mean")
    if x.numel() == 0 or x.dtype == torch.float64:
        from flag_gems.ops.var_mean import _var_mean_forward

        return _var_mean_forward(x, dim, correction=correction, keepdim=keepdim)
    if correction is None:
        correction = 1.0

    dim = normalize_dims(x, dim)
    if len(dim) == x.ndim:
        shape = [1] * x.ndim
        N = x.numel()
        var = torch.empty(shape, dtype=x.dtype, device=x.device)
        mean = torch.empty(shape, dtype=x.dtype, device=x.device)
        BLOCK_N = 512 * 32 * 2
        BLOCK_NUM = triton.cdiv(N, BLOCK_N)
        x = contiguous_cast(x)
        acc = torch.empty([BLOCK_NUM], dtype=torch.float32, device=x.device)
        average = torch.empty_like(acc)
        direct_average = torch.empty_like(acc)
        count = torch.empty_like(acc)

        with torch_device_fn.device(x.device):
            var_mean_kernel_1[(BLOCK_NUM,)](
                x, acc, average, direct_average, count, N, BLOCK_N=BLOCK_N
            )
            var_mean_kernel_2[(1,)](
                x,
                acc,
                average,
                direct_average,
                count,
                var,
                mean,
                N,
                correction,
                BLOCK_NUM,
            )
    else:
        shape = list(x.shape)
        x = dim_compress(x, dim)
        N = 1
        for i in dim:
            N *= shape[i]
            shape[i] = 1
        M = x.numel() // N
        var = torch.empty(shape, dtype=x.dtype, device=x.device)
        mean = torch.empty(shape, dtype=x.dtype, device=x.device)
        grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]),)
        with torch_device_fn.device(x.device):
            var_mean_welford_kernel[grid](x, var, mean, M, N, correction)

    if not keepdim:
        var = var.squeeze(dim=dim)
        mean = mean.squeeze(dim=dim)
    return var, mean
