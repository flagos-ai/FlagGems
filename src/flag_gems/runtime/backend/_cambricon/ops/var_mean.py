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

from ..utils import (
    MAX_NRAM_SIZE,
    TOTAL_CORE_NUM,
    cfggen_reduce_op,
    count_divisible_by_2,
)

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["correction", "M", "N", "START"])
def var_mean_welford_kernel(
    X,
    Var,
    Mean,
    M,
    N,
    correction,
    START,
    BLOCK_N: tl.constexpr,
):
    # One row per program to avoid autotune correctness issues on some backends.
    pid = START + tl.program_id(0)
    row_mask = pid < M
    X_ptr = X + pid * N
    Var_ptr = Var + pid
    Mean_ptr = Mean + pid

    origin = variance_shift(tl.load(X_ptr, row_mask, other=0.0).to(tl.float32))
    _sum = tl.zeros([BLOCK_N], dtype=tl.float32)
    direct = tl.zeros([BLOCK_N], dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = row_mask & (cols < N)
        x = tl.load(X_ptr + cols, mask, other=0.0).to(tl.float32)
        _sum += tl.where(mask, x - origin, 0.0)
        direct += x
    offset_mean = tl.sum(_sum) / N
    mean = variance_mean_from_shift(origin, offset_mean, tl.sum(direct) / N)

    _acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        mask = row_mask & (cols < N)
        x = tl.load(X_ptr + cols, mask, other=0.0).to(tl.float32)
        diff = tl.where(mask, (x - origin) - offset_mean, 0.0)
        _acc += diff * diff
    var = tl.sum(_acc) / tl.maximum(N - correction, 0.0)
    tl.store(Mean_ptr, mean, row_mask)
    tl.store(Var_ptr, var, row_mask)


def prune_varmean_config(configs, named_args, **kwargs):
    M = named_args["M"]
    pruned_configs = []
    for config in configs:
        BLOCK_SIZE = config.kwargs["BLOCK_SIZE"]
        num_stages = config.num_stages
        num_block = M // BLOCK_SIZE
        if num_block < 1:
            continue
        if num_block < TOTAL_CORE_NUM:
            # A core must process a BLOCK_SIZE of data.
            if num_stages > 1:
                continue
            alloc_num = 3
        else:
            alloc_num = 6
        # Set f32 as the default type.
        if BLOCK_SIZE * 4 * alloc_num < MAX_NRAM_SIZE:
            pruned_configs.append(config)
    # If M < 512, append the default config.
    if len(pruned_configs) == 0:
        pruned_configs.append(
            triton.Config({"BLOCK_SIZE": 512}, num_warps=1, num_stages=1)
        )
    return pruned_configs


@triton.autotune(
    configs=cfggen_reduce_op(),
    prune_configs_by={"early_config_prune": prune_varmean_config},
    key=["M"],
    reset_to_zero=["Acc", "Average", "Direct_average", "Count"],
)
@triton.heuristics(
    values={
        "ONE_TILE_PER_CTA": lambda args: args["M"]
        <= args["BLOCK_SIZE"] * TOTAL_CORE_NUM
    },
)
@libentry()
@triton.jit
def var_mean_kernel_1(
    X,
    Acc,
    Average,
    Direct_average,
    Count,
    M,
    BLOCK_SIZE: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
):
    # Map the program id to the row of X it should compute.
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE

    origin = variance_shift(tl.load(X).to(tl.float32))
    count = 0.0
    average = 0.0
    direct_average = 0.0
    acc = 0.0
    if ONE_TILE_PER_CTA:
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < M
        x = tl.load(X + offsets, mask, other=0.0).to(tl.float32)
        count = tl.sum(mask.to(tl.float32))
        centered = tl.where(mask, x - origin, 0.0)
        average = tl.sum(centered) / tl.maximum(count, 1)
        direct_average = tl.sum(x) / tl.maximum(count, 1)
        delta = centered - average
        acc = tl.sum(tl.where(mask, delta * delta, 0.0))
    else:
        relative = tl.zeros([BLOCK_SIZE], tl.float32)
        direct = tl.zeros([BLOCK_SIZE], tl.float32)
        num_jobs = tl.num_programs(axis=0)
        step = num_jobs * BLOCK_SIZE
        for block_start_offset in range(block_start, M, step):
            offsets = block_start_offset + tl.arange(0, BLOCK_SIZE)
            mask = offsets < M
            x = tl.load(X + offsets, mask, other=0.0).to(tl.float32)
            count += tl.sum(mask.to(tl.float32))
            relative += tl.where(mask, x - origin, 0.0)
            direct += x
        average = tl.sum(relative) / tl.maximum(count, 1)
        direct_average = tl.sum(direct) / tl.maximum(count, 1)
        m2 = tl.zeros([BLOCK_SIZE], tl.float32)
        for block_start_offset in range(block_start, M, step):
            offsets = block_start_offset + tl.arange(0, BLOCK_SIZE)
            mask = offsets < M
            x = tl.load(X + offsets, mask, other=0.0).to(tl.float32)
            delta = (x - origin) - average
            m2 += tl.where(mask, delta * delta, 0.0)
        acc = tl.sum(m2)

    tl.store(Average + pid, average)
    tl.store(Direct_average + pid, direct_average)
    tl.store(Acc + pid, acc)
    tl.store(Count + pid, count)


@triton.heuristics(runtime.get_heuristic_config("var_mean"))
@libentry()
@triton.jit(do_not_specialize=["correction"])
def var_mean_kernel_2(
    X,
    Acc,
    Average,
    Direct_average,
    Count,
    Var,
    Mean,
    M,
    correction,
    BLOCK_NUM: tl.constexpr,
    ITER_NUM: tl.constexpr,
):
    offset = tl.arange(0, BLOCK_NUM)
    Acc = Acc + offset
    Average = Average + offset
    Count = Count + offset
    acc = tl.load(Acc)
    average = tl.load(Average)
    count = tl.load(Count)
    direct = tl.load(Direct_average + offset)
    direct_mean = tl.sum(direct * (count / M))

    for x in tl.static_range(1, ITER_NUM, 1):
        (
            average[: BLOCK_NUM // (2**x)],
            count[: BLOCK_NUM // (2**x)],
            acc[: BLOCK_NUM // (2**x)],
        ) = welford_combine(
            average[: BLOCK_NUM // (2**x)],
            count[: BLOCK_NUM // (2**x)],
            acc[: BLOCK_NUM // (2**x)],
            average[BLOCK_NUM // (2**x) : (BLOCK_NUM // (2**x)) * 2],
            count[BLOCK_NUM // (2**x) : (BLOCK_NUM // (2**x)) * 2],
            acc[BLOCK_NUM // (2**x) : (BLOCK_NUM // (2**x)) * 2],
        )
    offset_mean, _, nvar = tl.reduce(
        (
            average[: BLOCK_NUM // (2 ** (ITER_NUM - 1))],
            count[: BLOCK_NUM // (2 ** (ITER_NUM - 1))],
            acc[: BLOCK_NUM // (2 ** (ITER_NUM - 1))],
        ),
        axis=0,
        combine_fn=welford_combine,
    )

    # FIXME: Reset to original reduce programming mode after optimizing the tl.reduce.
    # mean, _, nvar = tl.reduce((average, count, acc), axis=0, combine_fn=welford_combine)

    mean = variance_mean_from_shift(
        variance_shift(tl.load(X).to(tl.float32)), offset_mean, direct_mean
    )
    var = nvar / tl.maximum(M - correction, 0.0)
    tl.store(Mean, mean)
    tl.store(Var, var)


def var_mean(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS_CAMBRICON VAR_MEAN")
    check_variance_dtype(x.dtype, "var_mean")
    if x.numel() == 0 or x.dtype == torch.float64:
        from flag_gems.ops.var_mean import _var_mean_forward

        return _var_mean_forward(x, dim, correction=correction, keepdim=keepdim)
    if correction is None:
        correction = 1.0

    dim = normalize_dims(x, dim)
    if len(dim) == x.ndim:
        shape = [1] * x.ndim
        M = x.numel()

        grid = lambda meta: (min(triton.cdiv(M, meta["BLOCK_SIZE"]), TOTAL_CORE_NUM),)
        var = torch.empty(shape, dtype=x.dtype, device=x.device)
        mean = torch.empty(shape, dtype=x.dtype, device=x.device)
        x = contiguous_cast(x)
        acc = torch.zeros([TOTAL_CORE_NUM], dtype=torch.float, device=x.device)
        average = torch.zeros_like(acc)
        direct_average = torch.zeros_like(acc)
        count = torch.zeros_like(acc)
        loop_num = count_divisible_by_2(TOTAL_CORE_NUM) + 1

        with torch_device_fn.device(x.device):
            var_mean_kernel_1[grid](x, acc, average, direct_average, count, M)
            var_mean_kernel_2[(1,)](
                x,
                acc,
                average,
                direct_average,
                count,
                var,
                mean,
                M,
                correction,
                BLOCK_NUM=TOTAL_CORE_NUM,
                ITER_NUM=loop_num,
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

        BLOCK_N = 1024
        BLOCK_M = 4096
        with torch_device_fn.device(x.device):
            for start in range(0, M, BLOCK_M):
                grid = (min(BLOCK_M, M - start),)
                var_mean_welford_kernel[grid](
                    x, var, mean, M, N, correction, start, BLOCK_N=BLOCK_N
                )

    if not keepdim:
        var = var.squeeze(dim=dim)
        mean = mean.squeeze(dim=dim)
    return var, mean
