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

import functools
import logging

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.variance import welford_combine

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
def var_welford_kernel(
    X,
    Var,
    M,
    N,
    correction,
    BLOCK_N: tl.constexpr,
):
    # One row per program to avoid autotune correctness issues on some backends.
    pid = ext.program_id(0)
    X = X + pid * N
    Var = Var + pid

    # Two-pass approach using tl.sum to avoid tl.reduce correctss issues.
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
    # Write var
    tl.store(Var, var)


_VAR_SHORT_MAX_N = 512
_VAR_SHORT_MIN_M = 1024
_VAR_SPLIT_MIN_N = 16384
_VAR_SPLIT_BLOCK = 2048


@functools.lru_cache(maxsize=None)
def _var_num_sms(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@libentry()
@triton.jit(do_not_specialize=["correction"])
def _var_short_rows_kernel(
    X,
    Var,
    M,
    N,
    correction,
    BLOCK_M: tl.constexpr,
    TILE_N: tl.constexpr,
):
    cdtype: tl.constexpr = (
        tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    )
    pid_m = ext.program_id(0).to(tl.int64)
    m_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offsets < M
    n_offsets = tl.arange(0, TILE_N)
    mask = m_mask[:, None] & (n_offsets[None, :] < N)
    offsets = m_offsets[:, None] * N + n_offsets[None, :]

    x = tl.load(X + offsets, mask=mask, other=0.0).to(cdtype)
    origin = tl.load(X + m_offsets * N, mask=m_mask, other=0.0).to(cdtype)
    centered = tl.where(mask, x - origin[:, None], 0.0)
    mean = tl.sum(centered, axis=1) / N
    diff = centered - mean[:, None]
    m2 = tl.sum(tl.where(mask, diff * diff, 0.0), axis=1)
    var = m2 / (N - correction)
    tl.store(Var + m_offsets, var.to(Var.dtype.element_ty), mask=m_mask)


@libentry()
@triton.jit
def _var_split_stage1_kernel(
    X,
    Tmp_mean,
    Tmp_count,
    Tmp_m2,
    N,
    chunk_size,
    num_splits,
    BLOCK_N: tl.constexpr,
):
    cdtype: tl.constexpr = (
        tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    )
    pid_m = ext.program_id(1).to(tl.int64)
    pid_s = ext.program_id(0).to(tl.int64)
    start = pid_s * chunk_size
    end = tl.minimum(start + chunk_size, N)
    row = X + pid_m * N
    n_elems = (end - start).to(tl.int32)

    count_acc = tl.zeros((BLOCK_N,), dtype=cdtype)
    mean_acc = tl.zeros((BLOCK_N,), dtype=cdtype)
    m2_acc = tl.zeros((BLOCK_N,), dtype=cdtype)
    offs = tl.arange(0, BLOCK_N)
    for off in range(0, n_elems, BLOCK_N):
        cols = start + off + offs.to(tl.int64)
        mask = cols < end
        x = tl.load(row + cols, mask=mask, other=0.0).to(cdtype)
        new_count = count_acc + mask.to(cdtype)
        delta = x - mean_acc
        mean_acc += tl.where(mask, delta / tl.maximum(new_count, 1.0), 0.0)
        m2_acc += tl.where(mask, delta * (x - mean_acc), 0.0)
        count_acc = new_count

    mean, count, m2 = tl.reduce(
        (mean_acc, count_acc, m2_acc), axis=0, combine_fn=welford_combine
    )
    out_off = pid_m * num_splits + pid_s
    tl.store(Tmp_mean + out_off, mean)
    tl.store(Tmp_count + out_off, count)
    tl.store(Tmp_m2 + out_off, m2)


@libentry()
@triton.jit(do_not_specialize=["correction"])
def _var_split_stage2_kernel(
    Tmp_mean,
    Tmp_count,
    Tmp_m2,
    Var,
    N,
    correction,
    num_splits,
    PADDED_SPLITS: tl.constexpr,
):
    pid_m = ext.program_id(0).to(tl.int64)
    splits = tl.arange(0, PADDED_SPLITS)
    mask = splits < num_splits
    base = pid_m * num_splits
    mean = tl.load(Tmp_mean + base + splits, mask=mask, other=0.0)
    count = tl.load(Tmp_count + base + splits, mask=mask, other=0.0)
    m2 = tl.load(Tmp_m2 + base + splits, mask=mask, other=0.0)
    _, _, total_m2 = tl.reduce((mean, count, m2), axis=0, combine_fn=welford_combine)
    var = total_m2 / (N - correction)
    tl.store(Var + pid_m, var.to(Var.dtype.element_ty))


@libentry()
@triton.jit(do_not_specialize=["correction"])
def _var_single_tile_row_kernel(
    X,
    Var,
    N,
    correction,
    TILE_N: tl.constexpr,
):
    cdtype: tl.constexpr = (
        tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    )
    pid_m = ext.program_id(0).to(tl.int64)
    row = X + pid_m * N
    cols = tl.arange(0, TILE_N)
    mask = cols < N
    x = tl.load(row + cols, mask=mask, other=0.0).to(cdtype)
    origin = tl.load(row).to(cdtype)
    centered = tl.where(mask, x - origin, 0.0)
    mean = tl.sum(centered, axis=0) / N
    diff = centered - mean
    m2 = tl.sum(tl.where(mask, diff * diff, 0.0), axis=0)
    var = m2 / (N - correction)
    tl.store(Var + pid_m, var.to(Var.dtype.element_ty))


@libentry()
@triton.jit
def var_kernel_1(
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
def var_kernel_2(
    Acc,
    Average,
    Count,
    Var,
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
    tl.store(Var, var)


def var(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS VAR")
    if correction is None:
        correction = 1.0

    if dim is None or len(dim) == x.ndim:
        dim = list(range(x.ndim))
        shape = [1] * x.ndim
        N = x.numel()
        var = torch.empty(shape, dtype=x.dtype, device=x.device)
        BLOCK_N = 1024
        BLOCK_NUM = triton.cdiv(N, BLOCK_N)
        acc = torch.empty([BLOCK_NUM], dtype=x.dtype, device=x.device)
        average = torch.empty([BLOCK_NUM], dtype=x.dtype, device=x.device)
        count = torch.empty([BLOCK_NUM], dtype=x.dtype, device=x.device)

        with torch_device_fn.device(x.device):
            var_kernel_1[(BLOCK_NUM,)](x, acc, average, count, N, BLOCK_N=BLOCK_N)
            var_kernel_2[(1,)](acc, average, count, var, N, correction, BLOCK_NUM)
    else:
        shape = list(x.shape)
        dim = [d % x.ndim for d in dim]
        x = dim_compress(x, dim)
        N = 1
        for i in dim:
            N *= shape[i]
            shape[i] = 1
        M = x.numel() // N
        var = torch.empty(shape, dtype=x.dtype, device=x.device)

        with torch_device_fn.device(x.device):
            if x.is_cuda and N > 0 and N <= _VAR_SHORT_MAX_N and M >= _VAR_SHORT_MIN_M:
                tile_n = max(16, triton.next_power_of_2(N))
                block_m = max(1, 2048 // tile_n)
                _var_short_rows_kernel[(triton.cdiv(M, block_m),)](
                    x,
                    var,
                    M,
                    N,
                    correction,
                    BLOCK_M=block_m,
                    TILE_N=tile_n,
                    num_warps=4,
                )
            elif (
                x.is_cuda
                and N >= _VAR_SPLIT_MIN_N
                and M > 0
                and M <= _var_num_sms(x.get_device()) // 2
            ):
                num_sms = _var_num_sms(x.get_device())
                target_splits = max(2, triton.cdiv(2 * num_sms, M))
                max_splits = max(1, triton.cdiv(N, _VAR_SPLIT_BLOCK))
                num_splits = min(256, target_splits, max_splits)
                chunk_size = triton.cdiv(N, num_splits)
                num_splits = triton.cdiv(N, chunk_size)
                acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
                tmp_mean = torch.empty(
                    (M, num_splits), dtype=acc_dtype, device=x.device
                )
                tmp_count = torch.empty(
                    (M, num_splits), dtype=acc_dtype, device=x.device
                )
                tmp_m2 = torch.empty((M, num_splits), dtype=acc_dtype, device=x.device)
                _var_split_stage1_kernel[(num_splits, M)](
                    x,
                    tmp_mean,
                    tmp_count,
                    tmp_m2,
                    N,
                    chunk_size,
                    num_splits,
                    BLOCK_N=_VAR_SPLIT_BLOCK,
                    num_warps=8,
                )
                _var_split_stage2_kernel[(M,)](
                    tmp_mean,
                    tmp_count,
                    tmp_m2,
                    var,
                    N,
                    correction,
                    num_splits,
                    PADDED_SPLITS=triton.next_power_of_2(num_splits),
                    num_warps=1 if num_splits <= 32 else 2,
                )
            elif x.is_cuda and 1024 <= N <= 8192 and M > 0:
                tile_n = triton.next_power_of_2(N)
                num_warps = 16 if tile_n >= 8192 else (8 if tile_n >= 4096 else 4)
                _var_single_tile_row_kernel[(M,)](
                    x,
                    var,
                    N,
                    correction,
                    TILE_N=tile_n,
                    num_warps=num_warps,
                )
            else:
                BLOCK_N = 1024
                grid = (M,)
                var_welford_kernel[grid](x, var, M, N, correction, BLOCK_N=BLOCK_N)

    if not keepdim:
        var = var.squeeze(dim=dim)
    return var


def var_dim(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS VAR_DIM")
    return var(x, dim=dim, correction=correction, keepdim=keepdim)


def var_correction(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS VAR_CORRECTION")
    return var(x, dim=dim, correction=correction, keepdim=keepdim)
