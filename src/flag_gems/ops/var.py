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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)

_MAX_GRID_X = 65535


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
    # Grid-stride over rows so launch grid.x stays within backend limits (e.g.
    # Ascend coreDim <= 65535); when M <= _MAX_GRID_X each program handles 1 row.
    for row in range(ext.program_id(0), M, tl.num_programs(0)):
        row_x = X + row * N

        # Two-pass approach using tl.sum to avoid tl.reduce correctness issues.
        _sum = tl.zeros([BLOCK_N], dtype=tl.float32)
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            x = tl.load(row_x + cols, mask, other=0.0).to(tl.float32)
            _sum += x
        mean = tl.sum(_sum) / N

        _acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            x = tl.load(row_x + cols, mask, other=0.0).to(tl.float32)
            diff = tl.where(mask, x - mean, 0.0)
            _acc += diff * diff
        var = tl.sum(_acc) / tl.maximum(N - correction, 0.0)
        tl.store(Var + row, var)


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
    diff = tl.where(mask, x - average, 0.0)
    acc = tl.sum(diff * diff)

    tl.store(Average, average)
    tl.store(Acc, acc)
    tl.store(Count, count)


@libentry()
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
    # Pivot on the first block's mean so equal partial means merge to an exact
    # zero M2 instead of a rounding-error residue.
    ref = tl.load(Average, mask=BLOCK_NUM > 0, other=0.0).to(tl.float32)

    # Stream in fixed-size chunks with single-source tl.sum reductions (avoids
    # multi-source tl.reduce and keeps UB usage bounded on Ascend).
    total_count = tl.zeros((), dtype=tl.float32)
    mean_diff = tl.zeros((), dtype=tl.float32)
    for start in range(0, BLOCK_NUM, BLOCK_N):
        offset = start + tl.arange(0, BLOCK_N)
        mask = offset < BLOCK_NUM
        average = tl.load(Average + offset, mask=mask, other=0.0).to(tl.float32)
        count = tl.load(Count + offset, mask=mask, other=0.0).to(tl.float32)
        total_count += tl.sum(count, axis=0)
        mean_diff += tl.sum((average - ref) * count, axis=0)
    mean = ref + mean_diff / tl.maximum(total_count, 1.0)

    nvar = tl.zeros((), dtype=tl.float32)
    for start in range(0, BLOCK_NUM, BLOCK_N):
        offset = start + tl.arange(0, BLOCK_N)
        mask = offset < BLOCK_NUM
        acc = tl.load(Acc + offset, mask=mask, other=0.0).to(tl.float32)
        average = tl.load(Average + offset, mask=mask, other=0.0).to(tl.float32)
        count = tl.load(Count + offset, mask=mask, other=0.0).to(tl.float32)
        delta = tl.where(count > 0, average - mean, 0.0)
        nvar += tl.sum(acc + count * delta * delta, axis=0)

    var = nvar / tl.maximum(N - correction, 0.0)
    tl.store(Var, var)


def var(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS VAR")
    if correction is None:
        correction = 1.0
    else:
        correction = float(correction)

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
            var_kernel_2[(1,)](
                acc, average, count, var, N, correction, BLOCK_NUM, BLOCK_N=BLOCK_N
            )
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

        BLOCK_N = 1024
        grid = (min(M, _MAX_GRID_X),)
        with torch_device_fn.device(x.device):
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
