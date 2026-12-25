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
from flag_gems.ops.mean import (
    _mean_dtype,
    _MeanDimFunction,
    _MeanFunction,
    _normalize_mean_dims,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.utils import CORE_NUM
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)
_MAX_REDUCTION_BLOCK = 2048


@libentry()
@triton.jit
def mean_kernel_1(
    inp,
    mid,
    M,
    BLOCK_SIZE: tl.constexpr,
):
    for pid in range(ext.program_id(0), tl.cdiv(M, BLOCK_SIZE), ext.num_programs(0)):
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        values = tl.load(inp + offsets, offsets < M, other=0.0).to(tl.float32)
        tl.store(mid + pid, tl.sum(values, axis=0))


@libentry()
@triton.jit
def mean_kernel_2(mid, out, M, MID_SIZE, BLOCK_SIZE: tl.constexpr):
    offsets = tl.arange(0, BLOCK_SIZE)
    partials = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, MID_SIZE, BLOCK_SIZE):
        indices = start + offsets
        partials += tl.load(mid + indices, indices < MID_SIZE, other=0.0)
    tl.store(out, tl.sum(partials, axis=0) / M)


class _AscendMeanFunction(_MeanFunction):
    @staticmethod
    def forward(ctx, inp, dtype):
        ctx.input_shape = tuple(inp.shape)
        ctx.input_dtype = inp.dtype
        with torch.no_grad():
            return mean(inp, dtype=dtype)


class _AscendMeanDimFunction(_MeanDimFunction):
    @staticmethod
    def forward(ctx, inp, dim, keepdim, dtype):
        ctx.input_shape = tuple(inp.shape)
        ctx.input_dtype = inp.dtype
        ctx.dims = _normalize_mean_dims(dim, inp.ndim)
        with torch.no_grad():
            return mean_dim(inp, dim, keepdim, dtype=dtype)


def mean(inp, *, dtype=None):
    if torch.is_grad_enabled() and inp.requires_grad:
        if inp.is_complex() or (dtype is not None and dtype.is_complex):
            raise NotImplementedError(
                "FlagGems mean backward does not support complex tensors"
            )
        return _AscendMeanFunction.apply(inp, dtype)
    logger.debug("GEMS_ASCEND MEAN")
    M = inp.numel()
    dtype = _mean_dtype(inp, dtype)
    if M == 0:
        return torch.full([], float("nan"), dtype=dtype, device=inp.device)
    block_size = triton.next_power_of_2(math.ceil(math.sqrt(M)))
    block_size = min(block_size, _MAX_REDUCTION_BLOCK)
    inp = inp.contiguous()
    out = torch.empty([], dtype=dtype, device=inp.device)
    num_ctas = triton.cdiv(M, block_size)
    mid = torch.empty([num_ctas], dtype=torch.float32, device=inp.device)
    mid_block = min(triton.next_power_of_2(num_ctas), _MAX_REDUCTION_BLOCK)

    with torch_device_fn.device(inp.device):
        mean_kernel_1[(min(num_ctas, CORE_NUM),)](inp, mid, M, block_size)
        mean_kernel_2[(1,)](mid, out, M, num_ctas, mid_block)
    return out


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("mean"),
    key=["M", "N"],
)
@triton.jit
def mean_dim_kernel(X, Mean, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    for tile in range(ext.program_id(0), tl.cdiv(M, BLOCK_M), ext.num_programs(0)):
        rows = tile * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
        row_mask = rows < M
        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)[None, :]
            values = tl.load(X + rows * N + cols, row_mask & (cols < N), other=0.0)
            acc += values.to(tl.float32)
        result = tl.sum(acc, axis=1) / N
        tl.store(Mean + rows, result[:, None], row_mask)


def mean_dim(x, dim=None, keepdim=False, *, dtype=None):
    if torch.is_grad_enabled() and x.requires_grad:
        if x.is_complex() or (dtype is not None and dtype.is_complex):
            raise NotImplementedError(
                "FlagGems mean backward does not support complex tensors"
            )
        return _AscendMeanDimFunction.apply(x, dim, keepdim, dtype)
    logger.debug("GEMS_ASCEND MEAN_DIM")

    dtype = _mean_dtype(x, dtype)
    if dim is None or dim == [] or dim == ():
        out = mean(x, dtype=dtype)
        return out.reshape([1] * x.ndim) if keepdim else out

    dims = [dim] if isinstance(dim, int) else list(dim)
    ndim = max(x.ndim, 1)
    if any(not -ndim <= axis < ndim for axis in dims):
        raise IndexError(f"mean: dimension out of range for tensor of rank {x.ndim}")
    dims = [axis % ndim for axis in dims]
    if len(set(dims)) != len(dims):
        raise RuntimeError("mean: a dimension appears multiple times")
    if x.ndim == 0:
        return mean(x, dtype=dtype)

    N = math.prod(x.shape[axis] for axis in dims)
    shape = [
        1 if axis in dims else size
        for axis, size in enumerate(x.shape)
        if keepdim or axis not in dims
    ]
    M = math.prod(shape)
    if N == 0:
        return torch.full(shape, float("nan"), dtype=dtype, device=x.device)
    out = torch.empty(shape, dtype=dtype, device=x.device)
    if M == 0:
        return out
    x = dim_compress(x, dims)
    grid = lambda meta: (min(triton.cdiv(M, meta["BLOCK_M"]), CORE_NUM),)

    with torch_device_fn.device(x.device):
        mean_dim_kernel[grid](x, out, M, N)
    return out
