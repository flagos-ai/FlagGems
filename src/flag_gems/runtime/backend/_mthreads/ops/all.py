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
from typing import Sequence

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.all import all_dims as default_all_dims
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.foreach import is_flat_addressable
from flag_gems.utils.reduction_helpers import (
    contiguous_cast,
    fill_scalar_,
    normalize_dims,
)

shortname = __name__.split(".")[-1]
logger = logging.getLogger(__name__)

NAIVE_REDUCTION_CONFIGS = [
    triton.Config({"BLOCK_M": 4, "BLOCK_N": 1024}, num_warps=4),
    triton.Config({"BLOCK_M": 8, "BLOCK_N": 1024}, num_warps=4),
    triton.Config({"BLOCK_M": 16, "BLOCK_N": 1024}, num_warps=8),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 512}, num_warps=8),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 256}, num_warps=4),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 128}, num_warps=4),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=4),
    triton.Config({"BLOCK_M": 16, "BLOCK_N": 256}, num_warps=4),
    triton.Config({"BLOCK_M": 16, "BLOCK_N": 128}, num_warps=4),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 256}, num_warps=8),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_warps=4),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=8),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 256}, num_warps=8),
    triton.Config({"BLOCK_M": 256, "BLOCK_N": 256}, num_warps=8),
]


@triton.jit
def reduce_all(a, b):
    return a and b


@triton.autotune(configs=NAIVE_REDUCTION_CONFIGS, key=["M", "N"])
@triton.jit
def all_kernel_dim_strided(
    inp,
    out,
    M,
    N,
    INPUT_SHAPE,
    INPUT_STRIDES,
    REDUCE_DIM: tl.constexpr,
    STRIDE_REDUCE,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = rows.to(tl.int64)
    row_mask = rows < M

    remaining = rows
    offset = tl.full((BLOCK_M,), 0, tl.int64)
    for axis in tl.static_range(len(INPUT_SHAPE) - 1, -1, -1):
        if axis != REDUCE_DIM:
            offset += (remaining % INPUT_SHAPE[axis]) * INPUT_STRIDES[axis]
            remaining = remaining // INPUT_SHAPE[axis]
    base_ptr = inp + offset

    acc = tl.full([BLOCK_M, BLOCK_N], value=1, dtype=tl.int1)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)
        cols = cols.to(tl.int64)
        col_mask = cols < N
        mask = row_mask[:, None] and col_mask[None, :]
        vals = tl.load(
            base_ptr[:, None] + cols[None, :] * STRIDE_REDUCE, mask, other=1.0
        )
        acc = acc and (vals != 0)
    all_val = tl.reduce(acc, axis=1, combine_fn=reduce_all)
    tl.store(out + rows, all_val, mask=row_mask)


def _flatten_dim(shape: Sequence[int], dim: int):
    dim = dim % len(shape)
    n = shape[dim]
    inner = math.prod(shape[dim + 1 :]) if dim + 1 < len(shape) else 1
    outer = math.prod(shape[:dim]) if dim > 0 else 1
    return dim, n, inner, outer


def triton_all_dim_strided(
    inp: torch.Tensor, dim: int, keepdim: bool = False
) -> torch.Tensor:
    dim = dim % inp.ndim
    shape = list(inp.shape)
    dim, n, inner, outer = _flatten_dim(shape, dim)
    m = outer * inner

    stride = inp.stride()
    stride_reduce = stride[dim]
    dtype = torch.uint8 if inp.dtype == torch.uint8 else torch.bool
    out_flat = torch.empty((m,), dtype=dtype, device=inp.device)
    if m == 0 or n == 0:
        if n == 0:
            fill_scalar_(out_flat, 1)
        shape[dim] = 1
        result = out_flat.view(shape)
        return result if keepdim else result.squeeze(dim)
    grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]),)
    all_kernel_dim_strided[grid](
        inp,
        out_flat,
        m,
        n,
        tuple(inp.shape),
        tuple(inp.stride()),
        dim,
        stride_reduce,
    )

    shape[dim] = 1
    out = out_flat.view(shape)
    if not keepdim:
        out = out.squeeze(dim=dim)
    return out


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("naive_reduction"),
    key=["M", "N"],
)
@triton.jit
def all_kernel_dim(
    inp,
    out,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = ext.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    inp = inp + rows * N
    out = out + rows
    row_mask = rows < M

    _all = tl.full([BLOCK_M, BLOCK_N], value=1, dtype=tl.int1)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        col_mask = cols < N
        mask = row_mask and col_mask

        a = tl.load(inp + cols, mask, other=1.0)
        _all = _all and (a != 0)
    all = tl.reduce(_all, axis=1, combine_fn=reduce_all)
    tl.store(out, all[:, None], row_mask)


@libentry()
@triton.jit
def all_kernel_1(
    inp,
    mid,
    n_elements,
    mid_size,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inp_ptrs = inp + offset
    mask = offset < n_elements
    inp_val = tl.load(inp_ptrs, mask=mask, other=1.0)
    all_val = tl.reduce(inp_val != 0, axis=0, combine_fn=reduce_all)
    mid_ptr = mid + pid
    tl.store(mid_ptr, all_val)


@libentry()
@triton.jit
def all_kernel_2(mid, out, MID_SIZE, BLOCK_MID: tl.constexpr):
    offset = tl.arange(0, BLOCK_MID)
    mid_ptrs = mid + offset
    mask = offset < MID_SIZE
    mid_val = tl.load(mid_ptrs, mask=mask, other=1).to(tl.int1)
    all_val = tl.reduce(mid_val, axis=0, combine_fn=reduce_all)
    tl.store(out, all_val)


def all(inp):
    logger.debug("GEMS_MTHREADS ALL")
    n_elements = inp.numel()
    dtype = torch.uint8 if inp.dtype == torch.uint8 else torch.bool
    if n_elements == 0:
        return fill_scalar_(torch.empty((), dtype=dtype, device=inp.device), 1)
    # A full reduction is order-independent. Dense permutations contain
    # exactly numel() consecutive values starting at the tensor's data pointer.
    if not inp.is_contiguous():
        if inp.ndim == 2:
            flat = inp.stride() == (1, inp.size(0))
        else:
            flat = is_flat_addressable(inp)
        if not flat:
            inp = contiguous_cast(inp)
    block_size = triton.next_power_of_2(math.ceil(math.sqrt(n_elements)))
    block_size = min(block_size * 2, 4096, triton.next_power_of_2(n_elements))
    mid_size = triton.cdiv(n_elements, block_size)
    block_mid = triton.next_power_of_2(mid_size)

    device = inp.device
    mid = torch.empty((mid_size,), dtype=torch.bool, device=device)
    out = torch.empty([], dtype=dtype, device=device)

    with torch_device_fn.device(device):
        all_kernel_1[(mid_size, 1)](inp, mid, n_elements, mid_size, block_size)
        all_kernel_2[(1, 1)](mid, out, mid_size, block_mid)

    return out


def all_dim(inp, dim=None, keepdim=False):
    logger.debug("GEMS_MTHREADS ALL_DIM")
    if dim is None:
        out = all(inp)
        if keepdim:
            out = torch.reshape(out, [1] * inp.ndim)
        return out

    dims = normalize_dims(inp, dim)
    if inp.ndim == 0:
        return all(inp)
    dim = dims[0]

    with torch_device_fn.device(inp.device):
        return triton_all_dim_strided(inp, dim=dim, keepdim=keepdim)


def all_dims(inp, dim=None, keepdim=False):
    if dim is None or isinstance(dim, int):
        return all_dim(inp, dim=dim, keepdim=keepdim)
    return default_all_dims(inp, dim=dim, keepdim=keepdim)


__all__ = ["all", "all_dim", "all_dims"]
