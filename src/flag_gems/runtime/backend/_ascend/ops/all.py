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
from flag_gems.utils.reduction_helpers import normalize_dims

logger = logging.getLogger(__name__)

# Ascend's local buffer is smaller than the tile selected by the generic
# sqrt-based reduction heuristic for very large tensors. Keep each reduction
# tile bounded and let the second stage consume multiple tiles when needed.
_ASCEND_ALL_MAX_BLOCK_SIZE = 4096
_ASCEND_MAX_CORE_DIM = 65535


# torch.all: Tests if all elements in input evaluate to True. If the dtype of input
#            is not BOOL, then test if all elements in input evaluate to non-zero value
# In triton function, test if all elements in input evaluate to non-zero value is ok.


@triton.jit
def reduce_all(a, b):
    return a & b


@libentry()
@triton.autotune(configs=runtime.get_tuned_config("all"), key=["M", "N"])
@triton.jit
def all_kernel_dim(
    inp,
    out,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Map the program id to the row of inp it should compute.
    workers = ext.num_programs(0)
    pid = ext.program_id(0)

    total_workloads = tl.cdiv(M, BLOCK_M)
    workloads = tl.cdiv(total_workloads, workers)

    for w in range(workloads):
        work_id = pid + w * workers
        rows = work_id * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
        ninp = inp + rows * N
        nout = out + rows
        row_mask = rows < M

        _all = tl.full([BLOCK_M, BLOCK_N], value=1, dtype=tl.int1)
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)[None, :]
            col_mask = cols < N
            mask = row_mask & col_mask

            a = tl.load(ninp + cols, mask, other=1.0)
            _all = _all & (a != 0)
        all = tl.reduce(_all, axis=1, combine_fn=reduce_all)
        tl.store(nout, all[:, None], row_mask)


@libentry()
@triton.jit
def all_kernel_1(
    inp,
    mid,
    n_elements,
    mid_size,
    BLOCK_SIZE: tl.constexpr,
):
    for pid in range(
        ext.program_id(0), tl.cdiv(n_elements, BLOCK_SIZE), ext.num_programs(0)
    ):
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
    _all = tl.full([BLOCK_MID], value=1, dtype=tl.int1)
    for start in range(0, MID_SIZE, BLOCK_MID):
        offset = start + tl.arange(0, BLOCK_MID)
        mid_ptrs = mid + offset
        mask = offset < MID_SIZE
        mid_val = tl.load(mid_ptrs, mask=mask, other=1).to(tl.int1)
        _all = _all & mid_val
    all_val = tl.reduce(_all, axis=0, combine_fn=reduce_all)
    tl.store(out, all_val)


def _reduction_block_size(numel):
    block_size = triton.next_power_of_2(math.ceil(math.sqrt(numel)))
    return min(block_size, _ASCEND_ALL_MAX_BLOCK_SIZE)


def _reduction_mid_block_size(mid_size):
    return min(triton.next_power_of_2(mid_size), _ASCEND_ALL_MAX_BLOCK_SIZE)


def _reduction_grid_size(mid_size):
    return min(mid_size, _ASCEND_MAX_CORE_DIM)


def all(inp):
    logger.debug("GEMS_ASCEND ALL")
    inp = inp.contiguous()
    n_elements = inp.numel()

    dtype = torch.uint8 if inp.dtype == torch.uint8 else torch.bool
    out = torch.empty([], dtype=dtype, device=inp.device)
    if n_elements == 0:
        # torch.all of an empty tensor is True.
        out.fill_(True)
        return out

    block_size = _reduction_block_size(n_elements)
    mid_size = triton.cdiv(n_elements, block_size)
    block_mid = _reduction_mid_block_size(mid_size)
    grid_size = _reduction_grid_size(mid_size)

    mid = torch.empty((mid_size,), dtype=torch.bool, device=inp.device)

    with torch_device_fn.device(inp.device):
        all_kernel_1[(grid_size, 1)](inp, mid, n_elements, mid_size, block_size)
        all_kernel_2[(1, 1)](mid, out, mid_size, block_mid)

    return out


def all_dim(inp, dim=None, keepdim=False):
    return all_dims(inp, dim=dim, keepdim=keepdim)


def all_dims(inp, dim=None, keepdim=False):
    logger.debug("GEMS_ASCEND ALL_DIMS")
    if dim is None:
        result = all(inp)
        return result.reshape([1] * inp.ndim) if keepdim else result

    # An explicitly empty axis list applies the truth test elementwise.
    dims = [] if dim == [] or dim == () else normalize_dims(inp, dim)
    if inp.ndim == 0:
        return all(inp)

    shape = [1 if d in dims else size for d, size in enumerate(inp.shape)]
    final_shape = (
        shape if keepdim else [size for d, size in enumerate(shape) if d not in dims]
    )
    dtype = torch.uint8 if inp.dtype == torch.uint8 else torch.bool
    out = torch.empty(final_shape, dtype=dtype, device=inp.device)
    N = math.prod(inp.shape[d] for d in dims)
    M = out.numel()
    if M == 0:
        return out
    if N == 0:
        return out.fill_(True)

    inp = dim_compress(inp, dims) if dims else inp.contiguous()

    def grid(meta):
        return (min(triton.cdiv(M, meta["BLOCK_M"]), 40),)

    with torch_device_fn.device(inp.device):
        all_kernel_dim[grid](inp, out, M, N)
    return out
