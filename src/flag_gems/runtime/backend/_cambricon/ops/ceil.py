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
from flag_gems.utils import libentry, libtuner

from ..utils import TOTAL_CORE_NUM

logger = logging.getLogger(__name__)


@libtuner(
    configs=[
        triton.Config(kwargs={"BLOCK_SIZE": 4096}, num_stages=1, num_warps=1),
        triton.Config(kwargs={"BLOCK_SIZE": 16384}, num_stages=1, num_warps=1),
        triton.Config(kwargs={"BLOCK_SIZE": 65536}, num_stages=1, num_warps=1),
        triton.Config(kwargs={"BLOCK_SIZE": 131072}, num_stages=1, num_warps=1),
    ],
    key=["n_elements", "inplace"],
    restore_value=["OUT_ptr"],
)
@libentry()
@triton.jit
def ceil_kernel(
    X_ptr,
    OUT_ptr,
    n_elements,
    inplace: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_jobs = tl.num_programs(0)
    block_start = pid * BLOCK_SIZE
    step = num_jobs * BLOCK_SIZE
    block_start = block_start.to(tl.int64)
    for off in range(block_start, n_elements, step):
        offsets = off + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(X_ptr + offsets, mask=mask)
        # An integer is its own ceil.
        if x.dtype.is_floating():
            result = tl.ceil(x.to(tl.float32)).to(x.dtype)
        else:
            result = x
        tl.store(OUT_ptr + offsets, result, mask=mask)


def ceil(A):
    logger.debug("GEMS_CAMBRICON CEIL")
    A = A.contiguous()
    out = torch.empty_like(A)
    N = A.numel()
    if N == 0:
        return out
    grid_fn = lambda meta: (min(triton.cdiv(N, meta["BLOCK_SIZE"]), TOTAL_CORE_NUM),)
    with torch_device_fn.device(A.device):
        ceil_kernel[grid_fn](A, out, N, False)
    return out


def ceil_out(A, *, out=None):
    logger.debug("GEMS_CAMBRICON CEIL_OUT")
    A = A.contiguous()
    N = A.numel()
    if out is None:
        out = torch.empty_like(A)
    if N == 0:
        return out
    grid_fn = lambda meta: (min(triton.cdiv(N, meta["BLOCK_SIZE"]), TOTAL_CORE_NUM),)
    with torch_device_fn.device(A.device):
        ceil_kernel[grid_fn](A, out, N, False)
    return out


def ceil_(A):
    logger.debug("GEMS_CAMBRICON CEIL_")
    A_contig = A.contiguous()
    N = A_contig.numel()
    if N == 0:
        return A
    grid_fn = lambda meta: (min(triton.cdiv(N, meta["BLOCK_SIZE"]), TOTAL_CORE_NUM),)
    with torch_device_fn.device(A.device):
        ceil_kernel[grid_fn](A_contig, A_contig, N, True)
    if not A.is_contiguous():
        A.copy_(A_contig)
    return A
