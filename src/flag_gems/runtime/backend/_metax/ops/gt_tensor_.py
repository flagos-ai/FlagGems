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

from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)


@triton.jit
def _gt_inplace_kernel(a_ptr, b_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    a = tl.load(a_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    result = tl.where(a > b, 1.0, 0.0)
    tl.store(a_ptr + offsets, result, mask=mask)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _gt_inplace_nd_func(x, y):
    # Return a float result and let the store cast it to the receiver's dtype.
    # Casting the boolean comparison result to bf16 directly lowers to
    # ``arith.uitofp i1 -> bf16``, which the MetaX compiler rejects in
    # ConvertTritonGPUToLLVM; going through fp32 avoids that path.
    if x.dtype.is_fp64() or y.dtype.is_fp64():
        cond = x.to(tl.float64) > y.to(tl.float64)
    elif x.dtype.is_floating() or y.dtype.is_floating():
        cond = x.to(tl.float32) > y.to(tl.float32)
    elif x.dtype.is_int_unsigned() or y.dtype.is_int_unsigned():
        cond = x.to(tl.uint64) > y.to(tl.uint64)
    else:
        cond = x.to(tl.int64) > y.to(tl.int64)
    return tl.where(cond, 1.0, 0.0)


def gt_tensor_(A, B):
    logger.debug("GEMS_METAX GT_TENSOR_")
    n_elements = A.numel()
    if n_elements == 0:
        return A
    if A.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) or (
        torch.is_grad_enabled() and (A.requires_grad or B.requires_grad)
    ):
        from flag_gems.ops.gt_ import gt_tensor_ as generic_gt_tensor_

        return generic_gt_tensor_(A, B)
    if (
        tuple(A.shape) != tuple(B.shape)
        or not A.is_contiguous()
        or not B.is_contiguous()
    ):
        _gt_inplace_nd_func(A, B, out0=A)
        return A
    grid = (triton.cdiv(n_elements, 1024),)
    _gt_inplace_kernel[grid](A, B, n_elements, BLOCK_SIZE=1024)
    return A
