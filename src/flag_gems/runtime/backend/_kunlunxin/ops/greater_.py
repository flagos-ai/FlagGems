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

from flag_gems.ops.greater_ import greater_ as _generic_greater_
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_UNROLL = 8
_BUF = 4096


def _pick_block(n):
    if n >= 1_048_576 and n % 32768 == 0:
        return 32768, 8, False
    if n >= 262_144 and n % 16384 == 0:
        return 16384, 8, False
    if n >= 16384 and n % 16384 == 0:
        return 16384, 8, False
    if n <= 65536:
        return 2048, 4, True
    return 16384, 8, True


@triton.jit
def _gt_value(a, b, FLOAT: tl.constexpr):
    if FLOAT:
        # Arithmetic form of a > b: d saturates to 1 for any positive
        # difference and to 0 otherwise; NaN maps to 0 like the ordered compare.
        d = a.to(tl.float32) - b.to(tl.float32)
        t = tl.minimum(tl.maximum(d * 1e30 * 1e30, 0.0), 1.0)
        return t.to(a.dtype)
    return (a > b).to(a.dtype)


@triton.jit(do_not_specialize=["n_elements"])
def greater_inplace_kernel(
    a_ptr, b_ptr, n_elements, BLOCK_SIZE: tl.constexpr, FLOAT: tl.constexpr
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    a = tl.load(a_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    tl.store(a_ptr + offsets, _gt_value(a, b, FLOAT), mask=mask)


@triton.jit
def greater_inplace_kernel_unmasked(
    a_ptr, b_ptr, BLOCK_SIZE: tl.constexpr, FLOAT: tl.constexpr
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    a = tl.load(a_ptr + offsets)
    b = tl.load(b_ptr + offsets)
    tl.store(a_ptr + offsets, _gt_value(a, b, FLOAT))


def greater_(A, B):
    logger.debug("GEMS_KUNLUNXIN GREATER_")
    if (
        hasattr(B, "shape")
        and A.shape == B.shape
        and A.dtype == B.dtype
        and A.is_contiguous()
        and B.is_contiguous()
        and A.device == B.device
    ):
        n = A.numel()
        if n == 0:
            return A
        is_float = A.is_floating_point() and A.dtype is not torch.float64
        block, warps, masked = _pick_block(n)
        grid = (triton.cdiv(n, block),)
        with torch_device_fn.device(A.device):
            if masked:
                greater_inplace_kernel[grid](
                    A,
                    B,
                    n,
                    BLOCK_SIZE=block,
                    num_warps=warps,
                    FLOAT=is_float,
                    unroll_num=_UNROLL,
                    buffer_size_limit=_BUF,
                )
            else:
                greater_inplace_kernel_unmasked[(n // block,)](
                    A,
                    B,
                    BLOCK_SIZE=block,
                    num_warps=warps,
                    FLOAT=is_float,
                    unroll_num=_UNROLL,
                    buffer_size_limit=_BUF,
                )
        return A
    return _generic_greater_(A, B)
