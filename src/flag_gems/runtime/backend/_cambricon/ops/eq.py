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

import flag_gems
from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import libentry

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)
device = device.name


@pointwise_dynamic(promotion_methods=[(0, 1, "ALWAYS_BOOL")])
@triton.jit
def eq_func(x, y):
    return x == y


@libentry()
@triton.jit
def _eq_rows(a, b, out, n, width, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < n
    x = tl.load(a + offsets, mask=valid, other=0)
    y = tl.load(b + offsets % width)
    tl.store(out + offsets, x == y, mask=valid)


def eq(A, B):
    if A.device != B.device:
        if A.device.type == device:
            B = B.to(A.device)
        else:
            A = A.to(B.device)
    logger.debug("GEMS_CAMBRICON EQ")
    # FP8 storage can be decoded on MLU, but cannot be loaded by Triton.
    if A.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        A = A.to(torch.float32)
    if B.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        B = B.to(torch.float32)
    if A.dtype == torch.int64 or B.dtype == torch.int64:
        # Some MLU int64 block loads read the wrong lane on zero strides.
        if A.shape != B.shape or 0 in A.stride() or 0 in B.stride():
            # A dense suffix repeats exactly once per row.
            if A.ndim < B.ndim:
                A, B = B, A
            if (
                A.is_contiguous()
                and B.is_contiguous()
                and A.ndim > B.ndim > 0
                and A.shape[-B.ndim :] == B.shape
                and 0 < A.numel() < 2**31
                and A.dtype == B.dtype
            ):
                result = torch.empty_like(A, dtype=torch.bool)
                with torch_device_fn.device(A.device):
                    _eq_rows[(triton.cdiv(A.numel(), 2048),)](
                        A, B, result, A.numel(), B.numel(), 2048
                    )
                return result
            from flag_gems.ops.eq import eq_func as shared_eq

            return shared_eq(A, B)
    return eq_func(A, B)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "ALWAYS_BOOL")])
@triton.jit
def eq_func_scalar(x, y):
    return x == y


def eq_scalar(A, B):
    logger.debug("GEMS_CAMBRICON EQ_SCALAR")
    return eq_func_scalar(A, B)


def equal(x: torch.Tensor, y: torch.Tensor) -> bool:
    logger.debug("GEMS_CAMBRICON EQUAL")
    if x.shape != y.shape:
        return False
    eq_tensor = eq(x, y)
    return bool(flag_gems.all(eq_tensor).item())
