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

from flag_gems.runtime import device as runtime_device
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.scalar_promotion import (
    cast_operand,
    comparison_dtype,
    comparison_payload,
    kernel_dtype,
    narrow_ascend_weak_fp64_tensors,
    pointwise_output,
)

logger = logging.getLogger(__name__)


@pointwise_dynamic(
    is_tensor=[True, True, False],
    dtypes=[None, None, tl.constexpr],
    promotion_methods=[(0, 1, "ALWAYS_BOOL")],
)
@triton.jit
def le_func(x, y, DTYPE: tl.constexpr):
    return x.to(DTYPE) <= y.to(DTYPE)


@pointwise_dynamic(
    is_tensor=[True, False, False, False],
    dtypes=[None, None, tl.constexpr, tl.constexpr],
    promotion_methods=[(0, 1, "ALWAYS_BOOL")],
)
@triton.jit
def le_func_scalar(x, y, DTYPE: tl.constexpr, Y_BITS: tl.constexpr):
    return x.to(DTYPE) <= cast_operand(y, DTYPE, Y_BITS)


def le(A, B):
    logger.debug("GEMS LE")
    dtype = comparison_dtype(A, B)
    out = pointwise_output((A, B), torch.bool)
    if (
        A.device.type == "npu" or runtime_device.vendor_name == "iluvatar"
    ) and dtype == torch.float64:
        from flag_gems.runtime.backend._ascend.compare_fp64 import compare_tensor

        return compare_tensor(A, B, out, "le")
    if (A.device.type == "npu" or runtime_device.vendor_name == "iluvatar") and (
        A.dtype == torch.float64 or B.dtype == torch.float64
    ):
        A, B = narrow_ascend_weak_fp64_tensors(A, B, dtype)
    return le_func(A, B, kernel_dtype(dtype), out0=out)


def le_scalar(A, B):
    logger.debug("GEMS LE_SCALAR")
    dtype = comparison_dtype(A, B)
    if dtype == torch.float64 and runtime_device.vendor_name == "iluvatar":
        from flag_gems.runtime.backend._ascend.compare_fp64 import compare_scalar

        return compare_scalar(A, B, "le")
    out = pointwise_output((A,), torch.bool)
    value, is_bits = comparison_payload(B, dtype)
    return le_func_scalar(A, value, kernel_dtype(dtype), is_bits, out0=out)
