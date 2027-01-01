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

import flag_gems
from flag_gems.ops.div import div_mode as _div_mode
from flag_gems.ops.div import div_mode_ as _div_mode_
from flag_gems.utils.arithmetic_contracts import normalize_binary_devices
from flag_gems.utils.shape_utils import broadcast

logger = logging.getLogger(__name__)


def _integer_floor(a, b):
    # The combined modulo and division exceed the NPU's local buffer.
    # A nonzero remainder changes truncation only for opposite signs.
    if not isinstance(b, torch.Tensor) and b == 0:
        b = a.new_zeros(())
    tensor = isinstance(b, torch.Tensor)
    if tensor:
        zero = flag_gems.eq_scalar(b, 0)
        b = flag_gems.where_scalar_self(zero, 1, b)
    q = _div_mode(a, b, "trunc")
    negative = flag_gems.lt_scalar(a, 0)
    opposite = negative
    if tensor:
        opposite = flag_gems.logical_xor(negative, flag_gems.lt_scalar(b, 0))
    elif b < 0:
        opposite = flag_gems.logical_not(negative)
    adjust = flag_gems.logical_and(opposite, flag_gems.ne(a, flag_gems.mul(q, b)))
    result = flag_gems.where_self(adjust, flag_gems.sub(q, 1), q)
    if tensor:
        # Match the generic int16/int32 floor division by zero convention.
        fill = flag_gems.where_scalar_self(negative, -2, torch.full_like(a, -1))
        result = flag_gems.where_self(zero, fill, result)
    return result


def _scalar_floor(x, divisor):
    # Ascend scalar floor retains the Python divisor's precision. A rounded
    # float32 quotient alone cannot tell which side of an integer it was on.
    n = flag_gems.round(flag_gems.mul(x, 1.0 / divisor).contiguous())
    hi = flag_gems.bitwise_and_scalar(n.view(torch.int32), -4096).view(torch.float32)
    lo = flag_gems.sub(n, hi)
    # Compare x with n * divisor. Products of two 12-bit pieces fit in fp32.
    remainder, tail = x, divisor
    for _ in range(3):
        exponent = math.frexp(tail)[1] - 12
        part = math.ldexp(round(math.ldexp(tail, -exponent)), exponent)
        remainder = flag_gems.sub(remainder, hi, alpha=part)
        remainder = flag_gems.sub(remainder, lo, alpha=part)
        tail -= part
        if not tail:
            break
    if tail:
        remainder = flag_gems.sub(remainder, n, alpha=tail)
    if divisor < 0:
        remainder = flag_gems.neg(remainder)
    # Allow half a double-precision ulp at an exact integer boundary.
    threshold = flag_gems.mul(flag_gems.abs(x), -(2.0**-53))
    return flag_gems.where_self(
        flag_gems.lt(remainder, threshold), flag_gems.sub(n, 1), n
    )


def _float32(x):
    if isinstance(x, torch.Tensor) and x.dtype != torch.float32:
        return flag_gems.to_copy(x, dtype=torch.float32)
    return x


def _npu_round(a, b, mode):
    if mode not in ("floor", "trunc") or not isinstance(a, torch.Tensor):
        return None
    if a.device.type != "npu":
        return None
    dtype = torch.result_type(a, b)
    # Let div.py handle FP16 tensor rounding before any casts. It preserves
    # floor's signed zeros and infinities and handles zero-dimensional FP64.
    if isinstance(b, torch.Tensor) and dtype == torch.float16:
        return None
    if dtype in (torch.float16, torch.bfloat16, torch.float32):
        # Limit temporary storage and keep each Ascend launch below 65536 programs.
        tensor = isinstance(b, torch.Tensor)
        shape = broadcast(a.shape, b.shape) if tensor else a.shape
        limit = 1 << 25
        if math.prod(shape) > limit:
            out = torch.empty(shape, dtype=dtype, device=a.device)
            a = a.expand(shape).reshape(-1)
            b = b.expand(shape).reshape(-1) if tensor else b
            for start in range(0, out.numel(), limit):
                span = slice(start, start + limit)
                rhs = b[span] if tensor else b
                block = _npu_round(a[span], rhs, mode)
                flag_gems.copy_(out.view(-1)[span], block)
            return out
        # Ascend cannot lower the generic floor_divide fmod. Round in
        # float32 before narrowing the output, including for half inputs.
        a, b = _float32(a), _float32(b)
        if mode == "trunc":
            # Use the corrected FP32 quotient before truncation. A separate
            # true_divide can cross an integer boundary on Ascend.
            result = _div_mode(a, b, mode)
        elif isinstance(b, (float, int)) and 2**-126 <= abs(b) < 2**127:
            result = _scalar_floor(a, b)
        else:
            result = flag_gems.floor(flag_gems.true_divide(a, b))
        if dtype != result.dtype:
            return flag_gems.to_copy(result, dtype=dtype)
        return result
    if mode == "floor" and dtype in (torch.int16, torch.int32):
        return _integer_floor(a, b)
    return None


def div_mode(A, B, rounding_mode=None):
    A, B = normalize_binary_devices(A, B)
    result = _npu_round(A, B, rounding_mode)
    if result is None:
        return _div_mode(A, B, rounding_mode)
    logger.debug("GEMS DIV_MODE")
    return result


def div_mode_(A, B, rounding_mode=None):
    A, B = normalize_binary_devices(A, B, inplace=True)
    result = _npu_round(A, B, rounding_mode)
    if result is None:
        return _div_mode_(A, B, rounding_mode)
    logger.debug("GEMS DIV_MODE_")
    if result.is_floating_point() and not A.is_floating_point():
        raise RuntimeError("div_: cannot cast floating result to integer output")
    return flag_gems.copy_(A, result)


def div_tensor_mode(self, other, *, rounding_mode=None):
    logger.debug("GEMS DIV_TENSOR_MODE")
    return flag_gems.div_mode(self, other, rounding_mode)


def div_tensor_mode_(self, other, *, rounding_mode=None):
    logger.debug("GEMS DIV_TENSOR_MODE_")
    return flag_gems.div_mode_(self, other, rounding_mode)
