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

import torch
import triton
import triton.language as tl

from flag_gems.runtime.backend._ascend.fmod_fp64 import _raw_bits
from flag_gems.utils import pointwise_dynamic


@triton.jit
def weak_f64_to_f32_bits(raw, NEG: tl.constexpr):
    if NEG:
        raw = raw ^ (-0x8000000000000000)
    sign = ((raw >> 32).to(tl.int32)) & (-0x80000000)
    magnitude = raw & 0x7FFFFFFFFFFFFFFF
    exponent64 = (magnitude >> 52).to(tl.int32)
    fraction = magnitude & 0x000FFFFFFFFFFFFF
    exponent = exponent64 - 896
    significand = fraction | (1 << 52)

    # The largest rounded binary32 significand needs 24 bits. For
    # subnormals increase the shift, stopping when half-ULP exceeds all
    # finite binary64 significands.
    shift = tl.minimum(29 + tl.maximum(1 - exponent, 0), 54)
    value = significand >> shift
    tail = significand & ((1 << shift.to(tl.int64)) - 1)
    half = 1 << (shift.to(tl.int64) - 1)
    round_up = (tail > half) | ((tail == half) & ((value & 1) != 0))
    value += round_up.to(tl.int64)
    normal = (tl.maximum(exponent, 1).to(tl.int64) << 23) + (value - (1 << 23))
    result = tl.where(exponent > 0, normal, value)
    result = tl.where(exponent64 == 0, 0, result)
    result = tl.minimum(result, 0x7F800000)
    nan = (fraction >> 29) | 0x7FC00000
    result = tl.where((exponent64 == 2047) & (fraction != 0), nan, result)
    return result.to(tl.int32) | sign


@pointwise_dynamic(
    is_tensor=[True, False],
    dtypes=[None, tl.constexpr],
    promotion_methods=[(0, "DEFAULT")],
)
@triton.jit
def _weak_fp64_to_fp32(x, NEG: tl.constexpr):
    return weak_f64_to_f32_bits(x, NEG).to(tl.float32, bitcast=True)


def weak_fp64_to_fp32(x):
    # Keep the value resident on the device and preserve rank-zero promotion.
    # Never read a scalar to the host or schedule an FP64 cast on CANN.
    out = torch.empty((1,), dtype=torch.float32, device=x.device)
    _weak_fp64_to_fp32(_raw_bits(x).reshape(1), x.is_neg(), out0=out)
    return out.reshape(())
