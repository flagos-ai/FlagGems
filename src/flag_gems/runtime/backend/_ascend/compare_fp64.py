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

from flag_gems.runtime.backend._ascend.clamp_fp64 import _fp64_key, _fp64_nan, _raw_bits
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.scalar_promotion import scalar_payload


@pointwise_dynamic(
    is_tensor=[True, False, False, False],
    dtypes=[None, None, tl.constexpr, tl.constexpr],
    promotion_methods=[(0, "ALWAYS_BOOL")],
)
@triton.jit
def _compare_fp64_bits(x, scalar, OP: tl.constexpr, NEG_IN: tl.constexpr):
    if NEG_IN:
        x = x ^ (-0x8000000000000000)
    scalar = scalar.to(tl.int64)
    x_key, scalar_key = _fp64_key(x), _fp64_key(scalar)
    unordered = _fp64_nan(x) | _fp64_nan(scalar)
    if OP == "ne":
        return unordered | (x_key != scalar_key)
    elif OP == "gt":
        return ~unordered & (x_key > scalar_key)
    elif OP == "ge":
        return ~unordered & (x_key >= scalar_key)
    elif OP == "lt":
        return ~unordered & (x_key < scalar_key)
    else:
        return ~unordered & (x_key <= scalar_key)


def compare_scalar(inp, value, op):
    neg = inp.is_neg()
    if isinstance(value, int):
        if value < -(1 << 63):
            raise OverflowError("can't convert negative int to unsigned")
        if value >= 1 << 64:
            raise OverflowError("int too big to convert")
        if neg and value >= 1 << 63:
            # ATen's lazy-neg scalar path cannot negate an unsigned-only value.
            raise RuntimeError(
                "value cannot be converted to type int64_t without overflow"
            )
    bits, _ = scalar_payload(float(value), torch.float64)
    out = torch.empty(inp.shape, dtype=torch.bool, device=inp.device)
    if inp.numel() == 0:
        return out
    # BiSheng cannot broadcast an FP64 scalar; compare ordered int64 bit
    # keys without rounding either operand or materializing strided inputs.
    return _compare_fp64_bits(_raw_bits(inp), bits, op, neg, out0=out)
