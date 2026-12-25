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

from flag_gems.ops.__lshift__ import _lshift_tensor_kernel

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _lshift_scalar_kernel(value, shift):
    # ATen defines out-of-range scalar shift counts (negative or >= the dtype
    # bit width) as 0; the XPU shift instruction wraps the count modulo the
    # register width instead, so a count of -1 shifts by 31 (int32) / 63
    # (int64) and produces nonzero output. Mask those lanes explicitly.
    num_bits: tl.constexpr = value.dtype.primitive_bitwidth
    return tl.where((shift >= 0) & (shift < num_bits), value << shift, 0)


def __lshift__(self: torch.Tensor, other, *, out=None) -> torch.Tensor:
    """Apply bitwise left shift for tensor and scalar operands."""
    logger.debug("GEMS_KUNLUNXIN __LSHIFT__")
    kernel = _lshift_tensor_kernel if torch.is_tensor(other) else _lshift_scalar_kernel
    if out is None:
        return kernel(self, other)
    kernel(self, other, out0=out)
    return out


def __lshift___out(self: torch.Tensor, other, *, out) -> torch.Tensor:
    """Apply bitwise left shift for tensor and scalar operands (out variant)."""
    logger.debug("GEMS_KUNLUNXIN __LSHIFT__ OUT")
    return __lshift__(self, other, out=out)
