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
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

_SMALL_NUMEL = 4096

config_small = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    kunlunAutoGrid=True,
    unroll_num=16,
)
config_large = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    unroll_num=8,
)


@triton.jit
def _bitwise_left_shift(a, b):
    # ATen defines out-of-range shift counts (count >= dtype bit width, or
    # negative) as 0. The device shift instruction instead wraps the count
    # modulo the register width, so a count of e.g. 32 on int8/int16/int32
    # would yield `a` instead of 0. Mask those lanes explicitly and keep the
    # hardware result for in-range counts (which matches ATen's truncation).
    # Used by the launch-bound small path and the scalar variants, where the
    # branchless `where` is cheap enough.
    num_bits: tl.constexpr = a.dtype.primitive_bitwidth
    return tl.where((b >= 0) & (b < num_bits), a << b, 0)


@triton.jit
def _bitwise_left_shift_large(a, b):
    # Large tensors on XPU are instruction-bound rather than bandwidth-bound:
    # a compare+select nearly doubles the kernel time. Use formulations that
    # avoid the select on the hot path while keeping ATen's out-of-range
    # semantics (count >= bit width or negative -> 0).
    num_bits: tl.constexpr = a.dtype.primitive_bitwidth
    if num_bits == 8:
        # min() maps every out-of-range count (negative counts bitcast to a
        # large unsigned value) to 8; shifting by the full 8 bits in the wider
        # int16 leaves no low bits, so the truncation back to int8 yields 0.
        shift = tl.minimum(b.to(tl.uint8, bitcast=True), 8).to(tl.int16)
        return (a.to(tl.int16) << shift).to(tl.int8)
    elif num_bits == 16:
        shift = tl.minimum(b.to(tl.uint16, bitcast=True), 16).to(tl.int32)
        return (a.to(tl.int32) << shift).to(tl.int16)
    elif num_bits == 32:
        valid = (b.to(tl.uint32, bitcast=True) < 32).to(tl.int32)
        return (a << b) & (-valid)
    else:
        valid = (b.to(tl.uint64, bitcast=True) < 64).to(tl.int64)
        return (a << b) & (-valid)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def bitwise_left_shift_kernel(a, b):
    return _bitwise_left_shift(a, b)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")], config=config_small)
@triton.jit
def bitwise_left_shift_small(a, b):
    return _bitwise_left_shift(a, b)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")], config=config_large)
@triton.jit
def bitwise_left_shift_large(a, b):
    return _bitwise_left_shift_large(a, b)


@pointwise_dynamic(
    is_tensor=[True, False],
    promotion_methods=[(0, 1, "DEFAULT")],
    config=config_small,
)
@triton.jit
def bitwise_left_shift_scalar_small(a, b):
    return _bitwise_left_shift(a, b)


@pointwise_dynamic(
    is_tensor=[True, False],
    promotion_methods=[(0, 1, "DEFAULT")],
    config=config_large,
)
@triton.jit
def bitwise_left_shift_scalar_large(a, b):
    return _bitwise_left_shift(a, b)


def _left_shift_kernel(a, b, *, out=None, out0=None):
    large = a.numel() > _SMALL_NUMEL
    if out is not None:
        if large:
            return bitwise_left_shift_large(a, b, out0=out)
        return bitwise_left_shift_small(a, b, out0=out)
    if out0 is not None:
        if large:
            return bitwise_left_shift_large(a, b, out0=out0)
        return bitwise_left_shift_small(a, b, out0=out0)
    if large:
        return bitwise_left_shift_large(a, b)
    return bitwise_left_shift_small(a, b)


def bitwise_left_shift(self, other, *, out=None):
    logger.debug("GEMS_KUNLUNXIN BITWISE_LEFT_SHIFT")
    if not isinstance(other, torch.Tensor):
        # Tensor_Scalar entry: keep the generic kernel (pre-change behavior).
        return bitwise_left_shift_kernel(self, other)
    if (
        self.dtype == other.dtype
        and self.shape == other.shape
        and self.is_contiguous()
        and other.is_contiguous()
    ):
        # Same-shape/same-dtype/contiguous fast path: allocate with
        # torch.empty_strided (allocation only, no compute) and pass out0= so
        # the generated wrapper skips per-call promotion/allocation (same
        # recipe as bitwise_and_tensor).
        out = torch.empty_strided(
            self.shape, self.stride(), dtype=self.dtype, device=self.device
        )
        return _left_shift_kernel(self, other, out0=out)
    return _left_shift_kernel(self, other, out=out)


def bitwise_left_shift_(self, other):
    logger.debug("GEMS_KUNLUNXIN BITWISE_LEFT_SHIFT_")
    if isinstance(other, torch.Tensor):
        return _left_shift_kernel(self, other, out0=self)
    if self.numel() > _SMALL_NUMEL:
        return bitwise_left_shift_scalar_large(self, other, out0=self)
    return bitwise_left_shift_scalar_small(self, other, out0=self)
