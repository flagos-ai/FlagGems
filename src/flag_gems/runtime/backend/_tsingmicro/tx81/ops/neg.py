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

import triton
import triton.language as tl

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)


def _unwrap_if_constexpr(val):
    return val.value if isinstance(val, tl.constexpr) else val


@tl.constexpr
def _get_uint_dtype(num_bits):
    num_bits = _unwrap_if_constexpr(num_bits)
    return tl.core.get_int_dtype(num_bits, False)


@tl.constexpr
def _get_sign_bit_mask(num_bits):
    num_bits = _unwrap_if_constexpr(num_bits)
    return 1 << (num_bits - 1)


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def neg_func(x):
    # Flip the sign bit directly: unary `-x` (and `0.0 - x`) drops the sign of
    # zero on this backend, breaking the signed-zero contract.
    num_bits: tl.constexpr = x.dtype.primitive_bitwidth
    uint_dtype = _get_uint_dtype(num_bits)
    sign_bit_mask: tl.constexpr = _get_sign_bit_mask(num_bits)
    x_u = x.to(uint_dtype, bitcast=True)
    return (x_u ^ sign_bit_mask).to(x.dtype, bitcast=True)


def neg(A):
    if A.is_complex() or A.is_neg():
        # The kernel reads the real values in the storage: a complex tensor, or a view
        # that stands for the negation of its storage, takes the shared implementation.
        from flag_gems.ops.neg import neg as shared

        return shared(A)
    logger.debug("GEMS_TSINGMICRO_TX81 NEG")
    return neg_func(A)


def neg_(A):
    if A.is_complex() or A.is_neg():
        # The kernel reads the real values in the storage: a complex tensor, or a view
        # that stands for the negation of its storage, takes the shared implementation.
        from flag_gems.ops.neg import neg_ as shared

        return shared(A)
    logger.debug("GEMS_TSINGMICRO_TX81 NEG_")
    return neg_func(A, out0=A)
