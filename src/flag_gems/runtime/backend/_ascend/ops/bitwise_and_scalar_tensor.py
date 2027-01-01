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

"""bitwise_and_scalar_tensor (bitwise_and.Scalar_Tensor) for Ascend.

``torch.bitwise_and(scalar, tensor)`` promotes a bool tensor with an integer
scalar to int64 (ATen promotion), and its generic Ascend binding falls back to
the generic pointwise kernel, which is launch-bound for the narrow dtypes and
very slow for the bool/scalar promotion path (0.09-0.73x of ATen in the
baseline).  For an exact-dtype result (int16/int32/uint8/int8 tensor with a
bool or in-range integer scalar, or bool tensor with a bool scalar) the
commutative op is executed by the packed 32-bit word kernel; the generic
pointwise kernel handles the promoted-result cases and other layouts.
"""

import logging

import torch

from flag_gems.ops.bitwise_and import bitwise_and_scalar_tensor as _generic

from ._bitwise_scalar_word import OP_AND, launch_scalar_word

logger = logging.getLogger(__name__)


def bitwise_and_scalar_tensor(A, B):
    logger.debug("GEMS_ASCEND BITWISE_AND_SCALAR_TENSOR")
    scalar, tensor = A, B
    if (
        isinstance(tensor, torch.Tensor)
        and not isinstance(scalar, torch.Tensor)
        and isinstance(scalar, (bool, int))
        and tensor.dtype
        in (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32)
        and not (tensor.dtype == torch.bool and not isinstance(scalar, bool))
    ):
        out = torch.empty_like(tensor)
        if launch_scalar_word(tensor, out, scalar, OP_AND):
            return out
    return _generic(A, B)
