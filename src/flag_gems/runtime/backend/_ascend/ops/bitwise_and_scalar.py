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

"""bitwise_and_scalar (bitwise_and.Scalar) for Ascend.

``bitwise_and.Scalar`` had no Ascend override (only the in-place
``bitwise_and_scalar_`` did), so the generic pointwise kernel ran
(2.0-4.4x of ATen in the baseline, 0.1 ms on 4096x4096 vs 0.012 ms for the
packed word kernel).  Contiguous integer/bool tensors are streamed through a
packed 32-bit word kernel with the scalar replicated into every lane of the
word; other layouts and the bool-tensor-with-integer-scalar promotion case
keep the generic implementation.
"""

import logging

import torch

from flag_gems.ops.bitwise_and import bitwise_and_scalar as _generic

from ._bitwise_scalar_word import OP_AND, launch_scalar_word

logger = logging.getLogger(__name__)


def bitwise_and_scalar(A, B):
    logger.debug("GEMS_ASCEND BITWISE_AND_SCALAR")
    if (
        isinstance(A, torch.Tensor)
        and not isinstance(B, torch.Tensor)
        and isinstance(B, (bool, int))
        and A.dtype in (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32)
        and not (A.dtype == torch.bool and not isinstance(B, bool))
    ):
        out = torch.empty_like(A)
        if launch_scalar_word(A, out, B, OP_AND):
            return out
    return _generic(A, B)
