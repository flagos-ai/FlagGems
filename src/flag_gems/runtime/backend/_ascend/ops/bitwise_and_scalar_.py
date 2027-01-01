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

"""In-place bitwise AND with a scalar (``A &= B``) for Ascend.

Streams 32-bit words: the scalar is replicated into every lane of a word on
the host and one persistent grid, capped at the vector-core count, moves the
data.  ``bool`` tensors take the same packed word path (``True`` is the
identity, ``False`` zeroes every byte).  Non-contiguous inputs fall back to
the generic pointwise kernel on a contiguous copy that is written back, which
keeps the in-place contract intact.
"""

import logging

import torch

from ._bitwise_scalar_word import OP_AND, launch_scalar_word

logger = logging.getLogger(__name__)


def bitwise_and_scalar_(A, B):
    logger.debug("GEMS_ASCEND BITWISE_AND_SCALAR_")
    if A.numel() == 0:
        return A
    if isinstance(B, torch.Tensor):
        B = B.item()
    if not isinstance(B, (bool, int)):
        raise TypeError(f"bitwise_and_: unsupported scalar type {type(B)}")
    if A.dtype == torch.bool and not isinstance(B, bool):
        # ATen promotes bool & int to int64; in-place result stays bool.
        B = bool(int(B) & 1)
    if A.dtype not in (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32):
        raise NotImplementedError(f"bitwise_and_scalar_ unsupported dtype {A.dtype}")

    if A.is_contiguous():
        if not launch_scalar_word(A, A, B, OP_AND):
            _fallback_inplace(A, B)
        return A

    base = A.contiguous()
    if not launch_scalar_word(base, base, B, OP_AND):
        _fallback_inplace(base, B)
    A.copy_(base)
    return A


def _fallback_inplace(A, B):
    from flag_gems.ops.bitwise_and import bitwise_and_scalar_ as _generic

    _generic(A, B)
