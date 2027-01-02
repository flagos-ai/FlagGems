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

"""__and__.Tensor for Ascend: route to the tuned 32-bit word AND kernel.

``__and__.Tensor`` and ``bitwise_and.Tensor`` are the same ATen operation's two
overloads.  The generic ``and_tensor`` wrapper reaches
``flag_gems.ops.bitwise_and.bitwise_and_tensor`` through a module-level import
that binds the *generic* function before the backend override is installed, so
on Ascend it silently misses the tuned ``_ascend.ops.bitwise_and_tensor``
kernel (0.18-0.74x of ATen in the baseline).  This override calls the live
backend implementation for the same-shape contiguous case, which packs narrow
elements into 32-bit words; every other layout keeps the generic pointwise
fallback, whose broadcast support is broader than the Ascend strided kernel's.
"""

import logging

import torch

from flag_gems.ops.bitwise_and import bitwise_and_tensor as _generic_bitwise_and

from .bitwise_and_tensor import bitwise_and_tensor

logger = logging.getLogger(__name__)


def and_tensor(self, other):
    logger.debug("GEMS_ASCEND AND_TENSOR")
    if (
        isinstance(self, torch.Tensor)
        and isinstance(other, torch.Tensor)
        and self.dtype == other.dtype
        and self.shape == other.shape
        and self.is_contiguous()
        and other.is_contiguous()
    ):
        return bitwise_and_tensor(self, other)
    return _generic_bitwise_and(self, other)
