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

"""
__iand__.Tensor for Ascend: route to the tuned in-place AND kernel.

``__iand__.Tensor`` and ``bitwise_and_.Tensor`` are the same ATen operation's
two overloads.  The generic ``__iand__`` module imports
``bitwise_and_tensor_`` from ``flag_gems.ops.bitwise_and`` at import time, so on
Ascend it binds the *generic* function before the backend override is installed
and never reaches ``_ascend.ops.bitwise_and_tensor_`` (0.18-0.76x of ATen in the
baseline).  Same-shape contiguous pairs dispatch to the Ascend kernel; every
other layout keeps the generic pointwise fallback, whose broadcast support is
broader than the Ascend strided kernel's.
"""

"""
__iand___scalar for Ascend: keep the Ascend bitwise_and_scalar_ kernel.

The generic ``__iand__`` module imports ``bitwise_and_scalar_`` from
``flag_gems.ops.bitwise_and`` at import time, so on Ascend the scalar branch of
``__iand__.Scalar`` binds the *generic* pointwise function before the backend
override is installed.  The Ascend ``bitwise_and_scalar_`` kernel was recently
reworked to operate on packed 32-bit words (bool tensors used to be handled
byte-wise), so the wrapper is routed to the live backend function here.
"""

import logging

import torch

from flag_gems.ops.bitwise_and import bitwise_and_tensor_ as _generic_bitwise_and_

from .bitwise_and_scalar_ import bitwise_and_scalar_
from .bitwise_and_tensor_ import bitwise_and_tensor_

logger = logging.getLogger(__name__)


def __iand___tensor(self, other):
    logger.debug("GEMS_ASCEND __IAND___TENSOR")
    if (
        isinstance(self, torch.Tensor)
        and isinstance(other, torch.Tensor)
        and self.dtype == other.dtype
        and self.shape == other.shape
        and self.is_contiguous()
        and other.is_contiguous()
    ):
        return bitwise_and_tensor_(self, other)
    return _generic_bitwise_and_(self, other)

def __iand___scalar(self, other):
    logger.debug("GEMS_ASCEND __IAND___SCALAR")
    return bitwise_and_scalar_(self, other)
