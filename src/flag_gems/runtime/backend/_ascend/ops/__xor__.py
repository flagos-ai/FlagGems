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

"""__ixor__.Tensor for Ascend: route to the tuned in-place XOR kernel.

``__ixor__.Tensor`` is registered on the generic ``flag_gems.ops.__xor__.xor_``
pointwise kernel, which Ascend does not override and which is launch-bound on
the wide shapes (0.10-0.79x of ATen in the baseline).  ``__xor__.Tensor`` uses
the same ``xor_`` entry point.  This override keeps the generic path for
mixed-dtype, broadcast and non-contiguous inputs and dispatches the common
same-shape contiguous integer/bool case to the Ascend TLE ``bitwise_xor_tensor_``
kernel.
"""

import logging

import torch

from flag_gems.ops.__xor__ import xor_ as _generic_xor_

from .bitwise_xor_tensor_ import bitwise_xor_tensor_

logger = logging.getLogger(__name__)


def xor_(A, B):
    logger.debug("GEMS_ASCEND XOR_")
    if (
        isinstance(A, torch.Tensor)
        and isinstance(B, torch.Tensor)
        and A.dtype == B.dtype
        and A.shape == B.shape
        and A.is_contiguous()
        and B.is_contiguous()
    ):
        return bitwise_xor_tensor_(A, B)
    return _generic_xor_(A, B)
