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

"""Kunlunxin override for ``aten::linalg_solve_ex``.

The generic public operator reuses the same fused kernel as
``aten::_linalg_solve_ex``, which does not produce the packed L column
correctly on this backend, so it shares the same failure.  This wrapper solves
through the vendor ``_linalg_solve_ex`` composed from the tree-local LU kernels
and returns the public profile's ``(result, info)`` pair.
"""

import logging

import torch

from ._linalg_solve_ex import _linalg_solve_ex

logger = logging.getLogger(__name__)


def linalg_solve_ex(A, B, *, left=True, check_errors=False):
    logger.debug("GEMS_KUNLUNXIN LINALG_SOLVE_EX")
    if A.numel() == 0 or B.numel() == 0:
        batch_shape = A.shape[:-2]
        info = torch.zeros(batch_shape, dtype=torch.int32, device=A.device)
        return B.clone(), info
    result, _, _, info = _linalg_solve_ex(A, B, left=left, check_errors=check_errors)
    return result, info
