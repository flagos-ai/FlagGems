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

from .nan_to_num import _try_flat, nan_to_num_func

logger = logging.getLogger(__name__)


def nan_to_num_(A, nan=None, posinf=None, neginf=None):
    logger.debug("GEMS_ENFLAME_GCU400 NAN_TO_NUM_")
    if not A.dtype.is_floating_point and not A.dtype.is_complex:
        # aten nan_to_num_ is the identity on integer/bool tensors, which cannot represent NaN or Inf.
        return A
    if A.dtype.is_complex:
        # Complex is not an integer dtype: aten replaces nonfinite real and
        # imaginary components independently, so run the real-dtype path over
        # the interleaved view instead of returning early. torch.finfo would
        # also reject the complex dtype in the branches below.
        nan_to_num_(torch.view_as_real(A), nan=nan, posinf=posinf, neginf=neginf)
        return A
    if posinf is None:
        posinf = torch.finfo(A.dtype).max
    if neginf is None:
        neginf = torch.finfo(A.dtype).min
    if nan is None:
        nan = 0.0
    result = _try_flat(A, nan, posinf, neginf, out=A)
    if result is not None:
        return result
    nan_to_num_func(A, nan, posinf, neginf, out0=A)
    return A
