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

from flag_gems.ops.nan_to_num import nan_to_num_func

logger = logging.getLogger(__name__)


def _nan_to_num_args(A, nan, posinf, neginf):
    if A.dtype.is_floating_point:
        if posinf is None:
            posinf = torch.finfo(A.dtype).max
        if neginf is None:
            neginf = torch.finfo(A.dtype).min
    else:
        # Integer tensors have no NaN/inf representation, so the where never
        # selects these; they only need to be valid scalars for the kernel.
        info = torch.iinfo(A.dtype)
        if posinf is None:
            posinf = float(info.max)
        if neginf is None:
            neginf = float(info.min)
    if nan is None:
        nan = 0.0
    return nan, posinf, neginf


def nan_to_num_(A, nan=None, posinf=None, neginf=None):
    logger.debug("GEMS NAN_TO_NUM_")
    nan, posinf, neginf = _nan_to_num_args(A, nan, posinf, neginf)
    return nan_to_num_func(A, nan, posinf, neginf, out0=A)
