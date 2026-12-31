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

from flag_gems.ops.nan_to_num import _nan_to_num_payloads, nan_to_num_func

logger = logging.getLogger(__name__)


def _nan_to_num_args(A, nan, posinf, neginf):
    if A.dtype.is_floating_point:
        if posinf is None:
            posinf = torch.finfo(A.dtype).max
        if neginf is None:
            neginf = torch.finfo(A.dtype).min
    if nan is None:
        nan = 0.0
    return nan, posinf, neginf


def nan_to_num_(A, nan=None, posinf=None, neginf=None):
    logger.debug("GEMS NAN_TO_NUM_")
    if not A.dtype.is_floating_point and not A.dtype.is_complex:
        # Integer/bool tensors have no NaN or inf, so the op is the identity.
        # Routing them through the kernel would promote the int64 payload to
        # the float fill scalars and silently truncate values above 2**24
        # (2**40+123 came back as 2**40).
        return A
    nan, posinf, neginf = _nan_to_num_args(A, nan, posinf, neginf)
    nan, posinf, neginf, is_bits = _nan_to_num_payloads(A, nan, posinf, neginf)
    return nan_to_num_func(A, nan, posinf, neginf, is_bits, out0=A)
