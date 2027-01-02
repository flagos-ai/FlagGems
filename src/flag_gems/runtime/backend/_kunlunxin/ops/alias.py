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

from flag_gems.ops.alias import alias_backward as _generic_alias_backward

from ..utils.tle_copy import tle_copy

logger = logging.getLogger(__name__)


def alias_backward(grad_output):
    logger.debug("GEMS_KUNLUNXIN ALIAS_BACKWARD")
    if grad_output.numel() == 0:
        return torch.empty(
            grad_output.shape, dtype=grad_output.dtype, device=grad_output.device
        )
    out = torch.empty(
        grad_output.shape, dtype=grad_output.dtype, device=grad_output.device
    )
    if tle_copy(grad_output, out):
        return out
    return _generic_alias_backward(grad_output)
