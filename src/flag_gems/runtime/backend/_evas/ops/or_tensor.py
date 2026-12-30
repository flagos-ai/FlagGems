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

"""EVAS bitwise OR override delegating to the pointwise_dynamic kernels."""

import logging

import torch

from flag_gems.ops.bitwise_or import (
    bitwise_or_scalar,
    bitwise_or_scalar_tensor,
    bitwise_or_tensor,
)

logger = logging.getLogger(__name__)


def or_tensor(self, other):
    logger.debug("GEMS_EVAS OR_TENSOR")
    if torch.is_tensor(self):
        if torch.is_tensor(other):
            return bitwise_or_tensor(self, other)
        return bitwise_or_scalar(self, other)
    if torch.is_tensor(other):
        return bitwise_or_scalar_tensor(self, other)
    raise TypeError("bitwise_or: at least one operand must be a Tensor")
