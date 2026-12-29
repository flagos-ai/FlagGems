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

"""Ascend TLE implementation of row_indices_copy_out."""

import logging

import torch

from .row_indices_copy import _row_indices_copy_impl

logger = logging.getLogger(__name__)


def row_indices_copy_out(self: torch.Tensor, out: torch.Tensor = None) -> torch.Tensor:
    """Copy the row_indices buffer of a CSC/BSC sparse tensor into ``out``."""
    logger.debug("GEMS_ASCEND ROW_INDICES_COPY_OUT")
    return _row_indices_copy_impl(self, out=out)
