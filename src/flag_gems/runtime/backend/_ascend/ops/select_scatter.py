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

from flag_gems.utils.shape_utils import has_internal_overlapping

logger = logging.getLogger(__name__)


def select_scatter(inp, src, dim, index):
    logger.debug("GEMS_ASCEND SELECT_SCATTER")
    import importlib

    generic = importlib.import_module("flag_gems.ops.select_scatter")
    return generic.select_scatter(inp, src, dim, index)
