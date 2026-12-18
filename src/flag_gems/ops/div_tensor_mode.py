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

import flag_gems

logger = logging.getLogger(__name__)


def div_tensor_mode(self, other, *, rounding_mode=None):
    """``aten::div.Tensor_mode(self, other, *, rounding_mode)``.

    Thin wrapper around ``div_mode``. ``rounding_mode`` selects true division
    (``None``), truncation, or floor division.
    """
    logger.debug("GEMS DIV_TENSOR_MODE")
    return flag_gems.div_mode(self, other, rounding_mode)
