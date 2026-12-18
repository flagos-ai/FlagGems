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


def div_tensor_mode_(self, other, *, rounding_mode=None):
    """``aten::div_.Tensor_mode(self, other, *, rounding_mode)``.

    In-place twin of ``div_tensor_mode``. The write goes through ``div_mode_``.
    """
    logger.debug("GEMS DIV_TENSOR_MODE_")
    return flag_gems.div_mode_(self, other, rounding_mode)
