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

from flag_gems.ops.linear import linear as _base_linear

logger = logging.getLogger(__name__)


def linear(input, weight, bias=None):
    """Delegate BI-V150 linear calls to the unified `flag_gems.ops.linear` dispatcher."""
    logger.debug("GEMS_ILUVATAR LINEAR")
    return _base_linear(input, weight, bias)


__all__ = ["linear"]
