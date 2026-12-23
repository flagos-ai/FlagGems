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

from flag_gems.utils.sort_impl import SortImplOptions, sort_stable_impl
from flag_gems.utils.sort_utils import SortTuning

logger = logging.getLogger(__name__)

HOPPER_SORT_TUNING = SortTuning()
HOPPER_SORT_OPTIONS = SortImplOptions(log_name="HOPPER")


def sort(inp, dim=-1, descending=False):
    logger.debug("GEMS_NVIDIA_HOPPER SORT")
    return sort_stable(inp, stable=False, dim=dim, descending=descending)


def sort_stable(inp, *, stable=True, dim=-1, descending=False):
    logger.debug("GEMS_NVIDIA_HOPPER SORT_STABLE")
    return sort_stable_impl(
        inp,
        stable=stable,
        dim=dim,
        descending=descending,
        tuning=HOPPER_SORT_TUNING,
        options=HOPPER_SORT_OPTIONS,
    )
