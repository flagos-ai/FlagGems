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

from flag_gems.ops.sort import index_autograd
from flag_gems.utils.sort_impl import (
    RADIX_DUAL_SPLIT,
    SortImplOptions,
    sort_stable_impl,
)
from flag_gems.utils.sort_utils import SortTuning

logger = logging.getLogger(__name__)

HYGON_SORT_TUNING = SortTuning(
    radix32_warps=2,
    radix32_scatter_warps=2,
    long_wide_block=1024,
    long_wide_warps=4,
    long_wide_merge_block=2048,
    row_warps_64=4,
    row_warps_256=2,
    row_warps_512=2,
    row_warps_1024=4,
)
HYGON_SORT_OPTIONS = SortImplOptions(
    log_name="HYGON",
    radix32_strategy=RADIX_DUAL_SPLIT,
    enable_long_wide=True,
    enable_row_packed=True,
    use_maxnreg=False,
)


def _sort_impl(inp, dim=-1, descending=False, stable=False):
    return sort_stable_impl(
        inp,
        stable=stable,
        dim=dim,
        descending=descending,
        tuning=HYGON_SORT_TUNING,
        options=HYGON_SORT_OPTIONS,
    )


def sort(inp, dim=-1, descending=False):
    logger.debug("GEMS_HYGON SORT")
    return index_autograd(
        "sort", _sort_impl, [inp], {"dim": dim, "descending": descending}
    )


def sort_stable(inp, *, stable=True, dim=-1, descending=False):
    logger.debug("GEMS_HYGON SORT_STABLE")
    return index_autograd(
        "sort",
        _sort_impl,
        [inp],
        {"stable": stable, "dim": dim, "descending": descending},
    )
