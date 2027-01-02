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
from flag_gems.utils.sort_impl import SortImplOptions, sort_stable_impl
from flag_gems.utils.sort_utils import SortTuning

logger = logging.getLogger(__name__)

METAX_SORT_TUNING = SortTuning(
    merge_block_64=1024,
    dense_wide_merge_tile=2048,
    radix16_block=512,
    radix16_warps=2,
    radix16_scatter_warps=4,
    row_warps_many_narrow=1,
    row_warps_many_wide=1,
    row_warps_few_narrow=8,
)
METAX_SORT_OPTIONS = SortImplOptions(log_name="METAX")


def _sort_impl(inp, dim=-1, descending=False, stable=False):
    return sort_stable_impl(
        inp,
        stable=stable,
        dim=dim,
        descending=descending,
        tuning=METAX_SORT_TUNING,
        options=METAX_SORT_OPTIONS,
    )


def sort(inp, dim=-1, descending=False):
    logger.debug("GEMS_METAX SORT")
    return index_autograd(
        "sort", _sort_impl, [inp], {"dim": dim, "descending": descending}
    )


def sort_stable(inp, *, stable=True, dim=-1, descending=False):
    logger.debug("GEMS_METAX SORT_STABLE")
    return index_autograd(
        "sort",
        _sort_impl,
        [inp],
        {"stable": stable, "dim": dim, "descending": descending},
    )
