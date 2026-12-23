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
    RADIX_DUAL_INPLACE,
    SORT_KEY_MUSA,
    SortImplOptions,
    sort_stable_impl,
)
from flag_gems.utils.sort_utils import SortTuning

from .argsort import _argsort_merge_entry as _mthreads_argsort_merge_entry

logger = logging.getLogger(__name__)

MTHREADS_SORT_TUNING = SortTuning(
    fp32_merge_min_n=1024,
    row_warps_256=4,
    row_warps_512=8,
    radix16_block=512,
    radix16_large_n=131072,
    radix16_large_block=1024,
    radix16_warps=4,
    radix16_scatter_warps=8,
    radix16_passes=2,
    radix32_block=1024,
    radix32_warps=4,
    radix32_scatter_warps=8,
    radix32_passes=4,
    radix32_min_n=65536,
    radix32_max_rows=63,
)
MTHREADS_SORT_OPTIONS = SortImplOptions(
    log_name="MTHREADS",
    key_mode=SORT_KEY_MUSA,
    bitonic_64=False,
    radix16_strategy=RADIX_DUAL_INPLACE,
    radix32_strategy=RADIX_DUAL_INPLACE,
    enable_f32_merge=True,
)


def _sort_impl(inp, dim=-1, descending=False, stable=False):
    return sort_stable_impl(
        inp,
        stable=stable,
        dim=dim,
        descending=descending,
        tuning=MTHREADS_SORT_TUNING,
        options=MTHREADS_SORT_OPTIONS,
        f32_merge_argsort_entry=_mthreads_argsort_merge_entry,
    )


def sort(inp, dim=-1, descending=False):
    logger.debug("GEMS_MTHREADS SORT")
    return index_autograd(
        "sort", _sort_impl, [inp], {"dim": dim, "descending": descending}
    )


def sort_stable(inp, *, stable=True, dim=-1, descending=False):
    logger.debug("GEMS_MTHREADS SORT_STABLE")
    return index_autograd(
        "sort",
        _sort_impl,
        [inp],
        {"stable": stable, "dim": dim, "descending": descending},
    )
