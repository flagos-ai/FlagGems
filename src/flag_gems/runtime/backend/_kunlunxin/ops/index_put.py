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

from flag_gems.ops.index_put import (
    VendorIndexPutImplBackwardFunction,
    _index_put_needs_autograd,
)
from flag_gems.ops.index_put import index_put as _common_index_put
from flag_gems.ops.index_put import index_put_ as _common_index_put_

from .index_put_impl import (
    _index_put_impl_,
    _ordered_nonleading_axis,
    _ordered_nonleading_rows,
)

logger = logging.getLogger(__name__)


def _index_put_vendor_forward(inp, indices, values, accumulate):
    # Keep the established vendor forward and ordered duplicate-row path.
    axis = _ordered_nonleading_axis(inp, indices, values, accumulate)
    if axis is not None:
        return _ordered_nonleading_rows(inp.clone(), indices, values, axis)
    if not indices or any(index is None for index in indices):
        return _common_index_put(inp, indices, values, accumulate)
    out = inp.clone()
    return _index_put_impl_(out, indices, values, accumulate)


def index_put(inp, indices, values, accumulate=False):
    logger.debug("GEMS_KUNLUNXIN INDEX_PUT")
    indices = list(indices)
    if _index_put_needs_autograd(inp, values):
        return VendorIndexPutImplBackwardFunction.apply(
            inp, indices, values, accumulate, _index_put_vendor_forward
        )
    return _index_put_vendor_forward(inp, indices, values, accumulate)


def index_put_(inp, indices, values, accumulate=False):
    logger.debug("GEMS_KUNLUNXIN INDEX_PUT_")
    indices = list(indices)
    axis = _ordered_nonleading_axis(inp, indices, values, accumulate)
    if axis is not None:
        return _ordered_nonleading_rows(inp, indices, values, axis)
    if not indices or any(index is None for index in indices):
        return _common_index_put_(inp, indices, values, accumulate)
    return _index_put_impl_(inp, indices, values, accumulate)
