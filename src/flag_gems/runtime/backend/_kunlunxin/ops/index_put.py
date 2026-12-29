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

from .index_put_impl import _index_put_impl_, _index_put_vendor_forward

logger = logging.getLogger(__name__)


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
    return _index_put_impl_(inp, indices, values, accumulate)
