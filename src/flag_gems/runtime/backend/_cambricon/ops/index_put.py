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

from flag_gems.ops.index_put import _index_put_impl_ as _common_impl
from flag_gems.ops.index_put import index_put as _common_put
from flag_gems.ops.index_put import index_put_ as _common_put_

logger = logging.getLogger(__name__)


def index_put(inp, indices, values, accumulate=False):
    logger.debug("GEMS_CAMBRICON INDEX_PUT")
    return _common_put(inp, indices, values, accumulate)


def index_put_(inp, indices, values, accumulate=False):
    logger.debug("GEMS_CAMBRICON INDEX_PUT_")
    return _common_put_(inp, indices, values, accumulate)


def _index_put_impl_(inp, indices, values, accumulate=False, unsafe=False):
    logger.debug("GEMS_CAMBRICON _INDEX_PUT_IMPL_")
    return _common_impl(inp, indices, values, accumulate, unsafe)
