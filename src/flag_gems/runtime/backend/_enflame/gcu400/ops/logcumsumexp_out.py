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

from ._logcumsumexp import _logcumsumexp_wrapper

logger = logging.getLogger(__name__)


def logcumsumexp_out(inp, dim=1, *, dtype=None, out):
    logger.debug("GEMS_ENFLAME_GCU400 LOGCUMSUMEXP_OUT")
    return _logcumsumexp_wrapper(inp, dim, dtype, out)
