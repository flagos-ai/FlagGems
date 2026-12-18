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


def _softmax(self, dim, half_to_float=False):
    """``aten::_softmax(self, dim, half_to_float)``.

    Thin wrapper around ``softmax``. The public ``aten::softmax`` takes an
    optional ``dtype``; this internal entry takes ``half_to_float`` instead.
    FlagGems' ``softmax`` already implements that contract, so the two ATen
    entries share one kernel.

    The callee is read from the ``flag_gems`` module at call time. A vendor
    override replaces ``flag_gems.softmax``; importing
    ``flag_gems.ops.softmax.softmax`` would pin the generic kernel and drop
    that override (same reason the enflame ``ior_tensor`` wrapper uses a
    relative import of its own ``bitwise_or_tensor_``).
    """
    logger.debug("GEMS _SOFTMAX")
    return flag_gems.softmax(self, dim, half_to_float)
