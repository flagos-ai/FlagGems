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

"""__iand___scalar for Ascend: keep the Ascend bitwise_and_scalar_ kernel.

The generic ``__iand__`` module imports ``bitwise_and_scalar_`` from
``flag_gems.ops.bitwise_and`` at import time, so on Ascend the scalar branch of
``__iand__.Scalar`` binds the *generic* pointwise function before the backend
override is installed.  The Ascend ``bitwise_and_scalar_`` kernel was recently
reworked to operate on packed 32-bit words (bool tensors used to be handled
byte-wise), so the wrapper is routed to the live backend function here.
"""

import logging

from .bitwise_and_scalar_ import bitwise_and_scalar_

logger = logging.getLogger(__name__)


def __iand___scalar(self, other):
    logger.debug("GEMS_ASCEND __IAND___SCALAR")
    return bitwise_and_scalar_(self, other)
