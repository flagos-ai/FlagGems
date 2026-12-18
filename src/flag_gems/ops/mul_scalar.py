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


def mul_scalar(self, other):
    """``aten::mul.Scalar(self, other)``.

    Thin wrapper around ``mul``. The tensor overload and this scalar overload
    share one kernel; the callee is read from ``flag_gems`` at call time so a
    vendor override of ``flag_gems.mul`` still applies.
    """
    logger.debug("GEMS MUL_SCALAR")
    return flag_gems.mul(self, other)
