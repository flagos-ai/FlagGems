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

"""EVAS arctanh override delegating to pointwise_dynamic atanh.

The generic ``arctanh.py`` kernel uses 65536/131072-element tiles, ``while``
grid-stride loops, and a pre-bound ``compiled.run`` path that bypasses EVAS
dual-die materialization and exceeds VISA 16-bit stride limits.
"""

import logging

from flag_gems.ops.atanh import atanh, atanh_func

logger = logging.getLogger(__name__)


def arctanh(x):
    logger.debug("GEMS_EVAS ARCTANH")
    return atanh(x)


def arctanh_out(x, out):
    logger.debug("GEMS_EVAS ARCTANH_OUT")
    return atanh_func(x, out0=out)


__all__ = ["arctanh", "arctanh_out"]
