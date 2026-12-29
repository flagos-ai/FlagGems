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

from flag_gems.ops.cauchy import sample_cauchy_, zero_autograd

logger = logging.getLogger(__name__)


def _cauchy_forward(self, median=0, sigma=1, *, generator=None):
    if self.numel() <= 4096:
        block, num_warps = 256, 8
    else:
        block, num_warps = 1024, 4
    return sample_cauchy_(self, median, sigma, generator, block, num_warps)


def cauchy_(self, median=0, sigma=1, *, generator=None):
    logger.debug("GEMS_THEAD CAUCHY_")
    return zero_autograd(
        self,
        lambda value: _cauchy_forward(value, median, sigma, generator=generator),
        inplace=True,
    )
