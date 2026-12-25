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
    # Keep short draws distributed across SMs without increasing register pressure.
    logger.debug("GEMS_NVIDIA_HOPPER CAUCHY_")
    if self.numel() <= 65536:
        block = 128
    else:
        block = 512 if self.element_size() >= 4 else 1024
    return sample_cauchy_(self, median, sigma, generator, block, 4, "evict_first")


def cauchy_(self, median=0, sigma=1, *, generator=None):
    return zero_autograd(
        self,
        lambda value: _cauchy_forward(value, median, sigma, generator=generator),
        inplace=True,
    )
