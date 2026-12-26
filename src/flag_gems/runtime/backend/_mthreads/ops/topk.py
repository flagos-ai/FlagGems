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

import torch

from flag_gems.ops.topk import _select_rows

logger = logging.getLogger(__name__)

_devices = frozenset(
    i
    for i in range(torch.musa.device_count())
    if torch.musa.get_device_capability(i) == (3, 1)
)


def topk(x, k, dim=-1, largest=True, sorted=True):
    if not torch.compiler.is_compiling():
        logger.debug("GEMS_MTHREADS TOPK")
    if (
        x.dtype in (torch.float32, torch.bfloat16)
        and x.ndim
        and -x.ndim <= dim < x.ndim
        and x.device.index in _devices
    ):
        width = x.shape[dim]
        if (
            0 < k <= min(width, 4096)
            and width <= 1000000
            and 0 < x.numel() // width <= 65535
        ):
            return _select_rows(x, k, dim, largest, sorted)
    from flag_gems.ops.topk import topk as portable_topk

    return portable_topk(x, k, dim, largest, sorted)
