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

import flag_gems

logger = logging.getLogger(__name__)


def _softmax(self, dim, half_to_float=False):
    logger.debug("GEMS _SOFTMAX")
    if self.ndim == 0 and dim in (0, -1):
        return flag_gems.softmax(self.view(1), 0, half_to_float).view(())
    if half_to_float and self.numel() == 0:
        out = torch.empty_like(self, dtype=torch.float32)
        return flag_gems.softmax_out(self, dim, half_to_float, out=out)
    # Ascend launches one program per row for the last axis.
    max_rows = 65535
    if (
        self.device.type == "npu"
        and dim in (-1, self.ndim - 1)
        and self.numel() > max_rows * self.size(-1)
    ):
        rows = self.reshape(-1, self.size(-1))
        dtype = torch.float32 if half_to_float else self.dtype
        out = torch.empty(rows.shape, device=self.device, dtype=dtype)
        for start in range(0, rows.size(0), max_rows):
            span = slice(start, start + max_rows)
            flag_gems.softmax_out(rows[span], -1, half_to_float, out=out[span])
        return out.view(self.shape)
    return flag_gems.softmax(self, dim, half_to_float)
