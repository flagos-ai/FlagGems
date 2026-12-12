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

import torch

from flag_gems.runtime.backend.device_finder import get_torch_fl_ascend_device

CORE_NUM = 40

try:
    import triton.runtime.driver as driver

    torch_device_fn = get_torch_fl_ascend_device() or torch.npu
    CORE_NUM = driver.active.utils.get_device_properties(
        torch_device_fn.current_device()
    )["num_vectorcore"]
except (ImportError, AttributeError, RuntimeError, KeyError):
    CORE_NUM = 40

__all__ = [
    "CORE_NUM",
]
