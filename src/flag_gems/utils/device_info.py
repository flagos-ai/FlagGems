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

import warnings
from functools import lru_cache

from flag_gems.runtime import torch_device_fn


@lru_cache(maxsize=1)
def get_device_capability() -> tuple[int, int]:
    device_id = torch_device_fn.current_device()
    try:
        result = torch_device_fn.get_device_capability(device_id)
        if result is None:
            warnings.warn(
                f"[device_info] torch_device_fn.get_device_capability returned None "
                f"for device_id={device_id}, fallback to (0, 0)."
            )
            return (0, 0)
        return result
    except Exception:
        warnings.warn(
            f"[device_info] Failed to get device capability for device_id={device_id} "
            f"using torch_device_fn, fallback to (0, 0)."
        )
        return (0, 0)
