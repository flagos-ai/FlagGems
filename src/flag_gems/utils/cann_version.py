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

"""Soft CANN version probing for optional Ascend compiler workarounds."""

import importlib


def get_cann_version(*args, **kwargs):
    """Return the CANN version reported by torch_npu, or None when unavailable.

    ``torch_npu.npu.utils.get_cann_version`` is not importable in torch_npu-free
    runtimes that only provide a minimal ``torch_npu`` module. Callers treat a
    None result as an unknown version and stay on their conservative path.
    """
    for module_name in ("torch_npu.npu.utils", "torch_npu.utils"):
        try:
            module = importlib.import_module(module_name)
            probe = getattr(module, "get_cann_version", None)
            if probe is not None:
                return probe(*args, **kwargs)
        except Exception:
            continue
    return None
