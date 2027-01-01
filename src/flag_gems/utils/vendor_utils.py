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

"""Helpers for backend-specific tuning constants.

Operator modules frequently need a different tile size, program cap or launch
threshold per vendor (for example, Ascend's 192 KiB unified buffer limits the
tile of a kernel that holds several fp32 vectors live, while CUDA has no such
cap).  Keeping those numbers in one readable table at the top of an operator
keeps the kernel bodies free of vendor branching:

    BLOCK_MAX = vendor_value(131072, ascend=8192)

The lookup happens once at module import, matching the other module-level
``vendor_name`` constants, so it adds no per-call cost.
"""

from flag_gems.runtime import device


def vendor_value(default, **per_vendor):
    """Return ``per_vendor[vendor_name]`` if present, else ``default``.

    Vendor names are the strings exposed by
    :attr:`flag_gems.runtime.device.vendor_name` (``"ascend"``, ``"metax"``,
    ``"nvidia"``, ...).  Example::

        _BLOCK_MAX = vendor_value(131072, ascend=8192, metax=16384)
    """
    return per_vendor.get(device.vendor_name, default)
