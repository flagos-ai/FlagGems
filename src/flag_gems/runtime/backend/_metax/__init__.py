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

from backend_utils import VendorDescriptor

# Native FP8 scaling limits must not disable the generic scaled_mm candidate.
vendor_info = VendorDescriptor(
    vendor_name="metax", device_name="cuda", device_query_cmd="mx-smi"
)

# MACA reports the product name in gcnArchName on C588.
ARCH_MAP = {"MetaX C588": "xcore1089", "xcore1089": "xcore1089"}

CUSTOMIZED_UNUSED_OPS = ()

__all__ = ["vendor_info"]
