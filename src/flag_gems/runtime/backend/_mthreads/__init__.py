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

vendor_info = VendorDescriptor(
    vendor_name="mthreads",
    device_name="musa",
    dispatch_key="PrivateUse1",
    device_query_cmd="mthreads-gmi",
    fp64_enabled=False,
    tle_enabled=True,
)

# The generic index_put kernel decodes every output coordinate with 64-bit
# integer divisions and is orders of magnitude slower than the native MUSA
# kernel on large strided writes (e.g. ``gpu[:, ids] = 0`` on a
# [18, 33, 16, 128, 128] tensor). Keep both the public in-place entry and its
# impl alias on the native path. Direct ``flag_gems.index_put_`` calls still
# use the FlagGems implementation.
CUSTOMIZED_UNUSED_OPS = (
    "_index_put_impl_",
    "index_put_",
)


__all__ = ["*"]
