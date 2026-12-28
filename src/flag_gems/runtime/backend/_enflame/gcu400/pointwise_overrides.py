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

"""Pointwise policies for operators shared with the common implementation."""

from flag_gems.runtime.backend.pointwise import PointwiseOverride

from .utils.pointwise_dynamic import PointwiseDynamicFunction

_BACKEND = PointwiseOverride(implementation=PointwiseDynamicFunction)

POINTWISE_OVERRIDES = {
    "ops.lerp.lerp_scalar_kernel_head": _BACKEND,
    "ops.lerp.lerp_scalar_kernel_tail": _BACKEND,
    "ops.lerp.lerp_tensor_kernel": _BACKEND,
}
