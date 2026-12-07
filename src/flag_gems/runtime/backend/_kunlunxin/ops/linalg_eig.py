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

"""Kunlunxin backend override for ``linalg_eig``.

The implementation lives in the generic ``flag_gems.ops.linalg_eig`` module:
the accuracy test calls ``flag_gems.ops.linalg_eig`` directly, so a
backend-local copy would not be exercised.  That module was rewritten to a
GM-resident flat tile with host-driven multi-kernel iteration because the
former register-tile kernel could not legalize on this backend
(``TritonXPULegalize`` / uni_sram).  This shim only re-exports it so the
backend override registry and ``flag_gems.linalg_eig`` stay consistent.
"""

from flag_gems.ops.linalg_eig import linalg_eig  # noqa: F401

__all__ = ["linalg_eig"]
