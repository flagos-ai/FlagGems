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

"""Kunlunxin specialization of ``aten::_cast_Float``.

Formal-backend wrapper around the frozen KernelGen candidate. All numerical
conversion is performed by the Triton kernels in ``cast_Float_candidate``;
this module only binds the public operator name for ``SpecOpRegistrar``.
"""

from . import cast_Float_candidate as _candidate


def cast_Float(self, non_blocking=False):
    return _candidate.run(self, non_blocking)
