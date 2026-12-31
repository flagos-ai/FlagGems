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

import pytest


@pytest.mark.le_backward_
@pytest.mark.skip(
    reason="le_backward_ checks non-differentiability and has no backward kernel. "
    "Use the le_ benchmark for in-place forward throughput."
)
def test_le_backward_():
    """Keep the accuracy-only contract visible in the weekly report."""
