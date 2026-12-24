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
import torch

import flag_gems

from . import base, consts

# Vendor backends replace ``flag_gems.log_normal`` with a forward-only kernel,
# so the FlagGems autograd bridge (and therefore the candidate backward) only
# exists for the generic implementation.
_BACKWARD_BRIDGE = "runtime.backend" not in flag_gems.log_normal.__module__


@pytest.mark.log_normal_backward_
@pytest.mark.skipif(
    not _BACKWARD_BRIDGE,
    reason="this backend's log_normal has no generic autograd bridge (#11828)",
)
def test_log_normal_backward_():
    """Time the FlagGems autograd backward for ``log_normal``.

    ``gems_op`` is passed explicitly so the candidate column runs the
    FlagGems autograd.Function instead of the native ATen ``LogNormalBackward0``
    that the ``torch.ops.aten.log_normal`` baseline keeps.
    """
    bench = base.UnaryPointwiseBenchmark(
        op_name="log_normal_backward_",
        torch_op=torch.ops.aten.log_normal,
        gems_op=flag_gems.log_normal,
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    bench.run()
