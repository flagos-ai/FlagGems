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

from flag_gems.ops.digamma_backward import DigammaFunction  # noqa: flag_gems_dispatch

from . import base, consts


@pytest.mark.digamma_backward
def test_digamma_backward():
    # ``aten::digamma`` keeps its own ``DigammaBackward0`` node (polygamma), so
    # drive the gradient through the FlagGems autograd bridge explicitly --
    # otherwise this would time a different operator, not this kernel.
    bench = base.UnaryPointwiseBenchmark(
        op_name="digamma_backward",
        torch_op=torch.digamma,
        gems_op=DigammaFunction.apply,
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    bench.run()
