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


@pytest.mark.cos
def test_cos():
    bench = base.UnaryPointwiseBenchmark(
        op_name="cos", torch_op=torch.cos, dtypes=consts.FLOAT_DTYPES
    )
    bench.run()


@pytest.mark.cos_
def test_cos_inplace():
    bench = base.UnaryPointwiseBenchmark(
        op_name="cos_", torch_op=torch.cos_, dtypes=consts.FLOAT_DTYPES, is_inplace=True
    )
    bench.run()


@pytest.mark.cos_backward
@pytest.mark.skipif(
    not getattr(flag_gems.cos, "attaches_autograd", False),
    reason="cos is a forward-only backend override here; ATen owns the backward",
)
def test_cos_backward():
    # ``is_backward=True`` times ``torch.autograd.grad(out, xs, dout)``, so the
    # reference (torch.cos's autograd) and the candidate (flag_gems.cos's
    # CosFunction) each run their own backward. The Triton backward kernel only
    # exists on the generic path, hence the skip for forward-only overrides.
    bench = base.UnaryPointwiseBenchmark(
        op_name="cos",
        torch_op=torch.cos,
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    bench.set_gems(flag_gems.cos)
    bench.run()
