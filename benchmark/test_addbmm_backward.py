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

from . import base, consts


class AddbmmBackwardBenchmark(base.BlasBenchmark):
    def set_more_shapes(self):
        # Avoid the multi-GB forward BLAS shapes when retaining the backward graph.
        return [(2, 1, 64, 199), (2, 32, 64, 129), (2, 129, 131, 33)]


def _backward_input_fn(b, m, n, k, dtype, device, b_column_major):
    bias = torch.randn((m, n), dtype=dtype, device=device, requires_grad=True)
    batch1 = torch.randn((b, m, k), dtype=dtype, device=device, requires_grad=True)
    shape = (b, n, k) if b_column_major else (b, k, n)
    batch2 = torch.randn(shape, dtype=dtype, device=device)
    if b_column_major:
        batch2 = batch2.transpose(1, 2)
    # Preserve column-major strides and include scaling in both backward calls.
    yield bias, batch1, batch2.requires_grad_(), {"beta": 0.75, "alpha": -0.5}


@pytest.mark.addbmm_backward
def test_addbmm_backward():
    bench = AddbmmBackwardBenchmark(
        op_name="addbmm",
        input_fn=_backward_input_fn,
        torch_op=torch.addbmm,
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    # Autograd fallthrough routes the registered torch.addbmm call through the
    # fused AddbmmFunction backward used by applications.
    bench.run()
