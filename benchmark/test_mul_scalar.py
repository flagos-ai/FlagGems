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


def _mul_scalar_input_fn(shape, dtype, device):
    yield torch.randn(shape, dtype=dtype, device=device), 0.5


@pytest.mark.mul_scalar
def test_mul_scalar():
    bench = base.GenericBenchmark(
        op_name="mul_scalar",
        torch_op=torch.ops.aten.mul.Scalar,
        input_fn=_mul_scalar_input_fn,
        dtypes=consts.FLOAT_DTYPES,
        gems_op=flag_gems.mul_scalar,
    )
    bench.run()
