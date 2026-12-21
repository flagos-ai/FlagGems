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


@pytest.mark.neg
def test_neg():
    bench = base.UnaryPointwiseBenchmark(
        op_name="neg", torch_op=torch.neg, dtypes=consts.FLOAT_DTYPES
    )
    bench.run()


@pytest.mark.skip_native(
    vendors=["enflame"],
    reason=(
        "Neither aten::neg nor aten::allclose is implemented for complex64 on "
        "this device, both abort the process, so there is no native baseline"
    ),
)
@pytest.mark.neg
@pytest.mark.skipif(
    not flag_gems.runtime.device.support_complex,
    reason="Complex tensors are not supported on this backend",
)
def test_neg_complex():
    bench = base.UnaryPointwiseBenchmark(
        op_name="neg_complex",
        torch_op=torch.neg,
        dtypes=consts.COMPLEX_DTYPES,
    )
    bench.run()


@pytest.mark.neg_
def test_neg_inplace():
    bench = base.UnaryPointwiseBenchmark(
        op_name="neg_", torch_op=torch.neg_, dtypes=consts.FLOAT_DTYPES, is_inplace=True
    )
    bench.run()
