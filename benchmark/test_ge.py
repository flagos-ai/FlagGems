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

from . import base, consts, utils


@pytest.mark.ge
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_ge():
    bench = base.BinaryPointwiseBenchmark(
        op_name="ge",
        torch_op=torch.ge,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


def ge_scalar_input_fn(shape, dtype, device):
    inp = utils.generate_tensor_input(shape, dtype, device)
    yield inp, 0


@pytest.mark.ge_scalar
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_ge_scalar():
    bench = base.GenericBenchmark(
        op_name="ge_scalar",
        input_fn=ge_scalar_input_fn,
        torch_op=torch.ge,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


@pytest.mark.ge_backward
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_ge_backward():
    # The comparison output is a bool tensor; cast it to float so the harness
    # can build a floating-point upstream gradient for the timed autograd call.
    bench = base.BinaryPointwiseBenchmark(
        op_name="ge_backward",
        torch_op=lambda x, y: torch.ge(x, y).to(torch.float32),
        gems_op=lambda x, y: flag_gems.ge(x, y).to(torch.float32),
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    bench.run()
