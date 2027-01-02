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


@pytest.mark.tanh
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_tanh():
    bench = base.UnaryPointwiseBenchmark(
        op_name="tanh", torch_op=torch.tanh, dtypes=consts.FLOAT_DTYPES
    )
    bench.run()


@pytest.mark.tanh_
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_tanh_inplace():
    bench = base.UnaryPointwiseBenchmark(
        op_name="tanh_",
        torch_op=torch.tanh_,
        dtypes=consts.FLOAT_DTYPES,
        is_inplace=True,
    )
    bench.run()


def tanh_backward_input_fn(shape, dtype, device):
    yield torch.randn(shape, dtype=dtype, device=device), torch.randn(
        shape, dtype=dtype, device=device
    )


@pytest.mark.tanh_backward
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_tanh_backward():
    bench = base.GenericBenchmark(
        input_fn=tanh_backward_input_fn,
        op_name="tanh_backward",
        torch_op=lambda grad_output, output: torch.ops.aten.tanh_backward(
            grad_output, output
        ),
        gems_op=flag_gems.tanh_backward,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


@pytest.mark.tanh_backward
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_tanh_autograd_backward():
    bench = base.UnaryPointwiseBenchmark(
        op_name="tanh_backward",
        torch_op=torch.tanh,
        gems_op=flag_gems.tanh,
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    bench.run()
