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

from . import base


def _input_fn(shape, dtype, device):
    inp = torch.rand(shape, dtype=dtype, device=device) * 10
    yield inp, {"bins": 100, "min": 0, "max": 10}


@pytest.mark.histc
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_histc():
    bench = base.GenericBenchmark2DOnly(
        input_fn=_input_fn,
        op_name="histc",
        torch_op=torch.histc,
        dtypes=[torch.float32],
    )
    bench.run()


class _HistcReference(torch.autograd.Function):
    """Native histogram with the zero-gradient convention used by FlagGems."""

    @staticmethod
    def forward(ctx, inp, bins, min, max):
        ctx.save_for_backward(inp)
        return torch.histc(inp, bins=bins, min=min, max=max)

    @staticmethod
    def backward(ctx, grad_output):
        (inp,) = ctx.saved_tensors
        return torch.zeros_like(inp), None, None, None


def _histc_reference(inp, bins=100, min=0, max=0):
    return _HistcReference.apply(inp, bins, min, max)


@pytest.mark.histc_backward
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_histc_backward():
    bench = base.GenericBenchmark2DOnly(
        input_fn=_input_fn,
        op_name="histc_backward",
        torch_op=_histc_reference,
        gems_op=flag_gems.histc,
        dtypes=[torch.float32],
        is_backward=True,
    )
    bench.run()
