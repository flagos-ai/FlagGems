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


class LogSigmoidForwardBackwardBenchmark(base.UnaryPointwiseBenchmark):
    """Time the autograd pass that reuses one log_sigmoid_forward graph."""

    def __init__(self):
        super().__init__(
            op_name="log_sigmoid_forward_backward",
            torch_op=torch.nn.functional.logsigmoid,
            gems_op=flag_gems.log_sigmoid_forward,
            dtypes=consts.FLOAT_DTYPES,
            is_backward=True,
        )

    def _benchmark_callable(self, op, *args, **kwargs):
        # flag_gems.log_sigmoid_forward returns (output, buffer) while the
        # PyTorch reference returns a single tensor. Build the graph once and
        # time only torch.autograd.grad reusing it, matching the framework's
        # backward benchmark path.
        out = op(*args, **kwargs)
        if isinstance(out, tuple):
            out = out[0]
        grad_output = torch.randn_like(out)
        inputs = [arg for arg in args if torch.is_tensor(arg) and arg.requires_grad]

        def backward():
            return torch.autograd.grad(
                (out,), inputs, grad_outputs=(grad_output,), retain_graph=True
            )

        return backward, inputs


@pytest.mark.log_sigmoid_forward_backward
def test_log_sigmoid_forward_backward():
    LogSigmoidForwardBackwardBenchmark().run()
