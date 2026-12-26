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

from . import accuracy_utils as utils

SPECIAL_VALUES = [float("-inf"), float("inf"), -300]


@pytest.mark.log_sigmoid
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_log_sigmoid(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if len(shape) == 1:
        special_inputs = torch.tensor(
            SPECIAL_VALUES, dtype=dtype, device=flag_gems.device
        )
        inp = torch.cat((inp, special_inputs))
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.nn.functional.logsigmoid(ref_inp)
    res_out = flag_gems.log_sigmoid(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.log_sigmoid
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_log_sigmoid_positive_tail(dtype):
    x = torch.tensor([12, 16, 17, 18, 20, 30], dtype=dtype, device=flag_gems.device)
    expected = torch.nn.functional.logsigmoid(x.cpu().double()).to(dtype)
    torch.testing.assert_close(
        flag_gems.log_sigmoid(x).cpu(), expected, atol=0, rtol=1e-5
    )
