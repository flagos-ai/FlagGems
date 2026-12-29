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
from . import unary_gradient as cases


@pytest.mark.special_expit
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_expit(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp, True)

    ref_out = torch.special.expit(ref_inp)
    res_out = flag_gems.special_expit(res_inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


def _gradient_from_output(grad, out):
    # The gradient ATen computes from this very output, in float32.
    return torch.ops.aten.sigmoid_backward(grad.float(), out.float()).to(out.dtype)


@pytest.mark.special_expit
@pytest.mark.parametrize("shape", cases.GRADIENT_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_expit_input_gradient(shape, dtype):
    cases.input_gradient(
        flag_gems.special_expit,
        torch.special.expit,
        "special_expit",
        dtype,
        shape,
        backward=_gradient_from_output,
    )


@pytest.mark.special_expit
def test_special_expit_cpu_input_gradient():
    # The registration is for this backend: on the CPU the node of ATen stays.
    cases.cpu_input_gradient(torch.special.expit, "special_expit")


@pytest.mark.special_expit
@cases.generic_entry_point(flag_gems.special_expit, "special_expit")
def test_special_expit_keyword_argument():
    # The entry point takes the tensor under the keyword of its kernel.
    cases.keyword_argument(flag_gems.special_expit, torch.special.expit, "A")
