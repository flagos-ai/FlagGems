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


@pytest.mark.glu
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_glu(shape, dtype):
    # if flag_gems.vendor_name == "tsingmicro":
    #     res_inp = torch.randn(shape, dtype=dtype, device="cpu")
    # else:
    #     res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp, True)

    for dim in range(len(shape)):
        if shape[dim] % 2 != 0:
            continue

        ref_out = torch.nn.functional.glu(ref_inp, dim=dim)
        res_out = flag_gems.glu(res_inp, dim=dim)
        utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.glu_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_glu_backward(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp, True)

    for dim in range(len(shape)):
        if shape[dim] == 0 or shape[dim] % 2 != 0:
            continue
        out_shape = list(shape)
        out_shape[dim] //= 2
        res_out = torch.randn(out_shape, dtype=dtype, device=flag_gems.device)
        ref_out = utils.to_reference(res_out, True)

        ref_in_grad = torch.ops.aten.glu_backward(ref_out, ref_inp, dim=dim)
        res_in_grad = flag_gems.glu_backward(res_out, res_inp, dim=dim)

        utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.glu
@pytest.mark.parametrize("shape", [(16, 16384), (64, 32768)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_glu_large_last_dim(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp, True)

    ref_out = torch.nn.functional.glu(ref_inp, dim=-1)
    res_out = flag_gems.glu(res_inp, dim=-1)
    utils.gems_assert_close(res_out, ref_out, dtype)
