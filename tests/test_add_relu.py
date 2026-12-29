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

_SKIP_ALPHA_UNSUPPORTED_VENDOR = pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="Enflame _add_relu override does not yet accept alpha",
)


@pytest.mark.add_relu
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_add_relu(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    # _add_relu computes relu(a + b) = max(0, a + b)
    # Since torch._add_relu is not available on CUDA, use relu(add(...)) as reference
    ref_out = torch.relu(ref_inp1 + ref_inp2)
    inputs = (inp1, inp2)
    before = [
        (x.device, x.dtype, tuple(x.shape), x.stride(), x.data_ptr()) for x in inputs
    ]
    saved = [x.clone() for x in inputs]
    res_out = flag_gems._add_relu(inp1, inp2)
    assert isinstance(res_out, torch.Tensor)
    assert res_out.device == before[0][0]
    assert res_out.dtype == before[0][1]
    assert tuple(res_out.shape) == before[0][2]
    if res_out.numel():
        assert res_out.data_ptr() not in {before[0][4], before[1][4]}
    for value, original, abi in zip(inputs, saved, before):
        assert (value.device, value.dtype, tuple(value.shape)) == abi[:3]
        assert value.stride() == abi[3]
        assert value.data_ptr() == abi[4]
        utils.gems_assert_equal(
            value.detach().cpu().reshape(-1).view(torch.uint8),
            original.detach().cpu().reshape(-1).view(torch.uint8),
        )

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.add_relu
@_SKIP_ALPHA_UNSUPPORTED_VENDOR
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("alpha", [0.5, 1, 2] + utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_add_relu_alpha(shape, alpha, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.relu(ref_inp1 + alpha * ref_inp2)
    res_out = flag_gems._add_relu(inp1, inp2, alpha=alpha)

    utils.gems_assert_close(res_out, ref_out, dtype)
