# Copyright 2026, The FlagOS Contributors.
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
from tests import accuracy_utils as utils

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"


@pytest.mark.ger
def test_ger_empty_forward_out():
    inp = torch.empty(0, dtype=torch.float16, device=flag_gems.device)
    vec2 = torch.ones(7, dtype=torch.float32, device=flag_gems.device)
    result = flag_gems.ger(inp, vec2)
    assert result.shape == (0, 7)
    assert result.dtype == torch.float32
    assert result.device == inp.device
    out = torch.empty_like(result)
    assert flag_gems.ger(inp, vec2, out=out) is out


if IS_KUNLUNXIN:

    # _KunlunxinGer.backward must return zeros for an empty reduction.
    @pytest.mark.ger
    @pytest.mark.parametrize("shape_pair", [(0, 1024), (64, 0), (0, 0)])
    def test_ger_empty_backward(shape_pair):
        m, n = shape_pair
        inp = torch.ones(m, device=flag_gems.device, requires_grad=True)
        vec2 = torch.ones(n, device=flag_gems.device, requires_grad=True)
        out = flag_gems.ger(inp, vec2)
        assert out.shape == shape_pair
        assert out.device == inp.device
        # The nonempty input must receive a zero gradient.
        da, db = torch.autograd.grad(
            out, (inp, vec2), grad_outputs=torch.empty_like(out)
        )
        utils.gems_assert_equal(da, torch.zeros_like(utils.to_reference(inp)))
        utils.gems_assert_equal(db, torch.zeros_like(utils.to_reference(vec2)))
