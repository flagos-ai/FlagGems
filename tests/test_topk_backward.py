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

TOPK_BACKWARD_SHAPES = [(8, 32), (4, 3, 17), (64, 256)]
TOPK_KS = [1, 3, 8]


@pytest.mark.topk_backward
@pytest.mark.parametrize("shape", TOPK_BACKWARD_SHAPES)
@pytest.mark.parametrize("k", TOPK_KS)
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_topk_backward(shape, k, largest, dtype):
    if k > shape[-1]:
        pytest.skip("k must not exceed the reduced dimension")
    dim = -1
    # Random ties across implementations: the topk forward is free to pick
    # any index among equal values, and the backward scatters by whichever
    # positions the forward picked. Give every element in a row a distinct
    # value so the reference and the FlagGems forward agree on the selected
    # positions (tie-breaking is implementation-defined).
    x = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    # argsort of a random row is a permutation of unique ranks -> distinct
    x = x.argsort(dim=-1).to(dtype)
    ref_x = utils.to_reference(x, True)

    topk = torch.topk if flag_gems.vendor_name == "ascend" else flag_gems.topk
    values, indices = topk(x, k, dim=dim, largest=largest, sorted=True)

    out_grad = torch.randn_like(values)
    ref_out_grad = utils.to_reference(out_grad, True)

    # autograd reference through the native topk (keepdim=False semantics,
    # which is what both the native and the FlagGems forward produce)
    ref_x_grad = ref_x.detach().clone().requires_grad_(True)
    ref_v, _ = torch.topk(ref_x_grad, k, dim=dim, largest=largest, sorted=True)
    (ref_dx,) = torch.autograd.grad(ref_v, ref_x_grad, ref_out_grad)

    # public primitive on the flattened (keepdim=False) outputs
    size = list(shape)
    res_direct = flag_gems.topk_backward(
        out_grad, indices, size, dim=dim, largest=largest, sorted=True
    )
    utils.gems_assert_close(res_direct, ref_dx, dtype)
