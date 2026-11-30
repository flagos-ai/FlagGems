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
from tests import accuracy_utils as utils

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="requires the Kunlunxin nnpack_spatial_convolution implementation",
)


@pytest.mark.nnpack_spatial_convolution
def test_nnpack_spatial_convolution_backward_bias_only():
    options = dict(device="cpu", dtype=torch.float32, low=-1, high=1)
    inp = torch.testing.make_tensor((2, 3, 19, 7), **options)
    weight = torch.testing.make_tensor((6, 3, 3, 3), **options)
    bias = torch.testing.make_tensor((6,), requires_grad=True, **options)
    assert not inp.requires_grad and not weight.requires_grad

    out = flag_gems.nnpack_spatial_convolution(inp, weight, bias, [1, 1], [1, 1])
    assert out.grad_fn is not None
    upstream = torch.randn_like(out)
    (db,) = torch.autograd.grad(out, bias, upstream)
    utils.gems_assert_close(db, upstream.sum(dim=(0, 2, 3)), torch.float32, atol=1e-3)


@pytest.mark.nnpack_spatial_convolution
@pytest.mark.parametrize("oc,h,w", [(4, 64, 64), (1, 33, 34)])
def test_nnpack_spatial_convolution_weight_grad_cancellation(oc, h, w):
    # For a 1x1 kernel and unit input, each weight gradient is the sum of
    # its output channel. Accumulate positives first to stress FP32 rounding.
    inp = torch.ones((1, 2, h, w), device="cpu", dtype=torch.float32)
    weight = torch.zeros(
        (oc, 2, 1, 1), device="cpu", dtype=torch.float32, requires_grad=True
    )
    out = flag_gems.nnpack_spatial_convolution(inp, weight, None, [0, 0], [1, 1])
    upstream = torch.ones_like(out)
    upstream.flatten(2)[:, :, h * w // 2 :] = -1.0 + 2**-16
    (dw,) = torch.autograd.grad(out, weight, upstream)
    expected = torch.full_like(weight, (h * w // 2) * 2**-16)
    utils.gems_assert_close(dw, expected, torch.float32, atol=1e-3)
