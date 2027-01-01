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


@pytest.mark.add_rms_norm
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_add_rms_norm(shape, dtype):
    N = shape[1]
    layer_shape = [
        N,
    ]
    inp1 = torch.randn(shape[:2], dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape[:2], dtype=dtype, device=flag_gems.device)
    weight = torch.randn(layer_shape, dtype=dtype, device=flag_gems.device)
    eps = 1e-5

    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)
    ref_weight = utils.to_reference(weight, True)

    def _torch_add_rms_norm(x1, x2, weight, eps):
        x = x1 + x2
        variance = x.pow(2).mean(-1, keepdim=True)
        hidden_states = x * torch.rsqrt(variance + eps)
        return weight * hidden_states

    ref_out = _torch_add_rms_norm(ref_inp1, ref_inp2, weight=ref_weight, eps=eps)

    res_out = flag_gems.add_rms_norm(
        inp1, inp2, list(layer_shape), weight=weight, eps=eps
    )

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.add_rms_norm
@pytest.mark.parametrize("width", [257, 4097])
@pytest.mark.parametrize("nonzero_residual", [False, True])
def test_add_rms_norm_large_finite(width, nonzero_residual):
    device = flag_gems.device
    x = torch.randn(5, width, device=device, dtype=torch.float32).clamp_(-2, 2)
    x[0] *= 1e20
    x[1] *= 1e38
    x[2].zero_()
    x[3, 0] = torch.inf
    x[4, 0] = torch.nan
    residual = torch.zeros_like(x)
    if nonzero_residual:
        residual[:2] = -0.25 * x[:2]
    weight = torch.linspace(0.5, 1.5, width, device=device)
    eps = 0.5
    summed = x.cpu() + residual.cpu()
    z = summed.double()
    ref = (
        z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps) * weight.cpu().double()
    )

    out = flag_gems.add_rms_norm(x, residual, (width,), weight, eps)
    torch.testing.assert_close(
        out.cpu().double(), ref, rtol=2e-6, atol=2e-6, equal_nan=True
    )
