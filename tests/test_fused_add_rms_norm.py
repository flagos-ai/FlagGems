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
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES


@pytest.mark.fused_add_rms_norm
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_fused_add_rms_norm(shape, dtype):
    N = shape[1]
    layer_shape = [
        N,
    ]
    inp = torch.randn(shape[:2], dtype=dtype, device=flag_gems.device)
    residual = torch.randn(shape[:2], dtype=dtype, device=flag_gems.device)
    weight = torch.randn(layer_shape, dtype=dtype, device=flag_gems.device)
    eps = 1e-5

    ref_inp = utils.to_reference(inp, True)
    ref_residual = utils.to_reference(residual, True)
    ref_weight = utils.to_reference(weight, True)

    def _torch_fused_add_rms_norm(x, residual, weight, eps):
        x = x + residual
        variance = x.pow(2).mean(-1, keepdim=True)
        hidden_states = x * torch.rsqrt(variance + eps)
        return weight * hidden_states, x

    ref_out, ref_new_residual = _torch_fused_add_rms_norm(
        ref_inp,
        ref_residual,
        weight=ref_weight,
        eps=eps,
    )

    res_out, res_new_residual = flag_gems.fused_add_rms_norm(
        inp, residual, list(layer_shape), weight=weight, eps=eps
    )

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(res_new_residual, ref_new_residual, dtype)


@pytest.mark.fused_add_rms_norm
@pytest.mark.parametrize("width", [257, 4097])
@pytest.mark.parametrize("nonzero_residual", [False, True])
def test_fused_add_rms_norm_large_finite(width, nonzero_residual):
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

    out, new_residual = flag_gems.fused_add_rms_norm(x, residual, (width,), weight, eps)
    assert out.data_ptr() == x.data_ptr()
    assert new_residual.data_ptr() == residual.data_ptr()
    torch.testing.assert_close(residual.cpu(), summed, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(
        out.cpu().double(), ref, rtol=2e-6, atol=2e-6, equal_nan=True
    )
