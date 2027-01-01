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


def _reference(x, update, gate, shift, scale):
    x = utils.to_reference(x)
    update = utils.to_reference(update)
    gate = utils.to_reference(gate)
    shift = utils.to_reference(shift)
    scale = utils.to_reference(scale)
    expected = x + update * gate[:, None]
    normalized = torch.nn.functional.layer_norm(
        expected.float(), x.shape[-1:], eps=1e-6
    )
    return expected, normalized * (1 + scale[:, None]) + shift[:, None]


@pytest.mark.gated_adaptive_layer_norm
@pytest.mark.parametrize(
    "tokens,width", [(0, 128), (1, 1), (7, 97), (17, 1024), (614, 1024), (2, 4096)]
)
def test_gated_adaptive_layer_norm(tokens, width):
    x = torch.randn(2, tokens, width, device=flag_gems.device, dtype=torch.float16)
    update = torch.randn_like(x)
    weights = torch.randn(2, 6 * width, device=x.device, dtype=torch.float16)
    original = utils.to_reference(weights).clone()
    args = weights.chunk(6, dim=-1)[2:5]
    expected, reference = _reference(x, update, *args)
    residual, norm = flag_gems.gated_adaptive_layer_norm(x, update, *args)
    utils.gems_assert_equal(residual, expected)
    utils.gems_assert_close(norm, reference, torch.float32, atol=2e-5, rtol=2e-5)
    utils.gems_assert_equal(weights, original)


@pytest.mark.gated_adaptive_layer_norm
@pytest.mark.parametrize("width", [1, 97, 1024])
def test_gated_adaptive_layer_norm_rounds_product(width):
    # (65/64)**2 rounds to 33/32 in FP16. A single FMA leaves 1/4096.
    x = torch.full(
        (1, 1, width), -33 / 32, device=flag_gems.device, dtype=torch.float16
    )
    update = torch.full_like(x, 65 / 64)
    gate = update[:, 0]
    zeros = torch.zeros_like(gate)
    residual, norm = flag_gems.gated_adaptive_layer_norm(x, update, gate, zeros, zeros)
    expected = torch.zeros_like(utils.to_reference(x))
    utils.gems_assert_equal(residual, expected)
    utils.gems_assert_close(norm, expected.float(), torch.float32, atol=2e-5, rtol=2e-5)


@pytest.mark.gated_adaptive_layer_norm
@pytest.mark.parametrize("operand", ["x", "update", "gate", "shift", "scale"])
def test_gated_adaptive_layer_norm_neg_view(operand):
    x = torch.randn(2, 3, 64, dtype=torch.float16)
    update = torch.randn_like(x)
    packed = torch.randn(2, 192, dtype=torch.float16)

    # Only one view carries the sign bit. Keep the original packed row stride.
    device = flag_gems.device
    args = dict(x=x.to(device), update=update.to(device))
    args.update(zip(("gate", "shift", "scale"), packed.to(device).chunk(3, -1)))
    expected, reference = _reference(**args)
    if operand in ("x", "update"):
        args[operand] = (-args[operand])._neg_view()
    else:
        i = ("gate", "shift", "scale").index(operand)
        args[operand] = (-packed).to(device).chunk(3, -1)[i]._neg_view()
    assert args[operand].is_neg()
    residual, norm = flag_gems.gated_adaptive_layer_norm(**args)
    utils.gems_assert_equal(residual, expected)
    utils.gems_assert_close(norm, reference, torch.float32, atol=2e-5, rtol=2e-5)


@pytest.mark.gated_adaptive_layer_norm
def test_gated_adaptive_layer_norm_invalid_inputs():
    x = torch.empty(2, 3, 64, device=flag_gems.device, dtype=torch.float16)
    p = x[:, 0]
    with pytest.raises(ValueError):
        flag_gems.gated_adaptive_layer_norm(x, x, p, p, p[:1])
    with pytest.raises(ValueError):
        flag_gems.gated_adaptive_layer_norm(x, x, p, p, p, eps=-1)
    with pytest.raises(ValueError):
        flag_gems.gated_adaptive_layer_norm(x, x, p.float(), p, p)
