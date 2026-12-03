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


@pytest.mark.rms_norm_dynamic_per_token_quant
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "shape, row_padding, with_residual",
    [
        ((1280,), 0, False),
        ((129, 1280), 13, False),
        # Full grouped tiles and one tail row on P800 with packed QKV stride.
        ((129, 1280), 512, False),
        ((2, 3, 127), 13, True),
        ((3, 4099), 0, True),
    ],
)
def test_rms_norm_dynamic_per_token_quant(
    shape, row_padding, with_residual, dtype, caplog
):
    if dtype == torch.bfloat16 and not utils.bf16_is_supported:
        pytest.skip("BF16 is unavailable")
    width = shape[-1]
    storage_shape = (*shape[:-1], width + row_padding)
    generator = torch.Generator().manual_seed(42)
    storage = torch.randn(storage_shape, generator=generator).to(dtype)
    weight = torch.randn(width, generator=generator).to(dtype)
    residual = (
        torch.randn(shape, generator=generator).to(dtype) if with_residual else None
    )
    input = storage.to(flag_gems.device)[..., :width]
    residual_device = residual.to(flag_gems.device) if with_residual else None

    values = storage[..., :width].view(-1, width).float()
    if with_residual:
        values = values + residual.view(-1, width).float()
    normalized = (values * (values.square().mean(-1, keepdim=True) + 1e-5).rsqrt()).to(
        dtype
    )
    weighted = (normalized.float() * weight.float()).to(dtype).float()
    expected_scale = (weighted.abs().amax(-1, keepdim=True) / 127).clamp_min(2**-23)
    expected = (weighted * expected_scale.reciprocal()).round().clamp(-128, 127)

    op = flag_gems.rms_norm_dynamic_per_token_quant
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(op)):
        output, scale = op(
            input, weight.to(input.device), 1e-5, torch.int8, residual=residual_device
        )
    assert (
        f"{utils.gems_log_prefix(op)} RMS_NORM_DYNAMIC_PER_TOKEN_QUANT"
        in caplog.messages
    )
    assert output.shape == input.shape and output.dtype == torch.int8
    assert scale.shape == expected_scale.shape and scale.dtype == torch.float32
    assert output.device == scale.device == input.device
    assert output.is_contiguous() and scale.is_contiguous()
    # A reduction-order difference at a half-integer can move an INT8 code by one.
    torch.testing.assert_close(
        output.cpu().view(-1, width).float(), expected, rtol=0, atol=1
    )
    torch.testing.assert_close(scale.cpu(), expected_scale, rtol=1e-5, atol=0)
    utils.gems_assert_equal(input, storage[..., :width])
    if with_residual:
        utils.gems_assert_equal(residual_device, values.to(dtype).view(shape))


@pytest.mark.rms_norm_dynamic_per_token_quant
@pytest.mark.parametrize("peak", [127.0, 2**-23])
def test_rms_norm_dynamic_per_token_quant_int8_rounding(peak):
    device = flag_gems.device
    input = torch.tensor([[1.0] * 8, [0.0] * 8], device=device)
    scale = max(peak / 127, 2**-23)
    weight = torch.tensor(
        [
            peak,
            0.5 * scale,
            1.5 * scale,
            2.5 * scale,
            -0.5 * scale,
            -1.5 * scale,
            -2.5 * scale,
            0.0,
        ],
        device=device,
    )
    output, scales = flag_gems.rms_norm_dynamic_per_token_quant(
        input, weight, 1e-20, torch.int8
    )
    expected = torch.tensor(
        [[(127 if peak == 127 else 1), 0, 2, 2, 0, -2, -2, 0], [0] * 8],
        dtype=torch.int8,
    )
    utils.gems_assert_equal(output, expected)
    utils.gems_assert_equal(scales, torch.tensor([[scale], [2**-23]]))


@pytest.mark.rms_norm_dynamic_per_token_quant
def test_rms_norm_dynamic_per_token_quant_empty():
    device = flag_gems.device
    input = torch.empty((2, 0, 16), device=device)
    weight = torch.empty((16,), device=device)
    output, scales = flag_gems.rms_norm_dynamic_per_token_quant(
        input, weight, 1e-5, torch.int8
    )
    assert output.shape == input.shape and output.dtype == torch.int8
    assert scales.shape == (0, 1) and scales.dtype == torch.float32
    assert output.device == scales.device == input.device


@pytest.mark.rms_norm_dynamic_per_token_quant
def test_rms_norm_dynamic_per_token_quant_invalid_layout():
    input = torch.empty((3, 2, 16), device=flag_gems.device).transpose(0, 1)
    weight = torch.empty((16,), device=input.device)
    with pytest.raises(ValueError, match="view as rows"):
        flag_gems.rms_norm_dynamic_per_token_quant(input, weight, 1e-5, torch.int8)


@pytest.mark.rms_norm_dynamic_per_token_quant
@pytest.mark.skipif(
    torch.float8_e4m3fn not in utils.FP8_DTYPES,
    reason="Triton FP8 E4M3FN is unavailable",
)
@pytest.mark.parametrize("bound", [None, 0.5])
def test_rms_norm_dynamic_per_token_quant_fp8(bound):
    device = flag_gems.device
    dtype = torch.float8_e4m3fn
    input = torch.tensor([[1.0] * 4, [0.0] * 4], device=device)
    weight = torch.tensor([4.0, -2.0, 0.25, -0.125])
    scale_ub = None if bound is None else torch.tensor(bound, device=device)
    output, scales = flag_gems.rms_norm_dynamic_per_token_quant(
        input, weight.to(device), 1e-20, dtype, scale_ub=scale_ub
    )
    expected_scale = torch.tensor(
        [[(4 if bound is None else bound) / 448], [1 / (448 * 512)]]
    )
    weighted = torch.stack((weight, torch.zeros_like(weight)))
    expected = (weighted / expected_scale).clamp(-448, 448).to(dtype)
    assert output.dtype == dtype
    utils.gems_assert_equal(output.cpu().float(), expected.float())
    torch.testing.assert_close(scales.cpu(), expected_scale, rtol=1e-6, atol=0)
