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
import triton

import flag_gems

from . import accuracy_utils as utils


def _int8_reference(
    input,
    weight,
    epsilon,
    *,
    residual=None,
    round_before_weight=False,
    min_scale=0.0,
    use_scale_reciprocal=False,
    int8_min=-127,
):
    width = input.shape[-1]
    values = input.reshape(-1, width).float()
    if residual is not None:
        values = values + residual.reshape(-1, width).float()
    normalized = values * (values.square().mean(-1, keepdim=True) + epsilon).rsqrt()
    if round_before_weight:
        normalized = normalized.to(input.dtype).float()
    weighted = (normalized * weight.float()).to(input.dtype).float()
    absmax = weighted.abs().amax(-1, keepdim=True)
    raw_scale = absmax / 127.0
    scales = raw_scale.clamp_min(min_scale)
    inverse_scale = torch.where(scales > 0, scales, 1.0).reciprocal()
    inverse_scale = torch.where(scales > 0, inverse_scale, 0.0)
    if use_scale_reciprocal:
        multiplier = inverse_scale
    else:
        multiplier = torch.where(absmax > 0, absmax, 1.0).reciprocal() * 127.0
        multiplier = torch.where(raw_scale < min_scale, inverse_scale, multiplier)
    output = (weighted * multiplier).clamp(int8_min, 127).round().to(torch.int8)
    return (
        output.reshape(input.shape),
        scales,
        values.to(input.dtype).reshape(input.shape),
    )


@pytest.mark.rms_norm_dynamic_per_token_quant
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "shape, row_padding, with_residual",
    [
        ((1280,), 0, False),
        ((64, 1280), 512, False),
        ((65, 1280), 512, False),
        ((80, 1280), 512, False),
        ((81, 1280), 512, False),
        ((112, 1280), 512, False),
        ((129, 1280), 13, False),
        # Full grouped tiles and one tail row on P800 with packed QKV stride.
        ((129, 1280), 512, False),
        ((512, 1280), 512, False),
        ((513, 1280), 512, False),
        ((527, 1280), 512, False),
        ((576, 1280), 512, False),
        ((608, 1280), 512, False),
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
    op = flag_gems.rms_norm_dynamic_per_token_quant
    expected, expected_scale, _ = _int8_reference(
        storage[..., :width], weight, 1e-5, residual=residual
    )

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
    torch.testing.assert_close(output.cpu().float(), expected.float(), rtol=0, atol=1)
    torch.testing.assert_close(scale.cpu(), expected_scale, rtol=1e-5, atol=0)
    utils.gems_assert_equal(input, storage[..., :width])
    if with_residual:
        utils.gems_assert_equal(residual_device, values.to(dtype).view(shape))


@pytest.mark.rms_norm_dynamic_per_token_quant
@pytest.mark.parametrize(
    "shape, row_padding, dtype, with_residual, options",
    [
        ((3, 27, 1280), 512, torch.bfloat16, False, {}),
        ((623, 1280), 0, torch.bfloat16, False, {}),
        (
            (2, 127),
            13,
            torch.float32,
            True,
            {
                "round_before_weight": True,
                "min_scale": 0.125,
                "use_scale_reciprocal": True,
                "int8_min": -128,
            },
        ),
        ((2, 127), 0, torch.float16, False, {}),
        ((2, 4099), 0, torch.bfloat16, False, {}),
    ],
)
@pytest.mark.parametrize("return_absmax", [False, True])
def test_rms_norm_dynamic_per_token_quant_return_norm(
    shape, row_padding, dtype, with_residual, options, return_absmax
):
    if dtype == torch.bfloat16 and not utils.bf16_is_supported:
        pytest.skip("BF16 is unavailable")
    generator = torch.Generator().manual_seed(43)
    width = shape[-1]
    storage = torch.randn((*shape[:-1], width + row_padding), generator=generator).to(
        dtype
    )
    storage.reshape(-1, width + row_padding)[0, :width].zero_()
    input_cpu = storage[..., :width]
    weight = torch.randn(width, generator=generator).to(dtype)
    residual = (
        torch.randn(shape, generator=generator).to(dtype) if with_residual else None
    )
    if residual is not None:
        residual.reshape(-1, width)[0].zero_()
    expected, expected_scale, expected_residual = _int8_reference(
        input_cpu, weight, 1e-5, residual=residual, **options
    )
    values = input_cpu.reshape(-1, width).float()
    if residual is not None:
        values = values + residual.reshape(-1, width).float()
    normalized = values * (values.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
    if options.get("round_before_weight", False):
        normalized = normalized.to(dtype).float()
    expected_norm = (normalized * weight.float()).to(dtype).reshape(shape)

    input = storage.to(flag_gems.device)[..., :width]
    residual_device = residual.to(input.device) if residual is not None else None
    output, stat, norm = flag_gems.rms_norm_dynamic_per_token_quant(
        input,
        weight.to(input.device),
        1e-5,
        torch.int8,
        residual=residual_device,
        return_norm=True,
        return_absmax=return_absmax,
        **options,
    )
    assert norm.shape == input.shape and norm.dtype == dtype
    assert norm.device == input.device and norm.is_contiguous()
    assert stat.shape == (input.numel() // width, 1) and stat.dtype == torch.float32
    tolerance = {torch.bfloat16: 2**-7, torch.float16: 2**-10, torch.float32: 1e-5}[
        dtype
    ]
    torch.testing.assert_close(norm.cpu(), expected_norm, rtol=tolerance, atol=0)
    peaks = norm.cpu().float().reshape(-1, width).abs().amax(-1, keepdim=True)
    if return_absmax:
        utils.gems_assert_equal(stat.cpu(), peaks)
    else:
        torch.testing.assert_close(stat.cpu(), expected_scale, rtol=1e-5, atol=0)
    torch.testing.assert_close(output.cpu().float(), expected.float(), rtol=0, atol=1)
    utils.gems_assert_equal(input, input_cpu)
    if residual_device is not None:
        utils.gems_assert_equal(residual_device, expected_residual)


@pytest.mark.rms_norm_dynamic_per_token_quant
def test_rms_norm_dynamic_per_token_quant_empty_outputs():
    for width in (16, 1280):
        input = torch.empty(
            (2, 0, width), dtype=torch.bfloat16, device=flag_gems.device
        )
        weight = torch.empty((width,), dtype=input.dtype, device=input.device)
        for return_norm, return_absmax in (
            (False, False),
            (False, True),
            (True, False),
            (True, True),
        ):
            result = flag_gems.rms_norm_dynamic_per_token_quant(
                input,
                weight,
                1e-5,
                torch.int8,
                return_norm=return_norm,
                return_absmax=return_absmax,
            )
            assert len(result) == (3 if return_norm else 2)
            assert result[0].shape == input.shape and result[1].shape == (0, 1)
            if return_norm:
                assert result[2].shape == input.shape and result[2].dtype == input.dtype


@pytest.mark.rms_norm_dynamic_per_token_quant
@pytest.mark.parametrize("tokens", [8, 64, 65, 81, 608, 609])
@pytest.mark.parametrize("row_padding", [0, 512])
def test_rms_norm_dynamic_per_token_quant_1280_rounding(tokens, row_padding):
    if not utils.bf16_is_supported:
        pytest.skip("BF16 is unavailable")
    storage = torch.ones((tokens, 1280 + row_padding), dtype=torch.bfloat16)
    storage[0].zero_()
    weight = torch.tensor(
        [127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, -127.0],
        dtype=torch.bfloat16,
    ).repeat(160)
    expected_norm = storage[:, :1280] * weight
    expected = expected_norm.float().round().clamp(-127, 127).to(torch.int8)
    expected_peak = expected_norm.float().abs().amax(-1, keepdim=True)

    output, peak, norm = flag_gems.rms_norm_dynamic_per_token_quant(
        storage.to(flag_gems.device)[:, :1280],
        weight.to(flag_gems.device),
        1e-20,
        torch.int8,
        return_norm=True,
        return_absmax=True,
    )
    utils.gems_assert_equal(output.cpu(), expected)
    utils.gems_assert_equal(peak.cpu(), expected_peak)
    utils.gems_assert_equal(norm.cpu(), expected_norm)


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
        input,
        weight,
        1e-20,
        torch.int8,
        round_before_weight=True,
        min_scale=2**-23,
        use_scale_reciprocal=True,
        int8_min=-128,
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
    quant, peaks, norm = flag_gems.rms_norm_dynamic_per_token_quant(
        input,
        weight.to(device),
        1e-20,
        dtype,
        scale_ub=bound,
        return_norm=True,
        return_absmax=True,
    )
    utils.gems_assert_equal(quant, output)
    utils.gems_assert_equal(norm.cpu(), weighted)
    utils.gems_assert_equal(peaks.cpu(), weighted.abs().amax(-1, keepdim=True))


@pytest.mark.rms_norm_dynamic_per_token_quant
@pytest.mark.parametrize("round_before_weight", [False, True])
@pytest.mark.parametrize("min_scale", [0.0, 2**-23])
@pytest.mark.parametrize("use_scale_reciprocal", [False, True])
@pytest.mark.parametrize("int8_min", [-127, -128])
@pytest.mark.parametrize("with_residual", [False, True])
def test_rms_norm_dynamic_per_token_quant_options(
    round_before_weight, min_scale, use_scale_reciprocal, int8_min, with_residual
):
    if not utils.bf16_is_supported:
        pytest.skip("BF16 is unavailable")
    generator = torch.Generator().manual_seed(47)
    storage = torch.randn((3, 1792), generator=generator).bfloat16()
    storage[0].zero_()
    storage[1] *= 2**-30
    weight = torch.randn(1280, generator=generator).bfloat16()
    residual = (
        torch.randn((3, 1280), generator=generator).bfloat16()
        if with_residual
        else None
    )
    if residual is not None:
        residual[0].zero_()
        residual[1] *= 2**-30
    options = dict(
        round_before_weight=round_before_weight,
        min_scale=min_scale,
        use_scale_reciprocal=use_scale_reciprocal,
        int8_min=int8_min,
    )
    expected, expected_scale, expected_residual = _int8_reference(
        storage[:, :1280], weight, 1e-5, residual=residual, **options
    )
    input = storage.to(flag_gems.device)[:, :1280]
    residual_device = residual.to(input.device) if residual is not None else None
    output, scales = flag_gems.rms_norm_dynamic_per_token_quant(
        input,
        weight.to(input.device),
        1e-5,
        torch.int8,
        residual=residual_device,
        **options,
    )
    torch.testing.assert_close(output.cpu().float(), expected.float(), rtol=0, atol=1)
    torch.testing.assert_close(scales.cpu(), expected_scale, rtol=1e-5, atol=0)
    utils.gems_assert_equal(output[0], torch.zeros_like(expected[0]))
    assert scales[0].item() == min_scale
    utils.gems_assert_equal(input, storage[:, :1280])
    if residual_device is not None:
        utils.gems_assert_equal(residual_device, expected_residual)


@pytest.mark.rms_norm_dynamic_per_token_quant
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width", [127, 4099])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"round_before_weight": True},
        {"min_scale": 2**-23, "use_scale_reciprocal": False},
        {
            "round_before_weight": True,
            "min_scale": 2**-23,
            "use_scale_reciprocal": True,
            "int8_min": -128,
        },
    ],
)
def test_rms_norm_dynamic_per_token_quant_fallback_options(dtype, width, options):
    if dtype == torch.bfloat16 and not utils.bf16_is_supported:
        pytest.skip("BF16 is unavailable")
    generator = torch.Generator().manual_seed(48)
    input_cpu = torch.randn((2, width), generator=generator).to(dtype)
    weight = torch.randn(width, generator=generator).to(dtype)
    input_cpu[0].zero_()
    expected, expected_scale, _ = _int8_reference(input_cpu, weight, 1e-5, **options)
    input = input_cpu.to(flag_gems.device)
    output, scales = flag_gems.rms_norm_dynamic_per_token_quant(
        input, weight.to(input.device), 1e-5, torch.int8, **options
    )
    torch.testing.assert_close(output.cpu().float(), expected.float(), rtol=0, atol=1)
    torch.testing.assert_close(scales.cpu(), expected_scale, rtol=1e-5, atol=0)


@pytest.mark.rms_norm_dynamic_per_token_quant
@pytest.mark.parametrize("use_scale_reciprocal", [False, True])
def test_rms_norm_dynamic_per_token_quant_custom_floor(use_scale_reciprocal):
    input_cpu = torch.ones((2, 8))
    input_cpu[0].zero_()
    weight = torch.tensor([-4.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0])
    options = dict(min_scale=0.125, use_scale_reciprocal=use_scale_reciprocal)
    expected, expected_scale, _ = _int8_reference(input_cpu, weight, 1e-20, **options)
    input = input_cpu.to(flag_gems.device)
    output, scales = flag_gems.rms_norm_dynamic_per_token_quant(
        input, weight.to(input.device), 1e-20, torch.int8, **options
    )
    utils.gems_assert_equal(output.cpu(), expected)
    utils.gems_assert_equal(scales.cpu(), expected_scale)


@pytest.mark.rms_norm_dynamic_per_token_quant
@pytest.mark.parametrize(
    "options, expected_path",
    [
        ({}, "int8_1280"),
        (
            {
                "round_before_weight": False,
                "min_scale": 0.0,
                "use_scale_reciprocal": False,
                "int8_min": -127,
            },
            "int8_1280",
        ),
        ({"round_before_weight": True}, "generic"),
        ({"min_scale": 2**-23}, "generic"),
        ({"use_scale_reciprocal": True}, "generic"),
        ({"int8_min": -128}, "generic"),
    ],
)
def test_rms_norm_dynamic_per_token_quant_dispatch(options, expected_path, monkeypatch):
    if (
        utils.gems_log_prefix(flag_gems.rms_norm_dynamic_per_token_quant)
        != "GEMS_KUNLUNXIN"
    ):
        pytest.skip("INT8 specialization dispatch is specific to Kunlunxin")
    if triton.runtime.driver.active.get_current_target().arch != 3:
        pytest.skip("INT8 specialization dispatch requires P800")
    import importlib

    module = importlib.import_module(
        flag_gems.rms_norm_dynamic_per_token_quant.__module__
    )
    calls = []
    fast_launch = module._launch_rms_norm_int8_1280
    generic_launch = module._launch_rms_norm_dynamic_per_token_quant

    def fast(*args, **kwargs):
        calls.append("int8_1280")
        return fast_launch(*args, **kwargs)

    def generic(*args, **kwargs):
        calls.append("generic")
        return generic_launch(*args, **kwargs)

    monkeypatch.setattr(module, "_launch_rms_norm_int8_1280", fast)
    monkeypatch.setattr(module, "_launch_rms_norm_dynamic_per_token_quant", generic)
    input = torch.ones((81, 1280), device=flag_gems.device, dtype=torch.bfloat16)
    weight = torch.ones(1280, device=input.device, dtype=input.dtype)
    flag_gems.rms_norm_dynamic_per_token_quant(
        input, weight, 1e-5, torch.int8, **options
    )
    assert calls == [expected_path]


@pytest.mark.rms_norm_dynamic_per_token_quant
@pytest.mark.parametrize(
    "options, error, match",
    [
        ({"return_norm": "True"}, TypeError, "return_norm"),
        ({"return_absmax": 1}, TypeError, "return_absmax"),
        ({"round_before_weight": "False"}, TypeError, "round_before_weight"),
        ({"use_scale_reciprocal": 1}, TypeError, "use_scale_reciprocal"),
        ({"min_scale": "0"}, TypeError, "min_scale"),
        ({"min_scale": True}, TypeError, "min_scale"),
        ({"min_scale": -1.0}, ValueError, "min_scale"),
        ({"min_scale": float("nan")}, ValueError, "min_scale"),
        ({"min_scale": float("inf")}, ValueError, "min_scale"),
        ({"min_scale": 1e40}, ValueError, "min_scale"),
        ({"int8_min": -129}, ValueError, "int8_min"),
        ({"int8_min": -127.0}, ValueError, "int8_min"),
    ],
)
def test_rms_norm_dynamic_per_token_quant_invalid_options(options, error, match):
    input = torch.empty((0, 1280), device=flag_gems.device, dtype=torch.bfloat16)
    weight = torch.empty(1280, device=input.device, dtype=input.dtype)
    with pytest.raises(error, match=match):
        flag_gems.rms_norm_dynamic_per_token_quant(
            input, weight, 1e-5, torch.int8, **options
        )


@pytest.mark.rms_norm_dynamic_per_token_quant
def test_rms_norm_dynamic_per_token_quant_fp8_int8_options():
    input = torch.empty((0, 16), device=flag_gems.device)
    weight = torch.empty(16, device=input.device)
    with pytest.raises(ValueError, match="require quant_dtype=torch.int8"):
        flag_gems.rms_norm_dynamic_per_token_quant(
            input, weight, 1e-5, torch.float8_e4m3fn, min_scale=0.125
        )
