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

ATEN_OP = torch.ops.aten.fake_quantize_per_channel_affine_cachemask


def _run(caplog, *args, out0, out1):
    op = flag_gems.fake_quantize_per_channel_affine_cachemask_out
    pointers = out0.data_ptr(), out1.data_ptr()
    preallocated = out0.shape == out1.shape == args[0].shape
    caplog.clear()
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(op)):
        result = flag_gems.fake_quantize_per_channel_affine_cachemask_out(
            *args, out0=out0, out1=out1
        )
    assert f"{utils.gems_log_prefix(op)} {op.__name__.upper()}" in caplog.text
    assert result[0] is out0 and result[1] is out1
    if preallocated:
        assert (out0.data_ptr(), out1.data_ptr()) == pointers
    return result


@pytest.mark.fake_quantize_per_channel_affine_cachemask_out
def test_accuracy_fake_quantize_per_channel_affine_cachemask_out(caplog):
    input = torch.randn((2, 3, 5), device=flag_gems.device) * 20
    scale = torch.tensor([0.1, 0.2, 0.3], device=flag_gems.device)
    zero_point = torch.tensor([0, 5, -5], dtype=torch.int32, device=flag_gems.device)
    ref_output, ref_mask = ATEN_OP(
        utils.to_reference(input),
        utils.to_reference(scale),
        utils.to_reference(zero_point),
        1,
        -128,
        127,
    )
    out0 = torch.empty_like(input)
    out1 = torch.empty_like(input, dtype=torch.bool)

    output, mask = _run(
        caplog,
        input,
        scale,
        zero_point,
        1,
        -128,
        127,
        out0=out0,
        out1=out1,
    )

    assert output is out0
    assert mask is out1
    utils.gems_assert_close(output, ref_output, dtype=torch.float32)
    utils.gems_assert_equal(mask, ref_mask)


@pytest.mark.fake_quantize_per_channel_affine_cachemask_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
@pytest.mark.parametrize(
    "shape,axis,dtype,zero_dtype",
    [
        ((1,), 0, torch.float32, torch.int32),
        ((7, 33), 1, torch.float16, torch.float32),
        ((3, 5, 2051), 1, torch.bfloat16, torch.int32),
        ((2, 5, 3, 67), 2, torch.float32, torch.float16),
    ],
)
def test_cachemask_out_ascend_strides(caplog, shape, axis, dtype, zero_dtype):
    generator = torch.Generator().manual_seed(691)
    channels = shape[axis]
    values = torch.randn(shape, generator=generator).mul(14).to(dtype)
    scales = torch.rand(2 * channels, generator=generator).add(0.07)
    zeros = torch.arange(2 * channels).remainder(7).sub(3).to(zero_dtype)
    if zeros.is_floating_point():
        zeros.add_(0.25)
    ref_values, ref_mask = ATEN_OP(values, scales[::2], zeros[::2], axis, -17, 12)
    device = flag_gems.device
    backing = torch.empty((*shape, 2), dtype=dtype, device=device)
    backing[..., 0] = 51
    mask_backing = torch.empty((*shape, 2), dtype=torch.bool, device=device)
    mask_backing[..., 0] = True
    out0 = backing[..., 1]
    out1 = mask_backing[..., 1]
    if values.ndim > 1:
        values = values.transpose(0, -1).contiguous().to(device).transpose(0, -1)
    else:
        values = values.to(device)
    result = _run(
        caplog,
        values,
        scales.to(device)[::2],
        zeros.to(device)[::2],
        axis,
        -17,
        12,
        out0=out0,
        out1=out1,
    )
    assert result[0] is out0 and result[1] is out1
    utils.gems_assert_close(out0, ref_values, dtype=dtype)
    utils.gems_assert_equal(out1, ref_mask)
    utils.gems_assert_equal(backing[..., 0], torch.full_like(ref_values, 51))
    utils.gems_assert_equal(mask_backing[..., 0], torch.ones_like(ref_mask))


@pytest.mark.fake_quantize_per_channel_affine_cachemask_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
@pytest.mark.parametrize("zero_dtype", [torch.int32, torch.float32])
def test_cachemask_out_ascend_rounding_and_resize(caplog, zero_dtype):
    ties = torch.tensor([-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5])
    values = torch.stack((ties.nextafter(ties - 1), ties, ties.nextafter(ties + 1)))
    scale = torch.ones(ties.numel())
    zero = torch.ones(ties.numel(), dtype=zero_dtype)
    expected, expected_mask = ATEN_OP(values, scale, zero, 1, -1, 3)
    device = flag_gems.device
    out0 = torch.empty(0, device=device)
    out1 = torch.empty(0, device=device, dtype=torch.bool)
    result, mask = _run(
        caplog,
        values.to(device),
        scale.to(device),
        zero.to(device),
        1,
        -1,
        3,
        out0=out0,
        out1=out1,
    )
    assert result is out0 and mask is out1
    utils.gems_assert_equal(result, expected)
    utils.gems_assert_equal(mask, expected_mask)


@pytest.mark.fake_quantize_per_channel_affine_cachemask_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
@pytest.mark.parametrize("length,axis", [(31, 0), (32, 0), (33, 0), (32, 1), (67, 1)])
def test_cachemask_out_ascend_scaled_rounding_boundaries(caplog, length, axis):
    generator = torch.Generator().manual_seed(21052)
    shape = (17, length)
    params_shape = (shape[axis], 1) if axis == 0 else (1, shape[axis])
    scales = torch.rand(shape[axis], generator=generator) + 0.07
    zeros = torch.randint(-4, 5, scales.shape, generator=generator, dtype=torch.int32)
    # Include the two mask thresholds and interior ties, then move by one ULP.
    targets = torch.randint(-9, 10, shape, generator=generator).float() + 0.5
    values = targets / scales.reciprocal().view(params_shape)
    values[0::3] = values[0::3].nextafter(torch.full_like(values[0::3], torch.inf))
    values[1::3] = values[1::3].nextafter(torch.full_like(values[1::3], -torch.inf))
    expected, expected_mask = ATEN_OP(values, scales, zeros, axis, -7, 7)
    device = flag_gems.device
    inp = values.to(device)
    out = torch.empty_like(inp)
    mask = torch.empty_like(inp, dtype=torch.bool)
    _run(
        caplog,
        inp,
        scales.to(device),
        zeros.to(device),
        axis,
        -7,
        7,
        out0=out,
        out1=mask,
    )
    utils.gems_assert_equal(out, expected)
    utils.gems_assert_equal(mask, expected_mask)


@pytest.mark.fake_quantize_per_channel_affine_cachemask_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
@pytest.mark.parametrize("output_alias", ["input", "transposed_input", "scale"])
def test_cachemask_out_ascend_output_alias(caplog, output_alias):
    shape = (9, 1) if output_alias == "scale" else (9, 9)
    values = torch.linspace(-4, 6, steps=shape[0] * shape[1]).reshape(shape)
    scale = torch.linspace(0.15, 0.75, steps=shape[0])
    zeros = torch.arange(shape[0], dtype=torch.int32).sub(4)
    expected, expected_mask = ATEN_OP(values, scale, zeros, 0, -4, 4)
    device = flag_gems.device
    inp = values.to(device)
    scale = scale.to(device)
    out = {"input": inp, "transposed_input": inp.t(), "scale": scale}[output_alias]
    mask = torch.empty(shape, device=device, dtype=torch.bool)
    result = _run(caplog, inp, scale, zeros.to(device), 0, -4, 4, out0=out, out1=mask)
    assert result[0] is out and result[1] is mask
    utils.gems_assert_equal(out, expected)
    utils.gems_assert_equal(mask, expected_mask)


@pytest.mark.fake_quantize_per_channel_affine_cachemask_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
def test_cachemask_out_ascend_empty(caplog):
    device = flag_gems.device
    inp = torch.empty((0, 3), device=device)
    scale = torch.ones(3, device=device)
    zeros = torch.zeros(3, device=device, dtype=torch.int32)
    out = torch.empty(0, device=device)
    mask = torch.empty(0, device=device, dtype=torch.bool)
    result = _run(caplog, inp, scale, zeros, 1, -8, 7, out0=out, out1=mask)
    assert result[0] is out and result[1] is mask
    assert out.shape == inp.shape == mask.shape


@pytest.mark.fake_quantize_per_channel_affine_cachemask_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bounds", [(-8, 7), (0, 0)])
def test_cachemask_out_extremes(caplog, axis, dtype, bounds):
    lo, hi = bounds
    values = torch.tensor(
        [
            float("nan"),
            float("inf"),
            -float("inf"),
            0.0,
            -0.0,
            lo - 1,
            lo - 0.5,
            lo,
            hi,
            hi + 0.5,
            hi + 1,
            torch.finfo(dtype).max,
            torch.finfo(dtype).min,
        ],
        dtype=dtype,
    ).repeat(5, 1)
    scale = torch.ones(values.shape[axis])
    zero = torch.zeros_like(scale, dtype=torch.int32)
    expected = ATEN_OP(values, scale, zero, axis, lo, hi)
    data = [t.to(flag_gems.device) for t in (values, scale, zero)]
    out = torch.empty_like(data[0])
    mask = torch.empty_like(out, dtype=torch.bool)
    _run(caplog, *data, axis, lo, hi, out0=out, out1=mask)
    utils.gems_assert_equal(out, expected[0])
    utils.gems_assert_equal(mask, expected[1])


@pytest.mark.fake_quantize_per_channel_affine_cachemask_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
@pytest.mark.parametrize(
    "bad", ["axis", "scale", "zero", "bounds", "values", "mask", "overlap"]
)
def test_cachemask_out_invalid(bad):
    def make_args(device):
        x = torch.ones((3, 4), device=device)
        s = torch.ones(2 if bad == "scale" else 3, device=device)
        z = torch.zeros(2 if bad == "zero" else 3, dtype=torch.int32, device=device)
        out = torch.empty_like(x, dtype=torch.int32 if bad == "values" else x.dtype)
        mask = torch.empty_like(x, dtype=torch.int32 if bad == "mask" else torch.bool)
        if bad == "overlap":
            mask = mask[:1].expand_as(x)
        return (
            x,
            s,
            z,
            -1 if bad == "axis" else 0,
            1 if bad == "bounds" else -1,
            0,
        ), dict(out0=out, out1=mask)

    for op, device in [
        (ATEN_OP.out, "cpu"),
        (flag_gems.fake_quantize_per_channel_affine_cachemask_out, flag_gems.device),
    ]:
        args, outputs = make_args(device)
        with pytest.raises(RuntimeError):
            op(*args, **outputs)


@pytest.mark.fake_quantize_per_channel_affine_cachemask_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize(
    "shape,step,transpose",
    [
        ((79, 137), 2, True),
        ((79, 137), 3, True),
        ((79, 137), 4, True),
        ((77, 309), 1, True),
        ((83, 279), 2, True),
        ((83, 535), 3, True),
        ((105, 359), 16, False),
        ((77, 309), 32, False),
    ],
)
def test_cachemask_out_interleaved(caplog, axis, shape, step, transpose):
    values = torch.linspace(-5.5, 5.5, steps=shape[0] * shape[1]).view(shape)
    scales = torch.linspace(0.1, 0.5, steps=shape[axis] * step)
    zeros = torch.arange(shape[axis] * step, dtype=torch.int32) % 7 - 3
    expected = ATEN_OP(values, scales[::step], zeros[::step], axis, -8, 7)
    device = flag_gems.device
    x = values.t().contiguous().to(device).t() if transpose else values.to(device)
    offset = 1 if step > 1 else 0
    storage = torch.full((*shape, step), 51.0, device=device)
    bits = torch.ones((*shape, step), dtype=torch.bool, device=device)
    ref = torch.full((*shape, step), 51.0)
    ref_bits = torch.ones((*shape, step), dtype=torch.bool)
    ref[..., offset], ref_bits[..., offset] = expected
    _run(
        caplog,
        x,
        scales.to(device)[::step],
        zeros.to(device)[::step],
        axis,
        -8,
        7,
        out0=storage[..., offset],
        out1=bits[..., offset],
    )
    utils.gems_assert_equal(storage, ref)
    utils.gems_assert_equal(bits, ref_bits)


@pytest.mark.fake_quantize_per_channel_affine_cachemask_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
def test_cachemask_out_mask_aliases_input(caplog):
    values = torch.linspace(-8, 8, 91).reshape(7, 13)
    scale = torch.ones(7)
    zero = torch.zeros(7, dtype=torch.int32)
    expected = ATEN_OP(values, scale, zero, 0, -4, 3)
    inp = values.to(flag_gems.device)
    mask = inp.view(torch.bool)[:, :: inp.element_size()]
    out = torch.empty_like(inp)
    _run(
        caplog,
        inp,
        scale.to(inp.device),
        zero.to(inp.device),
        0,
        -4,
        3,
        out0=out,
        out1=mask,
    )
    utils.gems_assert_equal(out, expected[0])
    utils.gems_assert_equal(mask, expected[1])
