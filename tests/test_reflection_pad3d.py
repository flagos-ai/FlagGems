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


@pytest.mark.reflection_pad3d
@pytest.mark.parametrize(
    # 5D shapes: (N, C, D, H, W) covering small/medium volumes
    "shape",
    [
        (2, 4, 8, 16, 16),
        (1, 3, 16, 32, 32),
        (2, 4, 16, 32, 64),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "padding",
    [
        (1, 1, 1, 1, 1, 1),
        (2, 3, 2, 3, 1, 1),
        (1, 1, 2, 2, 2, 2),
        (0, 4, 0, 4, 0, 4),
        (4, 0, 4, 0, 4, 0),
    ],
)
def test_reflection_pad3d(shape, dtype, padding):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_x = utils.to_reference(x, True)
    ref_out = torch.ops.aten.reflection_pad3d(ref_x, padding)

    act_out = flag_gems.reflection_pad3d(x, padding)

    utils.gems_assert_close(act_out, ref_out, dtype, equal_nan=True)


@pytest.mark.reflection_pad3d
@pytest.mark.parametrize(
    "padding",
    [
        (1, 1, 1, 1, 1, 1),
        (2, 3, 4, 5, 2, 1),
    ],
)
def test_reflection_pad3d_list_padding(padding):
    # Fixed shape for padding-focused test
    shape = (2, 4, 8, 16, 16)
    dtype = torch.float32
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_x = utils.to_reference(x.clone())
    ref_out = torch.ops.aten.reflection_pad3d(ref_x, padding)

    act_out = flag_gems.reflection_pad3d(x, padding)

    utils.gems_assert_close(act_out, ref_out, dtype, equal_nan=True)


@pytest.mark.reflection_pad3d
def test_reflection_pad3d_empty_padding():
    # Fixed shape for zero-padding edge case
    shape = (2, 4, 8, 16, 16)
    dtype = torch.float32
    padding = (0, 0, 0, 0, 0, 0)
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_x = utils.to_reference(x.clone())
    ref_out = torch.ops.aten.reflection_pad3d(ref_x, padding)

    act_out = flag_gems.reflection_pad3d(x, padding)

    utils.gems_assert_close(act_out, ref_out, dtype, equal_nan=True)


@pytest.mark.reflection_pad3d
@pytest.mark.parametrize(
    "padding",
    [
        (1, 1, 1, 1, 1, 1),
        (2, 3, 4, 5, 2, 1),
    ],
)
def test_reflection_pad3d_4d_input(padding):
    # 4D input (C, D, H, W) without batch dimension
    shape = (3, 8, 16, 16)
    dtype = torch.float32
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_x = utils.to_reference(x.clone())
    ref_out = torch.ops.aten.reflection_pad3d(ref_x, padding)

    act_out = flag_gems.reflection_pad3d(x, padding)

    utils.gems_assert_close(act_out, ref_out, dtype, equal_nan=True)


@pytest.mark.reflection_pad3d_out
@pytest.mark.parametrize(
    # 5D shapes for out= variant
    "shape",
    [
        (2, 4, 8, 16, 16),
        (1, 3, 16, 32, 32),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "padding",
    [
        (1, 1, 1, 1, 1, 1),
        (2, 3, 2, 3, 1, 1),
    ],
)
def test_reflection_pad3d_out(shape, dtype, padding):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x, True)
    ref_out = torch.ops.aten.reflection_pad3d(ref_x, padding)

    out = torch.empty(ref_out.shape, dtype=dtype, device=flag_gems.device)
    flag_gems.reflection_pad3d_out(x, padding, out)

    utils.gems_assert_close(out, ref_out, dtype, equal_nan=True)


@pytest.mark.reflection_pad3d
@pytest.mark.parametrize(
    "shape,padding,layout",
    [
        ((2, 1, 4, 5), (2, -1, -2, 3, 0, 0), "transpose"),
        ((1, 2, 2, 3, 4), (-4, 0, 0, 0, 0, 0), "contiguous"),
        ((0, 2, 2, 3, 4), (2, 1, 2, 1, 1, 1), "contiguous"),
        ((1, 3, 4, 5, 6), (-2, 3, 2, 1, 1, -2), "channels_last_3d"),
    ],
)
def test_reflection_pad3d_ascend_layout_and_crop(shape, padding, layout, caplog):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend backend coverage")
    ref_x = torch.randn(shape)
    x = ref_x.to(flag_gems.device)
    if layout == "transpose":
        x = x.transpose(-1, -2)
        ref_x = ref_x.transpose(-1, -2)
    elif layout == "channels_last_3d":
        # Build the view with NPU-supported rank-5 strides.
        x = (
            ref_x.permute(0, 2, 3, 4, 1)
            .contiguous()
            .to(x.device)
            .permute(0, 4, 1, 2, 3)
        )
        ref_x = ref_x.contiguous(memory_format=torch.channels_last_3d)

    expected = torch.ops.aten.reflection_pad3d(ref_x, padding)
    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.reflection_pad3d)
    ):
        actual = flag_gems.reflection_pad3d(x, padding)
    assert "GEMS_ASCEND REFLECTION_PAD3D" in caplog.text
    utils.gems_assert_equal(actual, expected)
    utils.gems_assert_equal(x, ref_x)


@pytest.mark.reflection_pad3d_out
@pytest.mark.parametrize("output_layout", ["strided", "resize", "shared_storage"])
def test_reflection_pad3d_ascend_writes_out(output_layout):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend backend coverage")
    source = torch.randn(2, 3, 4, 5)
    ref_x = source.transpose(-1, -2)
    x = source.to(flag_gems.device).transpose(-1, -2)
    padding = (1, 0, -1, 1, 0, 2)
    expected = torch.ops.aten.reflection_pad3d(ref_x, padding)
    if output_layout == "strided":
        backing = torch.full((*expected.shape, 2), -123.0, device=flag_gems.device)
        out = backing[..., 0]
    elif output_layout == "shared_storage":
        input_elements = ref_x.numel()
        storage = torch.cat(
            (ref_x.reshape(-1), torch.empty(expected.numel(), dtype=ref_x.dtype))
        ).to(flag_gems.device)
        x = storage[:input_elements].view(ref_x.shape)
        out = storage[input_elements:].view(expected.shape)
    else:
        out = torch.empty(0, device=flag_gems.device)

    actual = flag_gems.reflection_pad3d_out(x, padding, out)
    assert actual is out
    utils.gems_assert_equal(out, expected)
    utils.gems_assert_equal(x, ref_x)
    if output_layout == "strided":
        utils.gems_assert_equal(backing[..., 1], torch.full_like(expected, -123.0))


@pytest.mark.reflection_pad3d
@pytest.mark.reflection_pad3d_out
@pytest.mark.parametrize("step", [2, 3])
@pytest.mark.parametrize("use_out", [False, True])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_reflection_pad3d_ascend_interleaved(step, use_out, dtype):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend backend coverage")
    host = torch.randn(2, 3, 7, 19, 37, step, dtype=dtype)
    source = host.to(flag_gems.device)
    x = source[..., -1]
    padding = (3, 1, 2, 1, 1, 2)
    expected = torch.ops.aten.reflection_pad3d(host[..., -1], padding)
    if use_out:
        backing = torch.full(
            (*expected.shape, step), -123.0, device=x.device, dtype=dtype
        )
        out = backing[..., -1]
        actual = flag_gems.reflection_pad3d_out(x, padding, out)
        assert actual is out
        reference = torch.full((*expected.shape, step), -123.0, dtype=dtype)
        reference[..., -1] = expected
        utils.gems_assert_equal(backing, reference)
    else:
        actual = flag_gems.reflection_pad3d(x, padding)
    utils.gems_assert_equal(actual, expected)
    utils.gems_assert_equal(source, host)


@pytest.mark.reflection_pad3d_out
def test_reflection_pad3d_ascend_out_alias():
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend backend coverage")
    host = torch.randn(2, 3, 5, 7)
    x = host.to(flag_gems.device)
    with pytest.raises(RuntimeError, match="overlap"):
        flag_gems.reflection_pad3d_out(x, (1, -1, 0, 0, 0, 0), x)
    with pytest.raises(RuntimeError, match="resize"):
        flag_gems.reflection_pad3d_out(x, (1, 1, 0, 0, 0, 0), x)
    actual = flag_gems.reflection_pad3d_out(x, (0,) * 6, x)
    assert actual is x
    utils.gems_assert_equal(x, host)


@pytest.mark.reflection_pad3d
@pytest.mark.parametrize(
    "width,padding", [(4095, (3, 2)), (8195, (1, 4)), (4201, (137, -7))]
)
def test_reflection_pad3d_ascend_wide(width, padding):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend backend coverage")
    host = torch.randn(2, 3, 5, width)
    x = host.to(flag_gems.device)
    pads = (*padding, 1, 2, 1, 0)
    expected = torch.ops.aten.reflection_pad3d(host, pads)
    utils.gems_assert_equal(flag_gems.reflection_pad3d(x, pads), expected)


@pytest.mark.reflection_pad3d
@pytest.mark.reflection_pad3d_out
@pytest.mark.parametrize("use_out", [False, True])
def test_reflection_pad3d_ascend_large_strided(use_out):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend backend coverage")
    # The flattened output crosses the exact integer range of float32.
    host = torch.randn(1, 1, 257, 257, 271).transpose(-1, -2)
    x = host.to(flag_gems.device)
    assert x.stride() == host.stride()
    padding = (1, 3, 2, 2, 1, 2)
    expected = torch.ops.aten.reflection_pad3d(host, padding)
    if use_out:
        d, h, w = expected.shape[-3:]
        out = torch.empty(1, 1, d, w, h, device=x.device).transpose(-1, -2)
        actual = flag_gems.reflection_pad3d_out(x, padding, out)
        assert actual is out
    else:
        actual = flag_gems.reflection_pad3d(x, padding)
    utils.gems_assert_equal(actual, expected)
    utils.gems_assert_equal(x, host)
