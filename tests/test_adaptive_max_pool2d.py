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


@pytest.mark.adaptive_max_pool2d
# Includes unbatched input and a pooling window larger than the old 32x32 limit.
@pytest.mark.parametrize(
    "shape,output_size",
    [
        ((2, 3, 7, 9), (3, 4)),
        ((1, 2, 8, 8), (1, 1)),
        ((3, 5, 6), (2, 4)),
        ((1, 2, 70, 65), (1, 1)),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_adaptive_max_pool2d(shape, output_size, dtype):
    inp = torch.randn(shape, device=flag_gems.device, dtype=dtype)
    expected, expected_indices = torch.ops.aten.adaptive_max_pool2d(
        utils.to_reference(inp, True), output_size
    )

    actual, actual_indices = flag_gems.adaptive_max_pool2d(inp, output_size)

    utils.gems_assert_close(actual, expected, dtype)
    utils.gems_assert_equal(actual_indices, expected_indices)


@pytest.mark.adaptive_max_pool2d
def test_adaptive_max_pool2d_nan_and_tie_indices():
    inp = torch.tensor(
        [[[[float("nan"), float("nan"), 3.0, 3.0]]]],
        device=flag_gems.device,
        dtype=torch.float32,
    )
    expected, expected_indices = torch.ops.aten.adaptive_max_pool2d(
        utils.to_reference(inp), (1, 1)
    )
    actual, actual_indices = flag_gems.adaptive_max_pool2d(inp, (1, 1))
    utils.gems_assert_close(actual, expected, torch.float32, equal_nan=True)
    utils.gems_assert_equal(actual_indices, expected_indices)


@pytest.mark.adaptive_max_pool2d
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "layout,output_size",
    [
        ("contiguous", (2, 2)),
        ("channels_last", (3, 5)),
        ("strided", (7, 19)),
    ],
)
def test_adaptive_max_pool2d_layout(dtype, layout, output_size):
    inp = torch.randn((2, 3, 16, 16), device=flag_gems.device, dtype=dtype)
    if layout == "channels_last":
        inp = inp.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
    elif layout == "strided":
        inp = inp[..., ::2, 1::3].transpose(-1, -2)
    reference = utils.to_reference(inp, True)
    expected, expected_indices = torch.ops.aten.adaptive_max_pool2d(
        reference, output_size
    )
    actual, actual_indices = flag_gems.adaptive_max_pool2d(inp, output_size)
    utils.gems_assert_close(actual, expected, dtype)
    utils.gems_assert_equal(actual_indices, expected_indices)


@pytest.mark.adaptive_max_pool2d
@pytest.mark.parametrize("output_size", [(1, 1), (2, 2)])
def test_adaptive_max_pool2d_infinite_and_equal_windows(output_size):
    inp = torch.full((1, 1, 4, 4), -float("inf"))
    inp[..., 0, 2] = -0.0
    inp[..., 1, 2] = 0.0
    inp[..., 2, 2] = float("nan")
    inp[..., 3, 3] = float("nan")
    inp = inp.to(flag_gems.device)
    expected, expected_indices = torch.ops.aten.adaptive_max_pool2d(
        utils.to_reference(inp, True), output_size
    )
    actual, actual_indices = flag_gems.adaptive_max_pool2d(inp, output_size)
    utils.gems_assert_close(actual, expected, torch.float32, equal_nan=True)
    utils.gems_assert_equal(actual_indices, expected_indices)
    actual_cpu = actual.cpu()
    # Some device reductions canonicalize -0 to +0 but return the first
    # maximum index. The input element at that index defines the sign.
    expected_cpu = (
        inp.cpu()
        .flatten(2)
        .gather(2, expected_indices.cpu().flatten(2))
        .reshape_as(actual_cpu)
    )
    utils.gems_assert_equal(actual_cpu, expected_cpu, equal_nan=True)
    utils.gems_assert_equal(
        (actual_cpu == 0) & actual_cpu.signbit(),
        (expected_cpu == 0) & expected_cpu.signbit(),
    )


@pytest.mark.adaptive_max_pool2d
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_adaptive_max_pool2d_signed_zero_windows(dtype):
    lanes = torch.arange(2 * 3 * 32 * 32)
    source = torch.where(lanes % 3 == 0, 0.0, -0.0).reshape(2, 3, 32, 32)
    inp = source.to(dtype=dtype, device=flag_gems.device)
    expected, expected_indices = torch.ops.aten.adaptive_max_pool2d(source, (7, 7))
    actual, actual_indices = flag_gems.adaptive_max_pool2d(inp, (7, 7))
    utils.gems_assert_equal(actual, expected.to(dtype))
    utils.gems_assert_equal(actual_indices, expected_indices)
    utils.gems_assert_equal(actual.cpu().signbit(), expected.signbit())


@pytest.mark.adaptive_max_pool2d
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(1, 256, 56, 56), (4, 3, 32, 32)])
def test_adaptive_max_pool2d_nan_precedes_signed_zero(dtype, shape):
    source = torch.zeros(shape)
    source[..., ::8, ::8] = -0.0
    source[..., 1::8, ::16] = float("nan")
    source[..., 7::8, 7::16] = float("nan")
    expected, expected_indices = torch.ops.aten.adaptive_max_pool2d(source, (7, 7))
    inp = source.to(dtype=dtype, device=flag_gems.device)

    actual, actual_indices = flag_gems.adaptive_max_pool2d(inp, (7, 7))

    utils.gems_assert_close(actual, expected.to(dtype), dtype, equal_nan=True)
    utils.gems_assert_equal(actual_indices, expected_indices)
    actual_cpu = actual.cpu()
    utils.gems_assert_equal(
        (actual_cpu == 0) & actual_cpu.signbit(), (expected == 0) & expected.signbit()
    )


@pytest.mark.adaptive_max_pool2d
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("output_size", [3, (None, 5), (9, 11)])
def test_adaptive_max_pool2d_sliced_input_and_indices(dtype, output_size):
    """Check normalized sizes, fresh storage and indices on a sliced input."""
    base = torch.randn((2, 5, 26, 35), dtype=dtype, device=flag_gems.device)
    original = base.clone()
    inp = base[..., ::2, 1::2]
    expected, ref_indices = torch.nn.functional.adaptive_max_pool2d(
        utils.to_reference(inp, True), output_size, return_indices=True
    )
    # ATen receives the concrete dimensions resolved by the functional API.
    size = tuple(expected.shape[-2:])
    values, indices = flag_gems.adaptive_max_pool2d(inp, size)
    packed, packed_indices = flag_gems.adaptive_max_pool2d(inp.contiguous(), size)
    utils.gems_assert_close(values, expected, dtype)
    utils.gems_assert_equal(indices, ref_indices)
    utils.gems_assert_close(packed, expected, dtype)
    utils.gems_assert_equal(packed_indices, ref_indices)
    utils.gems_assert_equal(base, utils.to_reference(original))
    tensors = (base, packed, packed_indices, values, indices)
    assert len({t.untyped_storage().data_ptr() for t in tensors}) == len(tensors)


@pytest.mark.adaptive_max_pool2d
@pytest.mark.parametrize("shape,size", [((0, 3, 5, 7), (2, 3)), ((2, 3, 7, 9), (0, 4))])
def test_adaptive_max_pool2d_empty(shape, size):
    """Empty tensors still have ATen's output shape, dtype and device."""
    inp = torch.empty(shape, device=flag_gems.device)
    expected = torch.ops.aten.adaptive_max_pool2d(inp.cpu(), size)
    actual = flag_gems.adaptive_max_pool2d(inp, size)
    for result, reference in zip(actual, expected):
        assert result.device == inp.device
        utils.gems_assert_equal(result, reference)


@pytest.mark.adaptive_max_pool2d
def test_adaptive_max_pool2d_large_strided_output():
    # Force flattened output IDs beyond FP32's exact integer range, including
    # the row boundaries on both sides of 2**24. Keep input storage small.
    side = 13
    planes = 2**24 // (side * side) + 4
    plane = torch.arange(side * side, dtype=torch.float32).reshape(1, 1, side, side)
    base = plane.repeat_interleave(32, dim=-1).to(flag_gems.device)
    inp = base[..., ::32].expand(planes, 1, side, side)
    expected = torch.ops.aten.adaptive_max_pool2d(plane, (side, side))
    actual = flag_gems.adaptive_max_pool2d(inp, (side, side))
    for result, reference in zip(actual, expected):
        utils.gems_assert_equal(result, reference.expand(inp.shape))


@pytest.mark.adaptive_max_pool2d
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shape,size",
    [
        ((17, 7, 27, 23), (6, 5)),
        ((11, 9, 35, 48), (5, 6)),
        ((3, 7, 18, 144), (6, 9)),
    ],
)
def test_adaptive_max_pool2d_partial_tiles(dtype, shape, size):
    # Include incomplete plane groups, height padding, and a second width tile.
    # Keep the CPU reference independent of device NaN and zero normalization.
    source = torch.full(shape, -float("inf"), dtype=dtype)
    source[..., 1::4, 1::8] = -0.0
    source[..., 1::4, 2::8] = 0.0
    source[..., 2::7, 4::9] = float("nan")
    source[..., 3::7, 5::9] = float("nan")
    source[-1, -1, -1, -1] = float("inf")
    expected, indices = torch.ops.aten.adaptive_max_pool2d(source.float(), size)
    values, actual_indices = flag_gems.adaptive_max_pool2d(
        source.to(flag_gems.device), size
    )
    utils.gems_assert_equal(values, expected.to(dtype), equal_nan=True)
    utils.gems_assert_equal(actual_indices, indices)
    cpu = values.cpu()
    utils.gems_assert_equal(
        (cpu == 0) & cpu.signbit(), (expected == 0) & expected.signbit()
    )


@pytest.mark.adaptive_max_pool2d
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("width", [8, 16])
def test_adaptive_max_pool2d_window_offsets(dtype, width):
    # Exercise every local winner with a row stride wider than the window.
    # In the second column of windows, a later NaN must replace the first.
    area = 8 * width
    positions = torch.arange(area)
    source = torch.full((1, area, 8, 2 * width), -1.0, dtype=dtype)
    rows, cols = positions // width, positions % width
    source[0, positions, rows, cols] = -0.0
    source[..., 0, width] = float("nan")
    source[0, positions, rows, cols + width] = float("nan")
    expected, indices = torch.ops.aten.adaptive_max_pool2d(source.float(), (1, 2))

    values, actual_indices = flag_gems.adaptive_max_pool2d(
        source.to(flag_gems.device), (1, 2)
    )
    utils.gems_assert_equal(values, expected.to(dtype), equal_nan=True)
    utils.gems_assert_equal(actual_indices, indices)
    utils.gems_assert_equal(values[..., 0].cpu().signbit(), expected[..., 0].signbit())


@pytest.mark.adaptive_max_pool2d
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_adaptive_max_pool2d_full_strip_indices(dtype):
    # Check the row of the maximum independently of the reduced value.
    source = torch.randn((1, 128, 8, 128), generator=torch.Generator().manual_seed(42))
    source = source.to(dtype)
    expected, indices = torch.ops.aten.adaptive_max_pool2d(source.float(), (1, 8))
    inp = source.to(flag_gems.device)
    for _ in range(4):
        values, actual_indices = flag_gems.adaptive_max_pool2d(inp, (1, 8))
        utils.gems_assert_equal(values, expected.to(dtype))
        utils.gems_assert_equal(actual_indices, indices)
