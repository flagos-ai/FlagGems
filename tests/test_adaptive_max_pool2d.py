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
    expected_cpu = expected.cpu()
    torch.testing.assert_close(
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
    torch.testing.assert_close(actual.cpu().signbit(), expected.signbit())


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
    torch.testing.assert_close(
        (actual_cpu == 0) & actual_cpu.signbit(), (expected == 0) & expected.signbit()
    )
