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

import math

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from .conftest import QUICK_MODE

FEATURE_ALPHA_DROPOUT_SHAPES = (
    [(8, 16, 16, 16)]
    if QUICK_MODE
    else [(2, 3), (4, 8, 16), (8, 16, 16, 16), (2, 32, 4, 4, 4)]
)

_ALPHA = 1.7580993408473766


def _assert_feature_alpha_dropout_result(output, input, p, dtype):
    scale = 1.0 / math.sqrt((_ALPHA * _ALPHA * p + 1.0) * (1.0 - p))
    shift = _ALPHA * scale * p
    dropped_value = _ALPHA * scale * (p - 1.0)
    batch_size, n_channels = input.shape[:2]
    input_by_feature = input.reshape(batch_size, n_channels, -1).float()
    output_by_feature = output.reshape(batch_size, n_channels, -1).float()
    atol = 2e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-4

    dropped = 0
    for batch in range(batch_size):
        for channel in range(n_channels):
            channel_output = output_by_feature[batch, channel]
            expected_dropped = torch.full_like(channel_output, dropped_value)
            if torch.allclose(channel_output, expected_dropped, rtol=0, atol=atol):
                dropped += 1
            else:
                expected_kept = input_by_feature[batch, channel] * scale + shift
                assert torch.allclose(
                    channel_output, expected_kept, rtol=1e-3, atol=atol
                )

    total = batch_size * n_channels
    tolerance = max(0.2, 3.0 * math.sqrt(p * (1.0 - p) / total))
    assert abs(dropped / total - p) <= tolerance


@pytest.mark.feature_alpha_dropout
@pytest.mark.parametrize("shape", FEATURE_ALPHA_DROPOUT_SHAPES)
@pytest.mark.parametrize("p", [0.3, 0.5, 0.7])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_feature_alpha_dropout(shape, p, dtype):
    input = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    output = flag_gems.feature_alpha_dropout(input, p, True)

    assert output.shape == input.shape
    assert output.dtype == input.dtype
    _assert_feature_alpha_dropout_result(output, input, p, dtype)


@pytest.mark.feature_alpha_dropout
@pytest.mark.parametrize("p, train", [(0.0, True), (0.5, False)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_feature_alpha_dropout_identity(p, train, dtype):
    input = torch.randn((2, 3, 4), dtype=dtype, device=flag_gems.device)
    output = flag_gems.feature_alpha_dropout(input, p, train)

    assert output.data_ptr() == input.data_ptr()
    utils.gems_assert_equal(output, utils.to_reference(input))


@pytest.mark.feature_alpha_dropout
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_feature_alpha_dropout_p_one_special_values(dtype):
    input = torch.tensor(
        [[[float("nan"), float("inf"), -float("inf"), -0.0, 1.0, -1.0]]],
        dtype=dtype,
        device=flag_gems.device,
    )
    reference = torch.ops.aten.feature_alpha_dropout(
        utils.to_reference(input), 1.0, True
    )
    output = flag_gems.feature_alpha_dropout(input, 1.0, True)

    utils.gems_assert_equal(output, reference, equal_nan=True)
    # CPU and CUDA can produce NaNs with different sign bits for inf * 0. NaN
    # sign is not part of the operator contract, but signed zero still is.
    if flag_gems.vendor_name == "kunlunxin":
        # XPU aten flushes the sign of a zero result (``-0.0 * 0`` comes back
        # as ``+0.0``), so the on-device reference cannot be trusted for
        # signed zeros; the contract is the CPU result.
        reference = torch.ops.aten.feature_alpha_dropout(input.cpu(), 1.0, True)
        output = output.cpu()
    output_not_nan = ~torch.isnan(output)
    reference_not_nan = ~torch.isnan(reference)
    utils.gems_assert_equal(
        torch.signbit(output)[output_not_nan],
        torch.signbit(reference)[reference_not_nan],
    )


_P_ONE_STRIDED_VIEWS = ("slice-step", "expand", "transpose", "permute-5d")


def _p_one_strided_input(view, dtype):
    """Non-contiguous ``p == 1.0`` input covering both output layouts.

    ``slice-step``/``expand`` are not dense, so ``empty_like`` returns a
    *contiguous* output whose strides differ from the input's; ``transpose``/
    ``permute-5d`` are dense views, so the output keeps the input strides.
    Both cases must be addressed through the input strides instead of being
    materialised, and the special values exercise the signed-zero contract.
    """
    if view == "permute-5d":
        base = torch.randn((2, 4, 4, 4, 4), dtype=dtype, device=flag_gems.device)
    else:
        base = torch.randn((4, 8, 8, 8), dtype=dtype, device=flag_gems.device)
    flat = base.view(-1)
    flat[0] = -0.0
    flat[1] = 0.0
    flat[2] = float("inf")
    flat[3] = -float("inf")
    flat[4] = float("nan")

    if view == "slice-step":
        return base[:, ::2]
    if view == "expand":
        return base[:1].expand(4, 8, 8, 8)
    if view == "transpose":
        return base.transpose(1, 2)
    return base.permute(4, 2, 0, 3, 1)


def _assert_p_one_result(output, input):
    reference = torch.ops.aten.feature_alpha_dropout(
        utils.to_reference(input), 1.0, True
    )
    utils.gems_assert_equal(output, reference, equal_nan=True)
    # CPU and CUDA can produce NaNs with different sign bits for inf * 0. NaN
    # sign is not part of the operator contract, but signed zero still is.
    if flag_gems.vendor_name == "kunlunxin":
        # XPU aten flushes the sign of a zero result (``-0.0 * 0`` comes back
        # as ``+0.0``), so the on-device reference cannot be trusted for
        # signed zeros; the contract is the CPU result.
        reference = torch.ops.aten.feature_alpha_dropout(input.cpu(), 1.0, True)
        output = output.cpu()
    output_not_nan = ~torch.isnan(output)
    reference_not_nan = ~torch.isnan(reference)
    utils.gems_assert_equal(
        torch.signbit(output)[output_not_nan],
        torch.signbit(reference)[reference_not_nan],
    )


@pytest.mark.feature_alpha_dropout
@pytest.mark.parametrize("view", _P_ONE_STRIDED_VIEWS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_feature_alpha_dropout_p_one_strided(view, dtype):
    input = _p_one_strided_input(view, dtype)
    assert not input.is_contiguous()

    output = flag_gems.feature_alpha_dropout(input, 1.0, True)

    assert output.shape == input.shape
    assert output.dtype == input.dtype
    assert output.stride() == torch.empty_like(input).stride()
    if view in ("slice-step", "expand"):
        # ``empty_like`` of a non-dense view is contiguous, so in/out strides
        # differ here (the OUT_STRIDES != IN_STRIDES case).
        assert output.stride() != input.stride()
    else:
        # Dense view: the output keeps the input strides (IN_STRIDES ==
        # OUT_STRIDES).
        assert output.stride() == input.stride()
    _assert_p_one_result(output, input)


@pytest.mark.feature_alpha_dropout
def test_feature_alpha_dropout_empty_returns_input():
    input = torch.empty((0,), device=flag_gems.device)
    output = flag_gems.feature_alpha_dropout(input, 0.5, True)

    assert output.data_ptr() == input.data_ptr()
    assert output.shape == input.shape


@pytest.mark.feature_alpha_dropout
def test_feature_alpha_dropout_noncontiguous():
    input = torch.randn((16, 32, 8, 8), device=flag_gems.device).transpose(1, 2)
    output = flag_gems.feature_alpha_dropout(input, 0.5, True)

    assert output.stride() == input.stride()
    _assert_feature_alpha_dropout_result(output, input, 0.5, torch.float32)


@pytest.mark.feature_alpha_dropout
@pytest.mark.parametrize("p", [-0.1, 1.1, float("nan")])
@pytest.mark.parametrize("train", [True, False])
def test_feature_alpha_dropout_invalid_probability(p, train):
    input = torch.randn((2, 3), device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.feature_alpha_dropout(input, p, train)


@pytest.mark.feature_alpha_dropout
def test_feature_alpha_dropout_requires_two_dimensions():
    input = torch.randn((8,), device=flag_gems.device)
    with pytest.raises(
        RuntimeError, match="Feature dropout requires at least 2 dimensions"
    ):
        flag_gems.feature_alpha_dropout(input, 0.5, True)
