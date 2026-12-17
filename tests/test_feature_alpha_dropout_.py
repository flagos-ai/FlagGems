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

FEATURE_ALPHA_DROPOUT_INPLACE_SHAPES = (
    [(8, 16, 16, 16)]
    if QUICK_MODE
    else [(2, 3), (4, 8, 16), (8, 16, 16, 16), (2, 32, 4, 4, 4)]
)

_ALPHA = 1.7580993408473766


def _assert_feature_alpha_dropout_result(output, original, p, dtype):
    scale = 1.0 / math.sqrt((_ALPHA * _ALPHA * p + 1.0) * (1.0 - p))
    shift = _ALPHA * scale * p
    dropped_value = _ALPHA * scale * (p - 1.0)
    batch_size, n_channels = original.shape[:2]
    input_by_feature = original.reshape(batch_size, n_channels, -1).float()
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


@pytest.mark.inplace
@pytest.mark.feature_alpha_dropout_
@pytest.mark.parametrize("shape", FEATURE_ALPHA_DROPOUT_INPLACE_SHAPES)
@pytest.mark.parametrize("p", [0.3, 0.5, 0.7])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_feature_alpha_dropout_(shape, p, dtype):
    input = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    original = input.clone()
    data_ptr = input.data_ptr()
    output = flag_gems.feature_alpha_dropout_(input, p, True)

    assert output is input
    assert output.data_ptr() == data_ptr
    assert output.dtype == original.dtype
    _assert_feature_alpha_dropout_result(output, original, p, dtype)


@pytest.mark.inplace
@pytest.mark.feature_alpha_dropout_
@pytest.mark.parametrize("p, train", [(0.0, True), (0.5, False)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_feature_alpha_dropout__identity(p, train, dtype):
    input = torch.randn((2, 3, 4), dtype=dtype, device=flag_gems.device)
    original = utils.to_reference(input.clone())
    data_ptr = input.data_ptr()
    output = flag_gems.feature_alpha_dropout_(input, p, train)

    assert output is input
    assert output.data_ptr() == data_ptr
    utils.gems_assert_equal(output, original)


@pytest.mark.inplace
@pytest.mark.feature_alpha_dropout_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_feature_alpha_dropout__p_one_special_values(dtype):
    input = torch.tensor(
        [[[float("nan"), float("inf"), -float("inf"), -0.0, 1.0, -1.0]]],
        dtype=dtype,
        device=flag_gems.device,
    )
    cpu_reference = None
    if flag_gems.vendor_name == "kunlunxin":
        # XPU aten flushes the sign of a zero result (``-0.0 * 0`` comes back
        # as ``+0.0``), so the on-device reference cannot be trusted for
        # signed zeros; the contract is the CPU result.  Take it before the
        # in-place call overwrites ``input``.
        cpu_reference = input.cpu()
        torch.ops.aten.feature_alpha_dropout_(cpu_reference, 1.0, True)
    reference = utils.to_reference(input.clone())
    torch.ops.aten.feature_alpha_dropout_(reference, 1.0, True)
    data_ptr = input.data_ptr()
    output = flag_gems.feature_alpha_dropout_(input, 1.0, True)

    assert output is input
    assert output.data_ptr() == data_ptr
    utils.gems_assert_equal(output, reference, equal_nan=True)
    # CPU and CUDA can produce NaNs with different sign bits for inf * 0. NaN
    # sign is not part of the operator contract, but signed zero still is.
    if cpu_reference is not None:
        reference = cpu_reference
        output = output.cpu()
    output_not_nan = ~torch.isnan(output)
    reference_not_nan = ~torch.isnan(reference)
    utils.gems_assert_equal(
        torch.signbit(output)[output_not_nan],
        torch.signbit(reference)[reference_not_nan],
    )


_P_ONE_STRIDED_VIEWS = ("slice-step", "expand", "transpose", "permute-5d")
_IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"


def _p_one_strided_input(view, dtype):
    """Non-contiguous ``p == 1.0`` view plus the buffer it is a view of.

    ``slice-step``/``expand`` are not dense, so the view covers only part of
    the base storage (or aliases it); ``transpose``/``permute-5d`` are dense
    views of the whole buffer.  The pre-filled base is used to check that the
    in-place kernel only rewrites the view's own elements.
    """
    if view == "permute-5d":
        base = torch.full((2, 4, 4, 4, 4), 7.0, dtype=dtype, device=flag_gems.device)
    else:
        base = torch.full((4, 8, 8, 8), 7.0, dtype=dtype, device=flag_gems.device)
    flat = base.view(-1)
    flat[0] = -0.0
    flat[1] = 0.0
    flat[2] = float("inf")
    flat[3] = -float("inf")
    flat[4] = float("nan")

    if view == "slice-step":
        return base[:, ::2], base
    if view == "expand":
        return base[:1].expand(4, 8, 8, 8), base
    if view == "transpose":
        return base.transpose(1, 2), base
    return base.permute(4, 2, 0, 3, 1), base


def _covered_storage_mask(input, base):
    """``True`` for the base storage elements the view maps onto."""
    storage_ids = torch.arange(base.numel(), device=base.device).as_strided(
        input.shape, input.stride(), input.storage_offset()
    )
    covered = torch.zeros(base.numel(), dtype=torch.bool, device=base.device)
    covered[storage_ids.reshape(-1)] = True
    return covered


@pytest.mark.inplace
@pytest.mark.feature_alpha_dropout_
@pytest.mark.parametrize("view", _P_ONE_STRIDED_VIEWS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_feature_alpha_dropout__p_one_strided(view, dtype):
    input, base = _p_one_strided_input(view, dtype)
    assert not input.is_contiguous()
    if view == "expand" and not _IS_KUNLUNXIN:
        # ``expand`` maps several logical elements onto one storage location, so
        # the in-place write is ambiguous and ATen refuses it
        # (``mul_`` -> "more than one element of the written-to tensor refers
        # to a single memory location").  The generic p == 1.0 path is
        # ``input.mul_(0)`` and raises the same error; only the Kunlunxin
        # override, which writes the stride-0-free reduced view once, can
        # succeed here -- so the success assertions below are Kunlunxin-only.
        with pytest.raises(RuntimeError, match="more than one element"):
            flag_gems.feature_alpha_dropout_(input, 1.0, True)
        return
    covered = _covered_storage_mask(input, base)

    original = input.clone()
    cpu_reference = None
    if flag_gems.vendor_name == "kunlunxin":
        # XPU aten flushes the sign of a zero result (``-0.0 * 0`` comes back
        # as ``+0.0``), so the on-device reference cannot be trusted for
        # signed zeros; the contract is the CPU result.
        cpu_reference = torch.ops.aten.feature_alpha_dropout(original.cpu(), 1.0, True)
    reference = utils.to_reference(original.clone())
    torch.ops.aten.feature_alpha_dropout_(reference, 1.0, True)

    data_ptr = input.data_ptr()
    stride = input.stride()
    output = flag_gems.feature_alpha_dropout_(input, 1.0, True)

    assert output is input
    assert output.data_ptr() == data_ptr
    assert output.stride() == stride
    utils.gems_assert_equal(output, reference, equal_nan=True)
    # Writing the logical elements in stride order must not clobber storage the
    # view does not cover.
    assert torch.all(base.view(-1)[~covered] == 7.0)
    # CPU and CUDA can produce NaNs with different sign bits for inf * 0. NaN
    # sign is not part of the operator contract, but signed zero still is.
    if cpu_reference is not None:
        reference = cpu_reference
        output = output.cpu()
    output_not_nan = ~torch.isnan(output)
    reference_not_nan = ~torch.isnan(reference)
    utils.gems_assert_equal(
        torch.signbit(output)[output_not_nan],
        torch.signbit(reference)[reference_not_nan],
    )


@pytest.mark.inplace
@pytest.mark.feature_alpha_dropout_
def test_feature_alpha_dropout__empty_returns_input():
    input = torch.empty((0,), device=flag_gems.device)
    data_ptr = input.data_ptr()
    output = flag_gems.feature_alpha_dropout_(input, 0.5, True)

    assert output is input
    assert output.data_ptr() == data_ptr


@pytest.mark.inplace
@pytest.mark.feature_alpha_dropout_
def test_feature_alpha_dropout__noncontiguous():
    input = torch.randn((16, 32, 8, 8), device=flag_gems.device).transpose(1, 2)
    original = input.clone()
    data_ptr = input.data_ptr()
    stride = input.stride()
    output = flag_gems.feature_alpha_dropout_(input, 0.5, True)

    assert output is input
    assert output.data_ptr() == data_ptr
    assert output.stride() == stride
    _assert_feature_alpha_dropout_result(output, original, 0.5, torch.float32)


@pytest.mark.inplace
@pytest.mark.feature_alpha_dropout_
@pytest.mark.parametrize("p", [-0.1, 1.1, float("nan")])
@pytest.mark.parametrize("train", [True, False])
def test_feature_alpha_dropout__invalid_probability(p, train):
    input = torch.randn((2, 3), device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.feature_alpha_dropout_(input, p, train)


@pytest.mark.inplace
@pytest.mark.feature_alpha_dropout_
def test_feature_alpha_dropout__requires_two_dimensions():
    input = torch.randn((8,), device=flag_gems.device)
    with pytest.raises(
        RuntimeError, match="Feature dropout requires at least 2 dimensions"
    ):
        flag_gems.feature_alpha_dropout_(input, 0.5, True)
