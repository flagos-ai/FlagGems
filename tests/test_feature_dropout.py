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
from .accuracy_utils import (
    FLOAT_DTYPES,
    gems_assert_close,
    gems_assert_equal,
    to_reference,
)
from .conftest import QUICK_MODE

FEATURE_DROPOUT_SHAPES = (
    [(2, 8, 4, 4)]
    if QUICK_MODE
    else [(2, 3), (4, 8, 16), (2, 16, 8, 8), (2, 32, 4, 4, 4)]
)


@pytest.mark.feature_dropout
@pytest.mark.parametrize("shape", FEATURE_DROPOUT_SHAPES)
@pytest.mark.parametrize("p", [0.3, 0.5, 0.7])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_feature_dropout(shape, p, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.feature_dropout(inp, p, True)
    assert res_out.shape == inp.shape
    assert res_out.dtype == inp.dtype
    assert res_out.device == inp.device
    batch_size, num_channels = shape[0], shape[1]
    scale = 1.0 / (1.0 - p)
    # MetaX, Hygon and MUSA native dropout can round the gain before multiplying.
    use_cpu_scale = flag_gems.vendor_name == "hygon" and dtype in (
        torch.float16,
        torch.bfloat16,
    )
    # Hygon eager scalar multiplication can round the gain before multiplying.
    # Compute the independent reference in FP32 before casting back to dtype.
    check_inp = inp.cpu() if use_cpu_scale else inp
    check_out = res_out.cpu() if use_cpu_scale else res_out
    rounded_scale = (
        check_inp.new_tensor(scale)
        if flag_gems.vendor_name in ("metax", "hygon", "mthreads")
        else None
    )
    inp_reshaped = check_inp.view(batch_size, num_channels, -1)
    out_reshaped = check_out.view(batch_size, num_channels, -1)
    for b in range(batch_size):
        for c in range(num_channels):
            channel_out = out_reshaped[b, c]
            channel_inp = inp_reshaped[b, c]
            if not torch.all(channel_out == 0).item():
                expected = (
                    (channel_inp.float() * scale).to(dtype)
                    if use_cpu_scale
                    else channel_inp * scale
                )
                try:
                    utils.gems_assert_close(
                        channel_out.cpu(), expected.cpu(), dtype, atol=1e-5
                    )
                except AssertionError:
                    if rounded_scale is None:
                        raise
                    utils.gems_assert_close(
                        channel_out.cpu(),
                        (channel_inp * rounded_scale).cpu(),
                        dtype,
                        atol=1e-5,
                    )
    out_by_channel = res_out.view(batch_size, num_channels, -1)
    dropped = sum(
        1
        for b in range(batch_size)
        for c in range(num_channels)
        if torch.all(out_by_channel[b, c] == 0)
    )
    total = batch_size * num_channels
    # The two branches meet at 2.0/sqrt(total) == 0.2, i.e. total == 100.
    # Breaking earlier would leave shapes in between with a tolerance below
    # what the sqrt scaling gives, shrinking the margin in units of sigma.
    tolerance = max(0.3, 2.0 / (total**0.5)) if total < 100 else 0.2
    assert abs(dropped / total - p) < tolerance


@pytest.mark.feature_dropout
@pytest.mark.parametrize("shape", FEATURE_DROPOUT_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_feature_dropout_no_train(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = to_reference(inp)
    ref = torch.feature_dropout(ref_inp, 0.5, False)
    res_out = flag_gems.feature_dropout(inp, 0.5, False)
    gems_assert_close(res_out, ref, dtype)


@pytest.mark.feature_dropout
@pytest.mark.parametrize("shape", FEATURE_DROPOUT_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_feature_dropout_p_zero(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = to_reference(inp)
    ref = torch.feature_dropout(ref_inp, 0.0, True)
    res_out = flag_gems.feature_dropout(inp, 0.0, True)
    gems_assert_close(res_out, ref, dtype)


@pytest.mark.feature_dropout
@pytest.mark.parametrize("shape", FEATURE_DROPOUT_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_feature_dropout_p_one(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref = to_reference(torch.zeros_like(inp))
    res_out = flag_gems.feature_dropout(inp, 1.0, True)
    gems_assert_equal(res_out, ref)


@pytest.mark.feature_dropout_
@pytest.mark.parametrize("shape", FEATURE_DROPOUT_SHAPES)
@pytest.mark.parametrize("p", [0.3, 0.5])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_feature_dropout_inplace(shape, p, dtype):
    torch.manual_seed(0)
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp_clone = inp.clone()
    original_pointer = inp.data_ptr()
    res_out = flag_gems.feature_dropout_(inp, p, True)
    assert res_out is inp
    assert res_out.data_ptr() == original_pointer
    assert res_out.device == inp_clone.device
    assert res_out.dtype == inp_clone.dtype
    batch_size, num_channels = shape[0], shape[1]
    scale = 1.0 / (1.0 - p)
    # MetaX and MUSA native dropout can round the gain before multiplying.
    rounded_scale = (
        inp_clone.new_tensor(scale)
        if flag_gems.vendor_name in ("metax", "mthreads")
        else None
    )
    inp_reshaped = inp_clone.view(batch_size, num_channels, -1)
    out_reshaped = res_out.view(batch_size, num_channels, -1)
    for b in range(batch_size):
        for c in range(num_channels):
            channel_out = out_reshaped[b, c]
            channel_inp = inp_reshaped[b, c]
            if not torch.all(channel_out == 0).item():
                try:
                    utils.gems_assert_close(
                        channel_out.cpu(),
                        (channel_inp * scale).cpu(),
                        dtype,
                        atol=1e-5,
                    )
                except AssertionError:
                    if rounded_scale is None:
                        raise
                    utils.gems_assert_close(
                        channel_out.cpu(),
                        (channel_inp * rounded_scale).cpu(),
                        dtype,
                        atol=1e-5,
                    )
