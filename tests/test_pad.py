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

import importlib
import random
import time

import pytest
import torch

import flag_gems

from .accuracy_utils import FLOAT_DTYPES, gems_assert_equal, to_reference

random.seed(time.time() // 100)

device = flag_gems.device


@pytest.mark.pad
@pytest.mark.parametrize(
    "shape",
    [[1024, 1024], [64, 64, 64, 64], [1, 64, 112, 112], [4, 64, 128]],
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("pad_mode", ["constant", "reflect", "replicate", "circular"])
@pytest.mark.parametrize("contiguous", [True, False])
def test_pad(shape, dtype, pad_mode, contiguous):
    rank = len(shape)
    if pad_mode != "constant" and rank < 3:
        # Invalid combination: PyTorch non-constant padding requires 3D+ input tensors
        return
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.bfloat16:
        pytest.skip("Issue #3794: not working")

    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    x = torch.randn(size=shape, dtype=dtype, device=flag_gems.device)
    if not contiguous:
        # BUG #2835
        if flag_gems.vendor_name == "kunlunxin":
            x = x.cpu()[::2, ::2].to(flag_gems.device)
        else:
            x = x[::2, ::2]

    ref_x = to_reference(x)
    if ref_x.dtype == torch.float16:
        ref_x = ref_x.to(torch.float32)

    rank = x.ndim
    if pad_mode == "constant":
        num_pad = rank * 2
    else:
        # Non-constant modes only pad last (rank-1) dims, up to 3 dims max.
        # For 2D: pad last 1 dim (2 values); 3D: pad last 2 dims (4 values);
        # 4D+: pad last 3 dims (6 values).
        num_pad = min(rank - 1, 3) * 2
    pad_params = torch.randint(0, 10, (num_pad,), dtype=torch.int32, device="cpu")
    pad_value = float(torch.randint(0, 1024, (1,), dtype=torch.int32, device="cpu"))

    if pad_mode != "constant":
        # Clamp each pad value to be valid for reflect (< dim) / circular (<= dim).
        for i in range(num_pad // 2):
            dim_size = x.shape[rank - 1 - i]
            max_pad = dim_size - 1 if pad_mode == "reflect" else dim_size
            pad_params[2 * i] = int(pad_params[2 * i]) % max(max_pad, 1)
            pad_params[2 * i + 1] = int(pad_params[2 * i + 1]) % max(max_pad, 1)
        pad_value = None

    # Convert pad_params to list of Python ints for torch.nn.functional.pad
    pad_params_list = [int(pad_params[i]) for i in range(pad_params.shape[0])]

    ref_out = torch.nn.functional.pad(ref_x, pad_params_list, pad_mode, pad_value)
    res_out = flag_gems.pad(x, pad_params_list, pad_mode, pad_value)

    if ref_out.dtype != res_out.dtype:
        ref_out = ref_out.to(res_out.dtype)

    gems_assert_equal(res_out, ref_out)


@pytest.mark.pad
@pytest.mark.parametrize("pads", [(-2, 1), (1, -2), (-1, -1)])
def test_circular_padding_uses_cropped_region(pads):
    x = torch.arange(4).reshape(1, 4)
    expected = torch.nn.functional.pad(x, pads, mode="circular")
    result = flag_gems.pad(x.to(flag_gems.device), pads, mode="circular")
    gems_assert_equal(result.cpu(), expected)


@pytest.mark.pad
def test_circular_padding_negative_crop_on_strided_view():
    backing = torch.arange(48, dtype=torch.float32).reshape(4, 12)
    source = backing[1:4:2, 1:11:2]
    assert not source.is_contiguous()
    expected = torch.nn.functional.pad(source, (-1, 2), mode="circular")
    device_backing = backing.to(flag_gems.device)
    actual = flag_gems.pad(device_backing[1:4:2, 1:11:2], (-1, 2), mode="circular")
    gems_assert_equal(actual, expected)
    gems_assert_equal(device_backing, backing)


@pytest.mark.pad
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shape,pad_params,value",
    [
        ((1, 24, 2, 128), [0, 0, 0, 62], 0.0),
        ((1, 24, 2, 128), [0, 0, 0, 62], -3.5),
        ((1, 8, 2, 16), [0, 12, 0, 30], 1.25),
    ],
)
def test_pad_rank4_issue_9151(shape, pad_params, value, dtype):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_x = to_reference(x)
    ref_out = torch.nn.functional.pad(ref_x, pad_params, mode="constant", value=value)
    res_out = flag_gems.pad(x, pad_params, mode="constant", value=value)
    if ref_out.dtype != res_out.dtype:
        ref_out = ref_out.to(res_out.dtype)
    gems_assert_equal(res_out, ref_out)
    # Also exercise generic ops/pad.py directly (on backends with a pad override,
    # generic _pad_func is still used for fallback ranks and non-overridden backends).
    generic_pad = importlib.import_module("flag_gems.ops.pad")
    res_generic = generic_pad._pad_func(x, pad_params, "constant", value)
    gems_assert_equal(res_generic, ref_out)


@pytest.mark.pad
@pytest.mark.parametrize(
    "shape,pad_params,value",
    [
        ((4, 8, 12), [-2, -3, -1, 4], 0.5),
        ((4, 8, 12), [2, -2, -2, 2], -1.0),
        ((2, 0, 4), [0, 0, 1, 2], 7.0),
        ((2, 4, 4), [-2, -2], 0.0),
    ],
)
def test_pad_negative_and_empty(shape, pad_params, value):
    x = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    ref_x = to_reference(x)
    ref_out = torch.nn.functional.pad(ref_x, pad_params, mode="constant", value=value)
    res_out = flag_gems.pad(x, pad_params, mode="constant", value=value)
    gems_assert_equal(res_out, ref_out)
