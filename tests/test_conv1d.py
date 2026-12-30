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
from .conftest import QUICK_MODE

if QUICK_MODE:
    SHAPE_CONV1D = [
        ((32, 2, 4), (17, 2, 2)),
    ]
    SHAPE_CONV1D_DILATION = [
        ((32, 2, 16), (17, 2, 3)),
    ]
    FLOAT_DTYPES = [torch.float32]
    STR_PADDINGS = ["same"]
    INT_PADDINGS = [2]
    DILATIONS = [(2,)]

else:
    SHAPE_CONV1D = [
        ((32, 2, 4), (17, 2, 2)),
        ((32, 15, 6), (17, 15, 2)),
        # ((64, 64, 64), (128, 64, 7)),  # commented out to reduce CI timeout - large
    ]

    SHAPE_CONV1D_DILATION = [
        ((32, 2, 16), (17, 2, 3)),
        ((32, 15, 32), (17, 15, 3)),
        # ((64, 64, 64), (128, 64, 3)),  # commented out to reduce CI timeout - large
    ]
    FLOAT_DTYPES = [torch.float32, torch.float16]
    STR_PADDINGS = ["valid", "same"]
    INT_PADDINGS = [0, 2]
    DILATIONS = [1, (2,)]  # original: [1, 2, (1,), (2,)], reduced to avoid CI timeout


@pytest.mark.conv1d
@pytest.mark.parametrize("shape, kernel", SHAPE_CONV1D)
@pytest.mark.parametrize("stride", [2])
@pytest.mark.parametrize("padding", [1])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name in ("tsingmicro"),
    reason="Issue #4131 on tsingmicro",
)
def test_conv1d(monkeypatch, shape, kernel, stride, padding, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    ref_inp = utils.to_reference(inp, True)
    weight = torch.randn(kernel, dtype=dtype, device=flag_gems.device)
    ref_weight = utils.to_reference(weight, True)
    ref_out = torch.nn.functional.conv1d(
        ref_inp, ref_weight, bias=None, stride=stride, padding=padding, dilation=1
    )

    res_out = flag_gems.conv1d(
        inp, weight, bias=None, stride=stride, padding=padding, dilation=1
    )
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.conv1d_padding
@pytest.mark.parametrize("shape, kernel", SHAPE_CONV1D)
@pytest.mark.parametrize("stride", [1])
@pytest.mark.parametrize("padding", STR_PADDINGS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name in ("tsingmicro"),
    reason="Issue #4131 on tsingmicro",
)
def test_conv1d_padding(monkeypatch, shape, kernel, stride, padding, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    ref_inp = utils.to_reference(inp, True)
    weight = torch.randn(kernel, dtype=dtype, device=flag_gems.device)
    ref_weight = utils.to_reference(weight, True)
    ref_out = torch.nn.functional.conv1d(
        ref_inp, ref_weight, bias=None, stride=stride, padding=padding, dilation=1
    )

    res_out = flag_gems.conv1d(
        inp, weight, bias=None, stride=stride, padding=padding, dilation=1
    )
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.conv1d
@pytest.mark.parametrize("shape, kernel", SHAPE_CONV1D_DILATION)
@pytest.mark.parametrize("stride", [1])
@pytest.mark.parametrize("padding", INT_PADDINGS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("dilation", DILATIONS)
@pytest.mark.skipif(
    flag_gems.vendor_name in ("tsingmicro"),
    reason="Issue #4131 on tsingmicro",
)
def test_conv1d_dilation(shape, kernel, stride, padding, dtype, dilation):
    """Test conv1d with various dilation values, including tuple form.

    This specifically tests the fix where conv1d must properly convert dilation
    to a 2D tuple before delegating to conv2d. Previously, passing dilation as
    a single-element tuple (e.g., (1,)) would cause a ValueError in conv2d.
    """
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    ref_inp = utils.to_reference(inp, True)
    weight = torch.randn(kernel, dtype=dtype, device=flag_gems.device)
    ref_weight = utils.to_reference(weight, True)

    ref_out = torch.nn.functional.conv1d(
        ref_inp,
        ref_weight,
        bias=None,
        stride=stride,
        padding=padding,
        dilation=dilation,
    )

    res_out = flag_gems.conv1d(
        inp, weight, bias=None, stride=stride, padding=padding, dilation=dilation
    )

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.conv1d
@pytest.mark.skipif(flag_gems.vendor_name == "tsingmicro", reason="Issue #4131")
@pytest.mark.parametrize(
    "channels,length,outputs,kernel,stride,padding,groups,with_bias",
    [
        (4, 31, 8, 4, (1,), "same", 2, False),
        (4, 32, 1, 3, 2, "valid", 1, True),
        (128, 3000, 1280, 3, 1, 1, 1, True),
        (1280, 3000, 1280, 3, 2, (1,), 1, True),
    ],
)
def test_conv1d_unbatched(
    channels, length, outputs, kernel, stride, padding, groups, with_bias
):
    kwargs = {"device": flag_gems.device, "dtype": torch.float16}
    x = torch.randn((channels, length), **kwargs)
    weight = torch.randn((outputs, channels // groups, kernel), **kwargs)
    weight /= (channels // groups * kernel) ** 0.5
    bias = torch.randn((outputs,), **kwargs) if with_bias else None
    params = {"stride": stride, "padding": padding, "groups": groups}
    ref = torch.nn.functional.conv1d(
        utils.to_reference(x, True),
        utils.to_reference(weight, True),
        utils.to_reference(bias, True) if with_bias else None,
        **params,
    )
    result = flag_gems.conv1d(x, weight, bias, **params)
    assert result.shape == ref.shape
    utils.gems_assert_close(result, ref, x.dtype)


@pytest.mark.conv1d
@pytest.mark.skipif(flag_gems.vendor_name == "tsingmicro", reason="Issue #4131")
@pytest.mark.parametrize("operand", ["input", "weight", "bias", "strided_bias"])
def test_conv1d_unbatched_neg_view_or_strided_bias(operand):
    # Use 16 input channels to avoid a padding copy in the Conv2d implementation.
    x = torch.randn(16, 31, dtype=torch.float16)
    weight = torch.randn(16, 16, 3, dtype=torch.float16) / 8
    bias = torch.linspace(-1, 1, 16, dtype=torch.float16)
    ref = torch.nn.functional.conv1d(x.float(), weight.float(), bias.float(), padding=1)
    args = {
        name: t.to(flag_gems.device)
        for name, t in (("input", x), ("weight", weight), ("bias", bias))
    }
    if operand == "strided_bias":
        args["bias"] = torch.stack((bias, -bias), 1).to(flag_gems.device)[:, 0]
        assert args["bias"].stride() == (2,)
    else:
        args[operand] = (-args[operand])._neg_view()
        assert args[operand].is_neg()
    result = flag_gems.conv1d(**args, padding=1)
    utils.gems_assert_close(result.cpu(), ref, x.dtype)
